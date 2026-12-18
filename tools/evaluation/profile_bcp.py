"""
Profile the Bayesian change point path of Jitterbug: runtime and peak memory against the
number of minimum-RTT bins.

Back ends, all through ``ChangePointDetector.detect`` (what ``jitterbug analyze`` runs):

- ``torch``: the ``bayesian-changepoint`` library on CPU (the ``bcp`` extra);
- ``numpy``: ``huggingface/space-static/bcp_numpy``, the NumPy port the in-browser demo
  uses, under CPython;
- ``pyodide``: the same port inside Pyodide under Node (the demo's real environment);
  needs ``npm install --prefix tests/space_static`` and the network;
- ``ruptures``: the default detector, for reference.

Every measurement runs in a fresh process, so its peak memory is its own.

    uv run python tools/evaluation/profile_bcp.py run
    uv run python tools/evaluation/profile_bcp.py run --lengths 500 --lengths 1440 --backend numpy
    uv run python tools/evaluation/profile_bcp.py measure torch 1440 high-level   # one, as JSON

``docs/EVALUATION.md`` has the numbers and what they mean for the demo.
"""

from __future__ import annotations

import cProfile
import importlib
import json
import pstats
import resource
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from eval_workload import WORKLOADS, series

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT / "huggingface" / "space-static"
NODE_MODULES = ROOT / "tests" / "space_static" / "node_modules"
BCP_PACKAGE = "bayesian_changepoint_detection"
BACKENDS = ("torch", "numpy", "pyodide", "ruptures")
LENGTHS = (500, 1440, 2880, 5760, 11520)
TABLE_BYTES = 8
"""Bytes of one cell of the detector's n x n tables (float64)."""

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False, no_args_is_help=True)


def _peak_mb() -> float:
    """Return the peak resident set size of this process in MB (Linux reports KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def _virtual_mb(field: str) -> float | None:
    """
    Return ``VmSize`` or ``VmPeak`` of this process in MB (Linux only, else ``None``).

    The growth of the address space during the call counts what the detector allocated at
    its peak even when the machine is short of memory and swaps, which the resident peak
    then understates.
    """
    status = Path("/proc/self/status")
    if not status.is_file():
        return None
    for line in status.read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) / 1024
    return None


def _install_port() -> None:
    """Make ``bayesian_changepoint_detection`` resolve to the NumPy port, as the page does."""
    sys.path.insert(0, str(SPACE))
    port = importlib.import_module("bcp_numpy")
    sys.modules[BCP_PACKAGE] = port
    for name in ("bayesian_models", "offline_likelihoods", "priors"):
        sys.modules[f"{BCP_PACKAGE}.{name}"] = importlib.import_module(f"bcp_numpy.{name}")


def measure_here(backend: str, length: int, workload: str, profile: bool) -> dict[str, Any]:
    """
    Run one detection in this process and measure it.

    Returns
    -------
    dict[str, Any]
        ``seconds`` (the ``detect`` call, wall clock), ``cpu_seconds`` (processor time of the
        call, which a busy machine inflates much less), ``peak_mb`` (peak resident memory of
        the process),
        ``baseline_mb`` (resident peak before the call: interpreter, libraries, the series),
        ``allocated_mb`` (growth of the address space during the call, Linux only),
        ``change_points``, ``rows`` (rows of the changepoint table that were computed; the
        Bayesian back ends only) and, with ``profile``, ``functions`` (the five functions
        with the most own time).
    """
    if backend == "numpy":
        _install_port()
    from jitterbug.detection import ChangePointDetector
    from jitterbug.models import ChangePointDetectionConfig, MinimumRTTDataset, RTTMeasurement

    if backend == "torch":
        import torch

        torch.set_num_threads(1)
    values = series(length, workload)
    dataset = MinimumRTTDataset(
        measurements=[
            RTTMeasurement(
                timestamp=datetime.fromtimestamp(900 * index, tz=UTC),
                epoch=900.0 * index,
                rtt_value=float(value),
            )
            for index, value in enumerate(values)
        ],
        interval_minutes=15,
    )
    algorithm = "ruptures" if backend == "ruptures" else "bcp"
    detector = ChangePointDetector(ChangePointDetectionConfig(algorithm=algorithm))
    tables: list[Any] = []
    if algorithm == "bcp":
        original = detector.algorithm.offline_changepoint_detection  # type: ignore[attr-defined]

        def recording(*arguments: Any, **keywords: Any) -> Any:
            result = original(*arguments, **keywords)
            tables.append(result[2])
            return result

        detector.algorithm.offline_changepoint_detection = recording  # type: ignore[attr-defined]
    baseline = _peak_mb()
    virtual = _virtual_mb("VmSize")
    profiler = cProfile.Profile() if profile else None
    started, started_cpu = time.perf_counter(), time.process_time()
    if profiler is not None:
        profiler.enable()
    points = detector.detect(dataset)
    if profiler is not None:
        profiler.disable()
    seconds, cpu_seconds = time.perf_counter() - started, time.process_time() - started_cpu
    record: dict[str, Any] = {
        "backend": backend,
        "length": length,
        "workload": workload,
        "seconds": seconds,
        "cpu_seconds": cpu_seconds,
        "peak_mb": _peak_mb(),
        "baseline_mb": baseline,
        "allocated_mb": None if virtual is None else (_virtual_mb("VmPeak") or 0.0) - virtual,
        "change_points": len(points),
        "rows": None,
    }
    if tables:
        table = tables[0]
        table = table.numpy() if hasattr(table, "numpy") else table
        record["rows"] = int(np.isfinite(table).any(axis=1).sum())
    if profiler is not None:
        stats = pstats.Stats(profiler)
        entries = sorted(stats.stats.items(), key=lambda item: item[1][2], reverse=True)[:5]  # type: ignore[attr-defined]
        record["functions"] = [
            {"function": f"{Path(file).name}:{name}", "own_seconds": own, "calls": calls}
            for (file, _line, name), (calls, _n, own, _cumulative, _callers) in entries
        ]
    return record


def predicted_table_gb(length: int, tables: float) -> float:
    """Return the memory of ``tables`` float64 tables of ``length`` x ``length`` cells, in GB."""
    return tables * TABLE_BYTES * length * length / 1e9


def _measure_in_child(
    backend: str, length: int, workload: str, profile: bool, timeout: float
) -> dict[str, Any]:
    """Run one measurement in a fresh process (Python, or Node for ``pyodide``)."""
    if backend == "pyodide":
        node = shutil.which("node")
        if node is None or not (NODE_MODULES / "pyodide").is_dir():
            return {"skipped": "needs Node and `npm install --prefix tests/space_static`"}
        command = [
            node,
            str(Path(__file__).with_name("profile_pyodide.mjs")),
            str(SPACE),
            str(NODE_MODULES),
            str(length),
            workload,
        ]
    else:
        command = [sys.executable, __file__, "measure", backend, str(length), workload]
        if profile:
            command.append("--profile")
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"failed": f"no result after {timeout:.0f} s"}
    if done.returncode != 0:
        lines = (done.stderr or done.stdout).strip().splitlines()
        return {"failed": lines[-1][:300] if lines else f"exit status {done.returncode}"}
    loaded: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return loaded


def render(records: list[dict[str, Any]]) -> str:
    """Return the measurements as a Markdown table."""
    lines = [
        "| back end | workload | bins | seconds | CPU seconds | peak memory (MB) "
        "| allocated by the call (MB) | in n x n float64 tables | change points | table rows |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for record in records:
        head = f"| {record['backend']} | {record['workload']} | {record['length']:,} "
        if "seconds" not in record:
            lines.append(head + f"| {record.get('failed') or record.get('skipped')} | | | | | | |")
            continue
        allocated = record.get("allocated_mb")
        if allocated is None:
            allocated = record["peak_mb"] - record["baseline_mb"]
        tables = allocated * 1024 * 1024 / (TABLE_BYTES * record["length"] ** 2)
        rows = "-" if record["rows"] is None else str(record["rows"])
        lines.append(
            head + f"| {record['seconds']:.2f} | {record['cpu_seconds']:.2f} "
            f"| {record['peak_mb']:.0f} | {allocated:.0f} "
            f"| {tables:.1f} | {record['change_points']} | {rows} |"
        )
    return "\n".join(lines) + "\n"


@app.command()
def measure(
    backend: Annotated[str, typer.Argument(help="torch, numpy or ruptures.")],
    length: Annotated[int, typer.Argument(help="Number of minimum-RTT bins.")],
    workload: Annotated[str, typer.Argument(help="high-level or low-level.")],
    profile: Annotated[bool, typer.Option(help="Add the functions with the most time.")] = False,
) -> None:
    """Measure one detection in this process and print it as one JSON line."""
    if backend not in ("torch", "numpy", "ruptures") or workload not in WORKLOADS:
        raise typer.BadParameter("unknown back end or workload")
    typer.echo(json.dumps(measure_here(backend, length, workload, profile)))


@app.command()
def run(
    backend: Annotated[
        list[str] | None, typer.Option(help="Back end to measure (repeatable); default all.")
    ] = None,
    lengths: Annotated[list[int] | None, typer.Option(help="Number of bins (repeatable).")] = None,
    workload: Annotated[
        list[str] | None, typer.Option(help="Workload (repeatable); default both.")
    ] = None,
    max_gb: Annotated[
        float, typer.Option(help="Skip a measurement predicted to need more memory.")
    ] = 4.0,
    timeout: Annotated[float, typer.Option(help="Seconds allowed per measurement.")] = 1800.0,
    profile: Annotated[bool, typer.Option(help="Record the functions with the most time.")] = False,
    output_dir: Annotated[Path, typer.Option(help="Folder for the results.")] = Path(
        "evaluation-results"
    ),
) -> None:
    """Measure every back end at every length and write ``profile_bcp.json`` and ``.md``."""
    backends = backend or list(BACKENDS)
    unknown = [name for name in backends if name not in BACKENDS]
    unknown += [name for name in workload or [] if name not in WORKLOADS]
    if unknown:
        raise typer.BadParameter(f"unknown: {', '.join(unknown)}")
    records = []
    for name in backends:
        for kind in workload or list(WORKLOADS):
            for length in lengths or list(LENGTHS):
                # Measured peaks: about six n x n float64 tables for the Bayesian back ends,
                # about three for ruptures (rbf kernel).
                needed = predicted_table_gb(length, 3 if name == "ruptures" else 6)
                if needed > max_gb:
                    record: dict[str, Any] = {
                        "skipped": f"skipped: about {needed:.1f} GB, over --max-gb {max_gb:g}"
                    }
                else:
                    record = _measure_in_child(name, length, kind, profile, timeout)
                record = {"backend": name, "length": length, "workload": kind, **record}
                records.append(record)
                typer.echo(json.dumps(record), err=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "profile_bcp.json").write_text(json.dumps(records, indent=1) + "\n")
    markdown = render(records)
    (output_dir / "profile_bcp.md").write_text(markdown)
    typer.echo(markdown)


if __name__ == "__main__":
    app()
