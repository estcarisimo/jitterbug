#!/usr/bin/env python3
"""Compare ``change_point_detection.bcp_backend`` ``torch`` and ``rust``: results and run time.

``rust`` needs a ``bayesian-changepoint`` with the ``backend`` argument and its extension
module ``bayesian_changepoint_rust``, both installed from a checkout of that library (no
PyPI release has them). Run this script in such an environment.

``compare``
    Runs the batch pipeline and the online replay with each backend, in this process, and
    reports every value that differs: change points, periods and online events.
``time``
    Times fresh processes, one thread each, in rounds. A round runs ``torch`` and ``rust``
    once, and the order alternates from round to round. Two commands are timed for the
    batch path (``analyze``) and for the online mode (``replay``): the CLI, and a probe
    that splits the same work into stages. In the replay probe, ``binning`` is the sample
    loop without the detector and the verdicts. On Linux, a round is discarded and
    repeated when other processes used more than ``--max-outside-load`` CPUs during one
    of its two runs.

Usage::

    python tools/benchmark_bcp_backends.py compare
    python tools/benchmark_bcp_backends.py time --rounds 7 --output timings.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from jitterbug.analyzer import JitterbugAnalyzer
from jitterbug.io import DataLoader
from jitterbug.models import JitterbugConfig
from jitterbug.streaming import replay

logger = logging.getLogger("benchmark_bcp_backends")

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "examples/network_analysis/data/raw.csv"
BACKENDS = ("torch", "rust")
ONE_THREAD = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}

OFFLINE_CASES: dict[str, dict[str, Any]] = {
    f"analyze, bcp, {method}, bcp_standardize={standardize}": {
        "jitter_analysis": {"method": method},
        "change_point_detection": {"algorithm": "bcp", "bcp_standardize": standardize},
    }
    for method in ("ks_test", "jitter_dispersion")
    for standardize in (True, False)
}
ONLINE_CASES: dict[str, dict[str, Any]] = {
    "replay, bocpd, ks_test": {"jitter_analysis": {"method": "ks_test"}},
    "replay, bocpd, jitter_dispersion": {"jitter_analysis": {"method": "jitter_dispersion"}},
    "replay, bocpd, ks_test, revise_change_points": {
        "jitter_analysis": {"method": "ks_test"},
        "streaming": {"revise_change_points": True},
    },
    "replay, bocpd, ks_test, decision=lag": {
        "jitter_analysis": {"method": "ks_test"},
        "streaming": {"decision": "lag"},
    },
    "replay, bocpd, ks_test, decision=window": {
        "jitter_analysis": {"method": "ks_test"},
        "streaming": {"decision": "window"},
    },
    "replay, window, bcp, ks_test": {
        "jitter_analysis": {"method": "ks_test"},
        "change_point_detection": {"algorithm": "bcp"},
        "streaming": {"backend": "window"},
    },
}

# The probe times its own imports, so they are not at the top of it.
PROBE = r"""
import functools, json, sys, time
from pathlib import Path
t0 = time.perf_counter()
from jitterbug.analyzer import JitterbugAnalyzer
from jitterbug.io import DataLoader
from jitterbug.models import JitterbugConfig
from jitterbug.models.rtt_data import RTTDataset
from jitterbug.streaming import (
    events_to_json, replay_state_changes, score, score_state_changes
)
from jitterbug.streaming.online_analyzer import OnlineJitterbug
t1 = time.perf_counter()
import bayesian_changepoint_detection.bayesian_models
import bayesian_changepoint_detection.streaming as library_streaming
t2 = time.perf_counter()
command, backend, path, output = sys.argv[1:5]
if backend == "rust":
    import bayesian_changepoint_rust
stages = {
    "import jitterbug": t1 - t0,
    "import bayesian-changepoint": t2 - t1,
    "import extension": time.perf_counter() - t2,
}

def timed(obj, name, stage):
    func = getattr(obj, name)
    @functools.wraps(func)  # Jitterbug reads the signature of the library's detector
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            stages[stage] = stages.get(stage, 0.0) + time.perf_counter() - start
    setattr(obj, name, wrapper)

start = time.perf_counter()
config = JitterbugConfig()
config.change_point_detection.algorithm = "bcp"
config.change_point_detection.bcp_backend = backend
config.jitter_analysis.method = "ks_test"
if command == "analyze":
    analyzer = JitterbugAnalyzer(config)
    timed(analyzer.data_loader, "load_from_file", "load")
    timed(RTTDataset, "compute_minimum_intervals", "binning")
    timed(analyzer.change_point_detector, "detect", "detection")
    timed(analyzer.latency_jump_analyzer, "analyze", "classification")
    timed(analyzer.jitter_analyzer, "analyze_ks_test", "classification")
    timed(analyzer.congestion_inference_analyzer, "infer", "classification")
    timed(analyzer, "save_results", "output")
    results = analyzer.analyze_from_file(path)
    analyzer.save_results(results, output)
    periods = [bool(i.is_congested) for i in results.inferences]
else:
    timed(DataLoader, "load_from_file", "load")
    timed(library_streaming.OnlineChangepointDetector, "__init__", "detection")
    timed(library_streaming.OnlineChangepointDetector, "update", "detection")
    timed(library_streaming.OnlineChangepointDetector, "changepoint_probability", "detection")
    timed(OnlineJitterbug, "_verdict", "classification")
    dataset = DataLoader(config.input).load_from_file(path)
    loop = time.perf_counter()
    events, changes = replay_state_changes(dataset, config)
    loop = time.perf_counter() - loop
    stages["binning"] = loop - stages.get("detection", 0.0) - stages.get("classification", 0.0)
    written = time.perf_counter()
    score(events)
    score_state_changes(events, changes)
    events_to_json(events, Path(output))
    stages["output"] = time.perf_counter() - written
    periods = [bool(e.is_congested) for e in events if e.stage == "final"]
total = time.perf_counter() - start
stages["other"] = total - sum(
    seconds for name, seconds in stages.items() if not name.startswith("import")
)
print("BENCHMARK " + json.dumps({
    "stages": stages,
    "in_process_s": time.perf_counter() - t0,
    "periods": len(periods),
    "congested": sum(periods),
}))
"""


def merged(overrides: dict[str, Any], backend: str) -> JitterbugConfig:
    """The default configuration with ``overrides`` and ``bcp_backend``."""
    data = JitterbugConfig().model_dump()
    for section, values in overrides.items():
        data[section].update(values)
    data["change_point_detection"]["bcp_backend"] = backend
    return JitterbugConfig.model_validate(data)


def leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Every scalar of a nested structure with its path; list indices are dropped."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list | tuple):
        yield (f"{path}.length", len(value))
        for item in value:
            yield from leaves(item, path)
    else:
        yield (path, value)


def differences(default: Any, other: Any) -> dict[str, Any]:
    """
    Compare two results leaf by leaf.

    Returns ``structure`` (leaves that are not both numbers and differ, or a different
    number of leaves) and ``numeric`` (largest absolute difference per field).
    """
    a, b = list(leaves(default)), list(leaves(other))
    if [path for path, _ in a] != [path for path, _ in b]:
        return {"structure": [f"{len(a)} values against {len(b)}"], "numeric": {}}
    structure: list[str] = []
    numeric: dict[str, float] = {}
    for (path, x), (_, y) in zip(a, b, strict=True):
        if x == y:
            continue
        both_float = isinstance(x, float) and isinstance(y, float)
        if both_float and not path.endswith("epoch"):
            numeric[path] = max(numeric.get(path, 0.0), abs(x - y))
        else:
            structure.append(f"{path}: {x!r} against {y!r}")
    return {"structure": structure, "numeric": numeric}


def run_case(name: str, overrides: dict[str, Any], backend: str, data: Path) -> dict[str, Any]:
    """Change points and periods (batch), or events (online), as plain data."""
    config = merged(overrides, backend)
    if name.startswith("replay"):
        dataset = DataLoader(config.input).load_from_file(data)
        return {"events": [event.to_dict() for event in replay(dataset, config)]}
    analyzer = JitterbugAnalyzer(config)
    results = analyzer.analyze_from_file(data).model_dump(mode="json")
    results["metadata"].pop("config")
    change_points = [
        {"epoch": cp.epoch, "confidence": cp.confidence} for cp in analyzer.change_points
    ]
    return {"change_points": change_points, "results": results}


def cmd_compare(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {}
    for name, overrides in {**OFFLINE_CASES, **ONLINE_CASES}.items():
        default, rust = (run_case(name, overrides, backend, args.data) for backend in BACKENDS)
        diff = differences(default, rust)
        counts = {key: len(list(leaves(value))) for key, value in default.items()}
        report[name] = {"values_compared": counts, **diff}
        print(f"{name}: {counts}")
        print(f"  structure differences: {diff['structure'] or 'none'}")
        for path, size in sorted(diff["numeric"].items()):
            print(f"  {path}: largest absolute difference {size:.3g}")
        if not diff["numeric"]:
            print("  numeric differences: none")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1))
    return 1 if any(case["structure"] for case in report.values()) else 0


def busy_seconds() -> float | None:
    """CPU seconds that all processes have used since boot (Linux), or None."""
    stat = Path("/proc/stat")
    if not stat.exists():
        return None
    fields = [int(x) for x in stat.read_text().splitlines()[0].split()[1:]]
    idle = fields[3] + fields[4]  # idle and iowait
    return (sum(fields[:8]) - idle) / os.sysconf("SC_CLK_TCK")


MARKER = "BENCHMARK "
"""Prefix of the lines that a timed process prints for this script."""

# Runs the CLI (as the `jitterbug` console script does) or the probe, then reports the
# process's own CPU time and peak RSS.
MEASURE = r"""
import json, resource, sys
kind, sys.argv = sys.argv[1], sys.argv[2:]
try:
    if kind == "cli":
        from jitterbug.cli.main import main
        main()
    else:
        exec(sys.argv[0])
except SystemExit as stop:
    if stop.code:
        raise
usage = resource.getrusage(resource.RUSAGE_SELF)
scale = 1 if sys.platform == "darwin" else 1024
print("BENCHMARK " + json.dumps({
    "cpu_s": usage.ru_utime + usage.ru_stime,
    "peak_rss_mib": usage.ru_maxrss * scale / 2**20,
}))
"""


def commands(data: Path, output: Path) -> dict[str, dict[str, list[str]]]:
    """The four timed commands, per backend."""
    python = [sys.executable, "-c", MEASURE]
    table: dict[str, dict[str, list[str]]] = {}
    for backend in BACKENDS:
        option = ["--bcp-backend", backend]
        table[backend] = {
            "analyze, CLI": [*python, "cli", "jitterbug", "analyze", str(data), "-a", "bcp"]
            + ["-m", "ks_test", "--output", str(output), *option],
            "analyze, stages": [*python, "probe", PROBE, "analyze", backend, str(data)]
            + [str(output)],
            "replay, CLI": [*python, "cli", "jitterbug", "replay", str(data)]
            + ["--method", "ks_test", "--output", str(output), *option],
            "replay, stages": [*python, "probe", PROBE, "replay", backend, str(data)]
            + [str(output)],
        }
    return table


def cmd_time(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        table = commands(args.data, Path(tmp) / "out.json")
        kinds = [kind for kind in table["torch"] if kind in (args.only or table["torch"])]
        for backend in BACKENDS:  # page cache, bytecode
            run_timed(table[backend]["analyze, CLI"])
        report: dict[str, Any] = {
            "machine": {
                "cpu": cpu_name(),
                "cores": os.cpu_count(),
                "platform": platform.platform(),
                "python": platform.python_version(),
            },
            "threads": 1,
            "max_outside_load": args.max_outside_load,
            "kinds": {},
        }
        for kind in kinds:
            clean: list[dict[str, dict[str, Any]]] = []
            discarded = 0
            while len(clean) < args.rounds:
                if discarded > args.max_discarded:
                    raise RuntimeError(f"{kind}: more than {args.max_discarded} disturbed rounds")
                order = BACKENDS if (len(clean) + discarded) % 2 == 0 else BACKENDS[::-1]
                pair = {backend: run_timed(table[backend][kind]) for backend in order}
                loads = [run.get("outside_load", 0.0) for run in pair.values()]
                if max(loads) > args.max_outside_load:
                    discarded += 1
                    logger.info("%s: round discarded, outside load %.2f", kind, max(loads))
                    time.sleep(args.pause)
                    continue
                clean.append(pair)
                logger.info(
                    "%s: round %d/%d, torch %.2f s, rust %.2f s",
                    kind,
                    len(clean),
                    args.rounds,
                    pair["torch"]["wall_s"],
                    pair["rust"]["wall_s"],
                )
            report["kinds"][kind] = {"discarded_rounds": discarded, "rounds": clean}
            print_kind(kind, clean, discarded)
            if args.output:
                args.output.write_text(json.dumps(report, indent=1))
    return 0


def run_timed(cmd: list[str]) -> dict[str, Any]:
    """Run ``cmd`` in a fresh process with one thread; wall time plus what it reports."""
    env = {**os.environ, **ONE_THREAD}
    busy_before = busy_seconds()
    start = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - start
    busy_after = busy_seconds()
    if proc.returncode != 0:
        raise RuntimeError(f"command failed:\n{proc.stderr[-2000:]}")
    measured: dict[str, Any] = {"wall_s": wall}
    for line in proc.stdout.splitlines():
        if line.startswith(MARKER):
            measured.update(json.loads(line.removeprefix(MARKER)))
    if busy_before is not None and busy_after is not None:
        measured["outside_load"] = max(0.0, busy_after - busy_before - measured["cpu_s"]) / wall
    return measured


def median(rounds: list[dict[str, dict[str, Any]]], backend: str, key: str) -> float:
    return statistics.median(run[backend][key] for run in rounds)


def print_kind(kind: str, rounds: list[dict[str, dict[str, Any]]], discarded: int) -> None:
    print(f"\n{kind}: {len(rounds)} clean rounds, {discarded} discarded")
    for backend in BACKENDS:
        walls = [run[backend]["wall_s"] for run in rounds]
        print(
            f"  {backend:5s} wall median {statistics.median(walls):.3f} s "
            f"(min {min(walls):.3f}, max {max(walls):.3f}), "
            f"CPU {median(rounds, backend, 'cpu_s'):.3f} s, "
            f"peak RSS {median(rounds, backend, 'peak_rss_mib'):.0f} MiB"
        )
    ratio = median(rounds, "torch", "wall_s") / median(rounds, "rust", "wall_s")
    print(f"  torch / rust, wall: {ratio:.2f}")
    if "stages" not in rounds[0]["torch"]:
        return
    names = list(rounds[0]["rust"]["stages"])
    for name in names:
        values = {
            backend: statistics.median(run[backend]["stages"].get(name, 0.0) for run in rounds)
            for backend in BACKENDS
        }
        print(f"  stage {name:28s} torch {values['torch']:.3f} s, rust {values['rust']:.3f} s")
    for backend in BACKENDS:
        startup = statistics.median(
            run[backend]["wall_s"] - run[backend]["in_process_s"] for run in rounds
        )
        print(f"  stage {'start-up and exit':28s} {backend} {startup:.3f} s")
    print(
        "  periods / congested: "
        + ", ".join(
            f"{backend} {rounds[0][backend]['periods']} / {rounds[0][backend]['congested']}"
            for backend in BACKENDS
        )
    )


def cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main() -> int:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, default=RAW_CSV, help="RTT file (default: paper)")
    shared.add_argument("--output", type=Path, help="Write the report as JSON")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("compare", parents=[shared], help="Differences in results between the backends")
    timing = sub.add_parser("time", parents=[shared], help="Run time of the backends")
    timing.add_argument("--rounds", type=int, default=7, help="Clean rounds per command")
    timing.add_argument(
        "--max-outside-load",
        type=float,
        default=0.5,
        help="Discard a round when other processes used more CPUs than this (Linux)",
    )
    timing.add_argument(
        "--only",
        action="append",
        choices=["analyze, CLI", "analyze, stages", "replay, CLI", "replay, stages"],
        help="Time this command only (repeatable; default: all four)",
    )
    timing.add_argument("--max-discarded", type=int, default=200, help="Give up after this many")
    timing.add_argument("--pause", type=float, default=5.0, help="Seconds after a discarded round")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("jitterbug").setLevel(logging.ERROR)
    return cmd_compare(args) if args.command == "compare" else cmd_time(args)


if __name__ == "__main__":
    sys.exit(main())
