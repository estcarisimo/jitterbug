"""
Evaluate Jitterbug's change point detection and congestion inference on the Hugging Face
dataset ``estcarisimo/jitterbug-tslp-rtt``.

For every named configuration (``configs.yaml``) the harness measures, with the same code:
planted-change power on quiet real stretches, change points on ``no_congestion`` days,
day-level agreement with the TSLP labels at the change point stage and at the final
congestion inference, and how much is detected at all. It writes ``<label>.json`` and
``<label>.md``. ``docs/EVALUATION.md`` describes the measures and their limits.

    uv run python tools/evaluation/evaluate.py run                 # everything, ~20 min
    uv run python tools/evaluation/evaluate.py run --quick         # a few series, ~1 min
    uv run python tools/evaluation/evaluate.py run --jitterbug-src ../other-checkout/src
    uv run python tools/evaluation/evaluate.py report before.json after.json

Needs the ``parquet`` extra, and the ``bcp`` extra for configurations that use that detector.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated, Any

import eval_data as data
import eval_report as report_tables
import eval_scoring as scoring
import numpy as np
import typer
import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIGS = HERE / "configs.yaml"
SCHEMA = 1

FULL = {
    "heights_sigma": [2.0, 3.0, 5.0, 8.0, 12.0, 20.0],
    "heights_ms": [1.0, 2.0, 5.0, 10.0, 15.0, 20.0],
    "boxcar_bins": [4, 16],
    "repeats": 2,
    "max_hosts": 40,
}
QUICK = {
    "heights_sigma": [5.0, 12.0],
    "heights_ms": [5.0, 15.0],
    "boxcar_bins": [16],
    "repeats": 1,
    "max_hosts": 4,
}
QUICK_SERIES = 2
"""Series of each kind (with congestion days; with a quiet stretch) that ``--quick`` keeps."""

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False, no_args_is_help=True)


def _say(message: str) -> None:
    typer.echo(message, err=True)


def load_configs(path: Path, only: list[str] | None) -> dict[str, dict[str, Any]]:
    """
    Read the named configurations.

    Raises
    ------
    typer.BadParameter
        If the file is not a mapping of names to mappings, or ``only`` names a missing one.
    """
    loaded = yaml.safe_load(path.read_text())
    if not isinstance(loaded, dict) or not all(isinstance(v, dict) for v in loaded.values()):
        raise typer.BadParameter(f"{path} must map configuration names to settings")
    configs = {str(name): overrides for name, overrides in loaded.items()}
    if only:
        missing = [name for name in only if name not in configs]
        if missing:
            raise typer.BadParameter(f"not in {path}: {', '.join(missing)}")
        configs = {name: configs[name] for name in only}
    return configs


def quick_series(rtt: Any, labels: Any, bin_seconds: int, window_days: int) -> list[str]:
    """
    Pick the few series of ``--quick``: short ones, the first with at least three
    ``congestion`` days and the first that hold a quiet host, ``QUICK_SERIES`` of each.
    """
    short = [
        str(series_id)
        for series_id, epochs in rtt.groupby("series_id", sort=True)["epoch"]
        if epochs.iloc[-1] - epochs.iloc[0] < window_days * scoring.DAY_SECONDS
    ]
    counts = labels[labels["assertion"] == scoring.POSITIVE].groupby("series_id").size()
    congested = [sid for sid in short if counts.get(sid, 0) >= 3][:QUICK_SERIES]
    hosts = data.build_hosts(rtt, labels, 3, 1, len(short), bin_seconds, series=short)
    quiet = [host.series_id for host in hosts if host.series_id not in congested]
    return sorted(congested + quiet[:QUICK_SERIES])


def code_identity() -> dict[str, Any]:
    """Return the version, location and Git state of the Jitterbug being evaluated."""
    import jitterbug

    source = Path(jitterbug.__file__).resolve().parent

    def git(*arguments: str) -> str | None:
        done = subprocess.run(
            ["git", "-C", str(source), *arguments], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else None

    libraries = {}
    for name in ("numpy", "scipy", "pandas", "ruptures", "bayesian-changepoint", "torch"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    status = git("status", "--porcelain", "--", str(source))
    return {
        "version": jitterbug.__version__,
        "path": str(source),
        "commit": git("rev-parse", "--short", "HEAD") or "unknown",
        "dirty": bool(status),
        "python": sys.version.split()[0],
        "libraries": libraries,
    }


def _gather(futures: dict[Future[Any], Any], what: str) -> dict[Any, Any]:
    """Wait for the futures, reporting progress; return ``key -> result``."""
    results = {}
    step = max(1, len(futures) // 10)
    for count, future in enumerate(as_completed(futures), 1):
        results[futures[future]] = future.result()
        if count % step == 0 or count == len(futures):
            _say(f"  {what}: {count} of {len(futures)}")
    return results


def score_config(
    windows: list[data.Window],
    outputs: list[dict[str, Any]],
    labels: dict[tuple[str, str], tuple[str, int]],
    bin_seconds: int,
) -> dict[str, Any]:
    """Score the output of one configuration on every window (measures b, c and d)."""
    merged = []
    change_points: dict[str, int] = {}
    days: dict[str, set[int]] = {}
    for window, output in zip(windows, outputs, strict=True):
        day_bins = scoring.count_by_day(np.unique(window.epochs // bin_seconds) * bin_seconds)
        merged.append({**output, "day_bins": day_bins})
        change_points[window.series_id] = change_points.get(window.series_id, 0) + len(
            output["change_points"]
        )
        days.setdefault(window.series_id, set()).update(day_bins)
    records = scoring.assemble_days(merged, labels)
    errors = [
        {"series_id": o["series_id"], "index": o["index"], "error": o["error"]}
        for o in outputs
        if o["error"]
    ]
    return {
        "agreement": {
            "inference": scoring.day_agreement(records, "inference"),
            "change_points": scoring.day_agreement(records, "change_points"),
        },
        "false_alarms": scoring.false_alarms(records),
        "detections": scoring.detection_counts(
            change_points, {sid: len(found) for sid, found in days.items()}, records
        ),
        "congested_periods": sum(len(o["congested"]) for o in outputs),
        "online": scoring.online_summary(outputs),
        "window_cost": scoring.window_cost(outputs),
        "failed_windows": len(errors),
        "errors": errors,
        "seconds": sum(o["seconds"] for o in outputs),
        "days": [record.to_dict() for record in records],
        "windows": [
            {key: o[key] for key in ("series_id", "index", "change_points", "congested")}
            for o in outputs
        ],
    }


def score_planted(hosts: list[dict[str, Any]], host_days: int) -> dict[str, Any]:
    """Summarize the planted-change runs of one configuration (measure a)."""
    good = [host for host in hosts if not host["error"]]
    trials = [trial for host in good for trial in host["trials"]]
    return {
        "hosts": len(good),
        "failed_hosts": len(hosts) - len(good),
        "errors": [
            {"series_id": h["series_id"], "start_day": h["start_day"], "error": h["error"]}
            for h in hosts
            if h["error"]
        ],
        "median_level_ms": float(np.median([h["level_ms"] for h in good])) if good else None,
        "median_sigma_ms": float(np.median([h["sigma_ms"] for h in good])) if good else None,
        "clean_detections_per_day": (
            sum(h["clean_detections"] for h in good) / (len(good) * host_days) if good else None
        ),
        "power": scoring.power_table(trials),
        "seconds": sum(h["seconds"] for h in hosts),
        "host_records": hosts,
    }


@app.command()
def run(
    data_folder: Annotated[
        Path, typer.Option("--data", help="Folder with the dataset's Parquet files.")
    ] = data.DEFAULT_FOLDER,
    configs_file: Annotated[
        Path, typer.Option("--configs", help="YAML file of named configurations.")
    ] = DEFAULT_CONFIGS,
    only: Annotated[
        list[str] | None, typer.Option(help="Configuration to run (repeatable); default all.")
    ] = None,
    output_dir: Annotated[Path, typer.Option(help="Folder for the results.")] = Path(
        "evaluation-results"
    ),
    label: Annotated[
        str | None, typer.Option(help="Name of the run and of its files; default the commit.")
    ] = None,
    quick: Annotated[bool, typer.Option(help="A few series and a small grid, for CI.")] = False,
    series: Annotated[
        list[str] | None, typer.Option(help="Series to use (repeatable); default all.")
    ] = None,
    jitterbug_src: Annotated[
        Path | None,
        typer.Option(help="`src` folder of the Jitterbug checkout to evaluate; default this one."),
    ] = None,
    window_days: Annotated[int, typer.Option(help="Length of an analysis window.")] = 15,
    min_window_bins: Annotated[int, typer.Option(help="Smallest window analyzed.")] = 192,
    host_days: Annotated[int, typer.Option(help="Length of a planted-change host.")] = 3,
    hosts_per_series: Annotated[int, typer.Option(help="Most hosts from one series.")] = 2,
    max_hosts: Annotated[int | None, typer.Option(help="Most hosts in all.")] = None,
    tolerance_bins: Annotated[int, typer.Option(help="Tolerance at a planted edge.")] = 2,
    seed: Annotated[int, typer.Option(help="Seed of the planted positions.")] = 20261217,
    skip_planted: Annotated[bool, typer.Option(help="Leave the planted changes out.")] = False,
    workers: Annotated[int, typer.Option(help="Worker processes.")] = max(
        1, (os.cpu_count() or 2) - 1
    ),
    download: Annotated[bool, typer.Option(help="Fetch the dataset if it is missing.")] = True,
    fresh_processes: Annotated[
        bool,
        typer.Option(help="One window or host per worker process, to measure peak memory."),
    ] = False,
) -> None:
    """Run every measure for every configuration and write the JSON and Markdown results."""
    if jitterbug_src is not None:
        if not (jitterbug_src / "jitterbug" / "__init__.py").is_file():
            raise typer.BadParameter(f"{jitterbug_src} does not hold the jitterbug package")
        sys.path.insert(0, str(jitterbug_src.resolve()))
    import eval_runner as runner  # after sys.path is final: it imports jitterbug

    configs = load_configs(configs_file, only)
    for name, overrides in configs.items():
        try:
            runner.build_config(overrides)
        except Exception as error:
            raise typer.BadParameter(f"configuration {name}: {error}") from error
    identity = code_identity()
    label = label or identity["commit"]
    bin_minutes = {
        runner.build_config(o).data_processing.minimum_interval_minutes for o in configs.values()
    }
    if len(bin_minutes) != 1:
        raise typer.BadParameter("every configuration must use the same minimum_interval_minutes")
    bin_seconds = bin_minutes.pop() * 60

    dataset = data.ensure_dataset(data_folder, download)
    try:
        rtt, labels = data.load_tables(data_folder)
    except ImportError as error:
        raise typer.BadParameter(
            f"reading the dataset needs the parquet extra (uv sync --extra parquet): {error}"
        ) from error
    if quick and not series:
        series = quick_series(rtt, labels, bin_seconds, window_days)
    grid = dict(QUICK if quick else FULL)
    if max_hosts is not None:
        grid["max_hosts"] = max_hosts
    windows, dropped = data.build_windows(rtt, window_days, min_window_bins, bin_seconds, series)
    if not windows:
        raise typer.BadParameter("no series left to analyze")
    hosts = (
        []
        if skip_planted
        else data.build_hosts(
            rtt, labels, host_days, hosts_per_series, grid["max_hosts"], bin_seconds, series=series
        )
    )
    label_of = data.label_map(labels)
    settings = {
        "quick": quick,
        "series": series,
        "window_days": window_days,
        "min_window_bins": min_window_bins,
        "bin_seconds": bin_seconds,
        "host_days": host_days,
        "hosts_per_series": hosts_per_series,
        "tolerance_bins": tolerance_bins,
        "seed": seed,
        "fresh_processes": fresh_processes,
        **grid,
    }
    _say(
        f"Jitterbug {identity['version']} at {identity['commit']} ({identity['path']}); "
        f"{len(configs)} configurations, {len(windows)} windows, {len(hosts)} hosts, "
        f"{workers} workers"
    )

    keys = {name: runner.detection_key(overrides) for name, overrides in configs.items()}
    first_with_key = {key: name for name, key in reversed(keys.items())}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=runner.init_worker,
        max_tasks_per_child=1 if fresh_processes else None,
    ) as pool:
        window_jobs = {
            pool.submit(runner.analyze_window, overrides, window): (name, position)
            for name, overrides in configs.items()
            for position, window in enumerate(windows)
        }
        host_jobs = {
            pool.submit(runner.planted_host, configs[name], host, position, settings): (
                key,
                position,
            )
            for key, name in first_with_key.items()
            for position, host in enumerate(hosts)
        }
        window_outputs = _gather(window_jobs, "windows")
        host_outputs = _gather(host_jobs, "planted hosts")

    results: dict[str, Any] = {
        "schema": SCHEMA,
        "label": label,
        "created": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "jitterbug": identity,
        "dataset": dataset,
        "settings": settings,
        "data": {},
        "configs": {},
    }
    for name, overrides in configs.items():
        outputs = [window_outputs[name, position] for position in range(len(windows))]
        scored = score_config(windows, outputs, label_of, bin_seconds)
        planted = [host_outputs[keys[name], position] for position in range(len(hosts))]
        results["configs"][name] = {
            "overrides": overrides,
            "config": runner.build_config(overrides).model_dump(mode="json"),
            **scored,
            "planted": score_planted(planted, host_days) if hosts else None,
        }
    any_config = next(iter(results["configs"].values()))
    day_counts: dict[str, int] = {}
    for record in any_config["days"]:
        day_counts[record["assertion"]] = day_counts.get(record["assertion"], 0) + 1
    results["data"] = {
        "series": len({window.series_id for window in windows}),
        "windows": len(windows),
        "window_bins": {
            "min": min(window.bins for window in windows),
            "max": max(window.bins for window in windows),
        },
        "dropped_windows": dropped,
        "days": day_counts,
        "hosts": len(hosts),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{label}.json").write_text(json.dumps(results, indent=1) + "\n")
    markdown = report_tables.render([results])
    (output_dir / f"{label}.md").write_text(markdown)
    typer.echo(markdown)
    _say(f"Wrote {output_dir / f'{label}.json'} and {output_dir / f'{label}.md'}")
    failed = sum(config["failed_windows"] for config in results["configs"].values())
    if failed:
        _say(f"{failed} window analyses failed; see `errors` in the JSON file")


@app.command()
def cross_validate(
    file: Annotated[Path, typer.Argument(help="Results JSON from run.", exists=True)],
    mode: Annotated[str, typer.Option(help="Compare offline or online configurations.")],
    group_by: Annotated[
        str, typer.Option(help="Hold out each neighbor_id or monitor_id.")
    ] = "neighbor_id",
    folder: Annotated[
        Path, typer.Option("--data", help="Folder containing series.parquet.")
    ] = data.DEFAULT_FOLDER,
) -> None:
    """Select by day-level F1 outside each group and print held-out scores as JSON."""
    if mode not in ("online", "offline"):
        raise typer.BadParameter("Choose online or offline", param_hint="--mode")
    result = json.loads(file.read_text())
    if result.get("schema") != SCHEMA:
        raise typer.BadParameter(f"{file} is not a results file of this harness")
    candidates = {}
    for name, config in result["configs"].items():
        if ("streaming" in config["overrides"]) != (mode == "online"):
            continue
        if config["failed_windows"]:
            raise typer.BadParameter(f"{name} has failed windows")
        candidates[name] = [scoring.DayRecord(**day) for day in config["days"]]
    try:
        groups = data.load_groups(folder, group_by, result["dataset"])
        scores = scoring.grouped_validation(candidates, groups)
    except (ValueError, FileNotFoundError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(json.dumps({"mode": mode, "group_by": group_by, **scores}, indent=2))


@app.command()
def report(
    files: Annotated[list[Path], typer.Argument(help="Results files of `run`.")],
    output: Annotated[Path | None, typer.Option(help="Write the Markdown here too.")] = None,
) -> None:
    """Print the tables of one or more results files side by side (before and after)."""
    results = [json.loads(path.read_text()) for path in files]
    for path, result in zip(files, results, strict=True):
        if result.get("schema") != SCHEMA:
            raise typer.BadParameter(f"{path} is not a results file of this harness")
    markdown = report_tables.render(results)
    if output is not None:
        output.write_text(markdown)
    typer.echo(markdown)


if __name__ == "__main__":
    app()
