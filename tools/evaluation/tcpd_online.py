"""
Score Jitterbug's online detector on the Turing Change Point Dataset (TCPD).

TCPD (van den Burg and Williams, 2020) holds real series whose change points five
annotators marked. The ``bayesian-changepoint`` repository has a benchmark for it
(``benchmarks/tcpd.py``: the loader, with TCPD's checksums, and TCPDBench's F1 and covering
metrics). That folder is not part of the installed package, so this script takes its path:

    git clone https://github.com/estcarisimo/bayesian_changepoint_detection
    uv run python tools/evaluation/tcpd_online.py \
        --benchmarks bayesian_changepoint_detection/benchmarks \
        --configs tools/evaluation/configs.yaml --only online-bocpd --only online-bocpd-raw

Every univariate series without missing values goes through the online back end of each
configuration, one value per 15-minute bin, twice: as TCPDBench's loader gives it (zero
mean, unit variance) and in its own unit. ``push`` drops values that are not positive, so
each series is shifted to start at 1 above its minimum. The locations the back end reports
(the first value of each new segment, without the stream start) are scored against all
annotators. TCPD's series are not RTT series: the scores say how the detector's settings
behave on annotated changes, not how Jitterbug infers congestion.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import eval_runner as runner
import numpy as np
import typer
import yaml

from jitterbug.streaming import create_online_analyzer

BIN_SECONDS = 900
INPUTS = ("standardized", "raw")

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def detect(overrides: dict[str, Any], values: np.ndarray) -> list[int]:
    """Return the indices at which the online back end of ``overrides`` reports a change."""
    analyzer = create_online_analyzer(runner.build_config(overrides))
    shifted = values - values.min() + 1.0
    for index, value in enumerate(shifted):
        analyzer.push(float(index * BIN_SECONDS), float(value))
    analyzer.flush()
    found = runner.online_outcome(analyzer.events)["change_points"]
    return sorted(round(epoch / BIN_SECONDS) for epoch in found)


def raw_series(benchmark: Any, name: str) -> np.ndarray:
    """Return a univariate TCPD series in its own unit, from the benchmark's cache."""
    record = json.loads((Path(benchmark.CACHE) / f"{name}.json").read_text())
    return np.array(record["series"][0]["raw"], dtype=np.float64)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def render(results: dict[str, Any]) -> str:
    """Return the Markdown table of a results mapping: one row per input and configuration."""
    names = list(results["configs"])
    lines = [
        f"{results['series_scored']} univariate TCPD series, F1 (margin 5) and covering "
        "against all annotators, mean over the series.",
        "",
        "| input | configuration | F1 | cover | locations reported | "
        f"series whose locations differ from `{names[0]}` |",
        "|---|---|---|---|---|---|",
    ]
    for kind in INPUTS:
        for name in names:
            rows = [series[kind][name] for series in results["series"].values()]
            first = [series[kind][names[0]] for series in results["series"].values()]
            moved = sum(a["cps"] != b["cps"] for a, b in zip(rows, first, strict=True))
            lines.append(
                f"| {kind} | {name} | {_mean([r['f1'] for r in rows]):.3f} | "
                f"{_mean([r['cover'] for r in rows]):.3f} | "
                f"{sum(len(r['cps']) for r in rows)} | {moved} |"
            )
    return "\n".join(lines) + "\n"


@app.command()
def main(
    benchmarks: Annotated[
        Path, typer.Option(help="`benchmarks` folder of a bayesian-changepoint checkout.")
    ],
    configs_file: Annotated[
        Path, typer.Option("--configs", help="YAML file of named configurations.")
    ] = Path(__file__).resolve().parent / "configs.yaml",
    only: Annotated[
        list[str] | None, typer.Option(help="Online configuration to run (repeatable).")
    ] = None,
    output: Annotated[Path | None, typer.Option(help="Write the JSON results here.")] = None,
) -> None:
    """Score the online configurations on TCPD and print the table."""
    if not (benchmarks / "tcpd.py").is_file():
        raise typer.BadParameter(f"{benchmarks} does not hold tcpd.py")
    sys.path.insert(0, str(benchmarks.resolve()))
    import tcpd as benchmark  # the library's benchmark module: loader and metrics

    logging.getLogger("jitterbug").setLevel(logging.ERROR)
    loaded = yaml.safe_load(configs_file.read_text())
    configs = {
        name: overrides
        for name, overrides in loaded.items()
        if runner.is_online(overrides) and (not only or name in only)
    }
    if not configs:
        raise typer.BadParameter("no online configuration selected")

    results: dict[str, Any] = {"configs": configs, "series": {}}
    for name, (data, marks, dimensions) in benchmark.load_tcpd().items():
        if data is None or dimensions != 1:
            continue
        inputs = {"standardized": data[:, 0], "raw": raw_series(benchmark, name)}
        results["series"][name] = {
            kind: {
                config: benchmark._scores(marks, detect(overrides, values), len(values))
                for config, overrides in configs.items()
            }
            for kind, values in inputs.items()
        }
        typer.echo(f"{name}: done", err=True)
    results["series_scored"] = len(results["series"])
    if output is not None:
        output.write_text(json.dumps(results, indent=1) + "\n")
    typer.echo(render(results))


if __name__ == "__main__":
    app()
