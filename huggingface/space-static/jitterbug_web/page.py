"""
Turn an analysis into what the page shows, as plain data.

The page builds its HTML from this with ``textContent``, never ``innerHTML``, so names and
messages need no escaping here.
"""

import base64
import shlex
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from jitterbug import JitterbugConfig
from jitterbug.io import ResultExporter

from .figure import ASSERTIONS, render
from .runner import Analysis

PERIOD_COLUMNS = [
    "Congested",
    "Start (UTC)",
    "End (UTC)",
    "Hours",
    "Latency change (ms)",
    "Latency jump",
    "Jitter metric",
    "Jitter change",
]
LABEL_COLUMNS = ["Day (UTC)", "Label", "Intervals with elevated latency (of 96)"]


def result_page(
    analysis: Analysis,
    config: JitterbugConfig,
    name: str,
    source: str,
    labels: pd.DataFrame | None = None,
    narrow: bool = False,
) -> dict[str, Any]:
    """
    Describe a finished run.

    Parameters
    ----------
    analysis : Analysis
        The run.
    config : JitterbugConfig
        The configuration used.
    name : str
        Series id or file name, for the heading and the download names.
    source : str
        File name to use in the equivalent ``jitterbug analyze`` command.
    labels : pd.DataFrame | None
        Daily labels of a dataset series.
    narrow : bool
        Draw the portrait figure, for a phone.

    Returns
    -------
    dict[str, Any]
        ``name``, ``verdict``, ``facts``, ``figure`` (base64 PNG), ``figure_text``,
        ``periods`` and ``labels`` (``columns`` and ``rows``), ``congested`` (row flags),
        ``files`` (name to text) and ``command``.
    """
    stem = name.split(".")[0] or "series"
    config_name = f"{stem}-config.yaml"
    periods = period_table(analysis)
    return {
        "name": name,
        **_summary(analysis, config),
        "figure": base64.b64encode(render(analysis, labels, narrow=narrow)).decode("ascii"),
        "figure_text": (
            f"RTT over time for {name}, with {len(analysis.change_points)} change points and "
            f"{len(analysis.result.get_congested_periods())} congested periods; the table "
            "below lists the periods."
        ),
        "periods": _table(periods),
        "congested": [period.is_congested for period in analysis.result.inferences],
        "labels": _table(label_table(labels)) if labels is not None else None,
        "files": _files(analysis, config, stem),
        "command": shlex.join(
            ["jitterbug", "analyze", source, "--config", config_name, "--output", "result.json"]
        ),
    }


def period_table(analysis: Analysis) -> pd.DataFrame:
    """
    Tabulate the periods of a result.

    Parameters
    ----------
    analysis : Analysis
        The run.

    Returns
    -------
    pd.DataFrame
        One row per classified period, in time order.
    """
    rows = []
    for period in analysis.result.inferences:
        jump, jitter = period.latency_jump, period.jitter_analysis
        rows.append(
            (
                _yes(period.is_congested),
                _utc(period.start_epoch),
                _utc(period.end_epoch),
                round((period.end_epoch - period.start_epoch) / 3600, 1),
                round(jump.magnitude, 2) if jump else None,
                _yes(jump.has_jump) if jump else None,
                round(jitter.jitter_metric, 3) if jitter else None,
                _yes(jitter.has_significant_jitter) if jitter else None,
            )
        )
    return pd.DataFrame(rows, columns=PERIOD_COLUMNS)


def label_table(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Tabulate the daily labels with readable names.

    Parameters
    ----------
    labels : pd.DataFrame
        Output of ``Catalog.labels``.

    Returns
    -------
    pd.DataFrame
        One row per day.
    """
    table = labels[["day_utc", "assertion", "congested_intervals"]].copy()
    table["assertion"] = table["assertion"].map(ASSERTIONS).fillna(table["assertion"])
    return table.set_axis(LABEL_COLUMNS, axis=1)


def _summary(analysis: Analysis, config: JitterbugConfig) -> dict[str, str]:
    """Return one sentence that says what was found, and one with the numbers behind it."""
    result = analysis.result
    periods, congested = result.inferences, result.get_congested_periods()
    facts = (
        f"{analysis.samples.shape[1]:,} RTT samples, {analysis.minimum.shape[1]:,} intervals of "
        f"{config.data_processing.minimum_interval_minutes} minutes, "
        f"{len(analysis.change_points):,} change points "
        f"({config.change_point_detection.algorithm})."
    )
    if congested:
        hours = result.get_total_congestion_duration() / 3600
        total = sum(p.end_epoch - p.start_epoch for p in periods) / 3600
        verdict = (
            f"Congestion in {len(congested)} of {len(periods)} periods: {hours:,.1f} of the "
            f"{total:,.1f} hours classified."
        )
    elif periods:
        verdict = f"No congestion in the {len(periods)} periods classified."
    else:
        verdict = (
            "No period to classify: Jitterbug compares each period between two change points "
            "with the previous one, and found too few change points."
        )
    return {"verdict": verdict, "facts": facts}


def _files(analysis: Analysis, config: JitterbugConfig, stem: str) -> dict[str, str]:
    """Return the result and the configuration, as the CLI would write them."""
    with tempfile.TemporaryDirectory() as folder:
        result_path, config_path = Path(folder) / "result.json", Path(folder) / "config.yaml"
        ResultExporter().export_to_json(analysis.result, result_path)
        config.to_file(config_path)
        return {
            f"{stem}-result.json": result_path.read_text(),
            f"{stem}-config.yaml": config_path.read_text(),
        }


def _table(frame: pd.DataFrame) -> dict[str, list]:
    """Return columns and rows, with missing values as ``None``."""
    rows = frame.astype(object).where(frame.notna(), None).values.tolist()
    return {"columns": list(frame.columns), "rows": rows}


def _utc(epoch: float) -> str:
    """Format Unix seconds as a UTC date and time."""
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M")


def _yes(value: bool) -> str:
    """Spell a flag."""
    return "Yes" if value else "No"
