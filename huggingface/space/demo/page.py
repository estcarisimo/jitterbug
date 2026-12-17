"""Turn an analysis into what the page shows: summary, figure, tables and downloads."""

import base64
import html
import shlex
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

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


@dataclass(frozen=True)
class Page:
    """
    The contents of the result area.

    Attributes
    ----------
    summary, figure, downloads : str
        HTML fragments.
    periods : pd.DataFrame
        One row per period, ``PERIOD_COLUMNS``.
    labels : pd.DataFrame
        One row per labeled day, ``LABEL_COLUMNS``; empty for an upload.
    """

    summary: str
    figure: str = ""
    downloads: str = ""
    periods: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=PERIOD_COLUMNS))
    labels: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=LABEL_COLUMNS))


def error_page(message: str) -> Page:
    """
    Build the page of a run that failed: the message, and no leftovers of earlier runs.

    Parameters
    ----------
    message : str
        Plain text.

    Returns
    -------
    Page
        A page with only a summary.
    """
    return Page(summary=f'<div class="jb-error" role="alert">{html.escape(message)}</div>')


def result_page(
    analysis: Analysis,
    config: JitterbugConfig,
    name: str,
    source: str,
    labels: pd.DataFrame | None = None,
) -> Page:
    """
    Build the page of a finished run.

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

    Returns
    -------
    Page
        All the fragments.
    """
    return Page(
        summary=_summary(analysis, config, name),
        figure=_figure(analysis, labels, name),
        downloads=_downloads(analysis, config, name, source),
        periods=period_table(analysis),
        labels=label_table(labels) if labels is not None else pd.DataFrame(columns=LABEL_COLUMNS),
    )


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
        Output of ``Dataset.labels``.

    Returns
    -------
    pd.DataFrame
        One row per day.
    """
    table = labels[["day_utc", "assertion", "congested_intervals"]].copy()
    table["assertion"] = table["assertion"].map(ASSERTIONS).fillna(table["assertion"])
    return table.set_axis(LABEL_COLUMNS, axis=1)


def _summary(analysis: Analysis, config: JitterbugConfig, name: str) -> str:
    """Return the heading and one paragraph that says what was found."""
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
    return f"<h2>{html.escape(name)}</h2><p><strong>{verdict}</strong><br>{facts}</p>"


def _figure(analysis: Analysis, labels: pd.DataFrame | None, name: str) -> str:
    """Return the figure in two layouts; the browser picks one by window width."""
    wide, narrow = (
        _data_uri(render(analysis, labels, narrow=narrow), "image/png") for narrow in (False, True)
    )
    congested = len(analysis.result.get_congested_periods())
    text = html.escape(
        f"RTT over time for {name}, with {len(analysis.change_points)} change points and "
        f"{congested} congested periods; the table below lists the periods."
    )
    return (
        f'<picture><source media="(max-width: 640px)" srcset="{narrow}">'
        f'<img class="jb-figure" src="{wide}" alt="{text}"></picture>'
    )


def _downloads(analysis: Analysis, config: JitterbugConfig, name: str, source: str) -> str:
    """Return download links that carry the files, so the server keeps no copy."""
    with tempfile.TemporaryDirectory() as folder:
        result_path, config_path = Path(folder) / "result.json", Path(folder) / "config.yaml"
        ResultExporter().export_to_json(analysis.result, result_path)
        config.to_file(config_path)
        result, settings = result_path.read_bytes(), config_path.read_bytes()
    stem = name.split(".")[0] or "series"
    links = "".join(
        f'<a class="jb-download" download="{html.escape(stem)}-{file}" '
        f'href="{_data_uri(content, mime)}">{label}</a>'
        for file, content, mime, label in (
            ("result.json", result, "application/json", "Result (JSON)"),
            ("config.yaml", settings, "application/yaml", "Configuration (YAML)"),
        )
    )
    config_name = f"{stem}-config.yaml"
    command = html.escape(
        shlex.join(
            ["jitterbug", "analyze", source, "--config", config_name, "--output", "result.json"]
        )
    )
    return f"<p>{links}</p><p>Same run on your computer:</p><pre><code>{command}</code></pre>"


def _data_uri(content: bytes, mime: str) -> str:
    """Encode a file as a ``data:`` URI."""
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


def _utc(epoch: float) -> str:
    """Format Unix seconds as a UTC date and time."""
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%d %H:%M")


def _yes(value: bool) -> str:
    """Spell a flag."""
    return "Yes" if value else "No"
