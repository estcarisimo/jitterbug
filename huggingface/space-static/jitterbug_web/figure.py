"""The result figure: RTT samples, minimum RTT, change points, congestion and labels.

The same figure as the Gradio demo (`huggingface/space/demo/figure.py`), drawn by matplotlib
in the worker.
"""

import io
from datetime import UTC, datetime, timedelta

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .runner import Analysis

MAX_DRAWN_SAMPLES = 50_000
"""Most RTT samples drawn. Only the drawing is thinned, never the analysis."""

INK = "#191919"
MUTED_INK = "#666666"
GRID = "#e7e7e7"
SAMPLE = "#b8bec8"
MINIMUM = "#257de0"
CONGESTED = "#dc3c3d"
LABEL = "#8a6fc0"

ASSERTIONS = {
    "congestion": "Congestion",
    "near_side_congestion": "Near-side congestion",
    "uncorrelated": "Uncorrelated",
    "no_congestion": "No congestion",
    "insufficient_samples": "Too few samples",
    "error": "Error",
}
"""Daily label values of the dataset, in display order."""


def thin(samples: np.ndarray, limit: int = MAX_DRAWN_SAMPLES) -> tuple[np.ndarray, int]:
    """
    Keep one sample in ``k``, with the smallest ``k`` that respects the limit.

    Parameters
    ----------
    samples : np.ndarray
        Shape ``(2, n)``.
    limit : int
        Most samples to keep.

    Returns
    -------
    tuple[np.ndarray, int]
        The samples to draw, and ``k``.
    """
    step = max(1, -(-samples.shape[1] // limit))
    return samples[:, ::step], step


def axis_top(samples: np.ndarray, minimum: np.ndarray) -> float:
    """
    Choose the top of the RTT axis so that rare spikes do not flatten the series.

    Parameters
    ----------
    samples, minimum : np.ndarray
        Samples and minimum-RTT intervals, shape ``(2, n)``.

    Returns
    -------
    float
        RTT in milliseconds. The minimum-RTT line always fits below it.
    """
    floor = minimum[1].min()
    top = max(np.percentile(samples[1], 99), minimum[1].max())
    return float(top + 0.08 * max(top - floor, 1.0))


def break_gaps(minimum: np.ndarray, minutes: int) -> np.ndarray:
    """
    Insert a NaN wherever the series has no samples for a while, so the line stops there.

    Parameters
    ----------
    minimum : np.ndarray
        Epochs and RTTs of the minimum-RTT intervals, shape ``(2, n)``.
    minutes : int
        Interval length.

    Returns
    -------
    np.ndarray
        The same points, plus one NaN column per gap longer than four intervals.
    """
    gaps = np.flatnonzero(np.diff(minimum[0]) > 4 * minutes * 60) + 1
    return np.insert(minimum, gaps, np.nan, axis=1)


def render(analysis: Analysis, labels: pd.DataFrame | None, narrow: bool) -> bytes:
    """
    Draw the figure.

    Parameters
    ----------
    analysis : Analysis
        The run to draw.
    labels : pd.DataFrame | None
        Daily labels of a dataset series (``Dataset.labels``); ``None`` for an upload.
    narrow : bool
        ``True`` for a portrait figure that stays readable on a phone.

    Returns
    -------
    bytes
        PNG image.
    """
    present = [] if labels is None else [a for a in ASSERTIONS if (labels.assertion == a).any()]
    main_height = 2.8 if narrow else 4.2
    label_height = (0.32 if narrow else 0.22) * len(present) + 0.1
    heights = [main_height, label_height] if present else [main_height]
    figure = Figure(
        figsize=(3.4 if narrow else 11.5, sum(heights) + (1.75 if present else 1.1)),
        dpi=240 if narrow else 130,
        layout="constrained",
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(heights), 1, sharex=True, squeeze=False, height_ratios=heights)
    rtt_axis = axes[0, 0]
    font = 8 if narrow else 10

    _draw_rtt(rtt_axis, analysis, font)
    if present and labels is not None:
        _draw_labels(axes[1, 0], labels, present, font, narrow)
    locator = mdates.AutoDateLocator(tz=UTC, minticks=3, maxticks=5 if narrow else 10)
    bottom = axes[-1, 0]
    bottom.xaxis.set_major_locator(locator)
    bottom.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=UTC))
    bottom.xaxis.get_offset_text().set(fontsize=font, color=MUTED_INK)
    bottom.set_xlabel("Time (UTC)", fontsize=font, color=MUTED_INK)
    figure.legend(
        handles=_legend_handles(),
        loc="outside upper left",
        ncols=2 if narrow else 4,
        fontsize=font,
        frameon=False,
        labelcolor=MUTED_INK,
        borderaxespad=0.2,
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return buffer.getvalue()


def _draw_rtt(axis: Axes, analysis: Analysis, font: int) -> None:
    """Draw samples, minimum RTT, change points and congested periods."""
    drawn, _ = thin(analysis.samples)
    axis.scatter(_dates(drawn[0]), drawn[1], s=2, color=SAMPLE, linewidths=0, rasterized=True)
    for period in analysis.result.get_congested_periods():
        start, end = _dates([period.start_epoch, period.end_epoch])
        axis.axvspan(start, end, color=CONGESTED, alpha=0.18, linewidth=0)
    for point in _dates(analysis.change_points):
        axis.axvline(point, color=INK, linewidth=0.7, linestyle=(0, (4, 3)))
    minutes = analysis.result.metadata["config"]["data_processing"]["minimum_interval_minutes"]
    line = break_gaps(analysis.minimum, minutes)
    axis.plot(_dates(line[0]), line[1], color=MINIMUM, linewidth=1.2)

    top = axis_top(analysis.samples, analysis.minimum)
    floor = analysis.minimum[1].min()
    axis.set_ylim(floor - 0.05 * (top - floor), top)
    above = int((analysis.samples[1] > top).sum())
    if above:
        axis.set_title(
            f"{above:,} samples above {top:.0f} ms not shown",
            loc="right",
            fontsize=font - 1,
            color=MUTED_INK,
        )
    axis.set_ylabel("RTT (ms)", fontsize=font, color=MUTED_INK)
    _style(axis, font)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def _draw_labels(
    axis: Axes, labels: pd.DataFrame, present: list[str], font: int, narrow: bool
) -> None:
    """Draw one lane per label value, with a block for each day that has it."""
    for lane, assertion in enumerate(present):
        days = labels.loc[labels.assertion == assertion, "day_utc"]
        starts = [datetime.fromisoformat(day).replace(tzinfo=UTC) for day in days]
        spans = [(mdates.date2num(start), 0.94) for start in starts]
        axis.broken_barh(spans, (lane - 0.36, 0.72), color=LABEL, linewidth=0)
    names = [ASSERTIONS[assertion] for assertion in present]
    if narrow:
        names = [name.replace(" ", "\n", 1) for name in names]
    axis.set_yticks(range(len(present)), names)
    axis.set_ylim(len(present) - 0.5, -0.5)
    axis.set_title(
        "Daily labels of the dataset (another method's output, not ground truth)",
        loc="left",
        fontsize=font,
        color=MUTED_INK,
        wrap=True,
    )
    _style(axis, font)


def _style(axis: Axes, font: int) -> None:
    """Apply the quiet axis style shared by both panels."""
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(labelsize=font, colors=MUTED_INK, length=0)


def _legend_handles() -> list[Line2D | Patch]:
    """Return one handle per mark of the RTT panel."""
    return [
        Line2D([], [], color=MINIMUM, linewidth=2, label="Minimum RTT"),
        Line2D([], [], color=SAMPLE, marker="o", markersize=4, linewidth=0, label="RTT sample"),
        Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (4, 3)), label="Change point"),
        Patch(color=CONGESTED, alpha=0.25, linewidth=0, label="Congested (Jitterbug)"),
    ]


def _dates(epochs: np.ndarray | list[float]) -> np.ndarray:
    """Convert Unix seconds to matplotlib dates (days since the Unix epoch, UTC)."""
    return np.asarray(epochs, dtype=float) / timedelta(days=1).total_seconds()
