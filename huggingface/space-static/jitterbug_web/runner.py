"""
Run one Jitterbug analysis within fixed limits.

The analysis itself is `jitterbug.JitterbugAnalyzer`; this module only checks the input
against the limits and turns failures into messages for the visitor. In the browser it runs
in a Web Worker, which the page stops at the time limit (``Limits.seconds``).
"""

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jitterbug import JitterbugAnalyzer, JitterbugConfig
from jitterbug.io import DataLoader
from jitterbug.models import CongestionInferenceResult, RTTDataset

from .settings import INTERVAL_CHOICES

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Limits:
    """
    What one analysis may use; the README explains the values.

    Attributes
    ----------
    upload_mb : int
        Largest upload, in megabytes.
    rows : int
        Most rows in a file.
    intervals : int
        Most minimum-RTT intervals. ``ruptures`` needs memory quadratic in this number, and
        WebAssembly gives a page at most 4 GB.
    seconds : float
        Longest run; the page stops the worker after it. The visitor can stop it sooner.
    """

    upload_mb: int = 20
    rows: int = 200_000
    intervals: int = 3_000
    seconds: float = 300

    def to_dict(self) -> dict[str, float]:
        """Return the limits, for the page."""
        return asdict(self)


LIMITS = Limits()


class AnalysisError(Exception):
    """A failure to show to the visitor; the message is meant for them."""


@dataclass(frozen=True)
class Analysis:
    """
    Everything the page shows about one run.

    Attributes
    ----------
    result : CongestionInferenceResult
        The result as the library returned it.
    samples : np.ndarray
        Epochs and RTTs (ms) of every analyzed sample, shape ``(2, n)``.
    minimum : np.ndarray
        Epochs and RTTs (ms) of the minimum-RTT intervals, shape ``(2, n)``.
    change_points : list[float]
        Epochs of the change points.
    """

    result: CongestionInferenceResult
    samples: np.ndarray
    minimum: np.ndarray
    change_points: list[float]


def interval_count(epochs: np.ndarray, minutes: int) -> int:
    """
    Count the minimum-RTT intervals that hold at least one sample.

    Parameters
    ----------
    epochs : np.ndarray
        Sample times, Unix seconds.
    minutes : int
        Interval length.

    Returns
    -------
    int
        Number of points the change point detector would receive.
    """
    return len(np.unique(epochs // (minutes * 60)))


def check_intervals(epochs: np.ndarray, minutes: int, limits: Limits) -> None:
    """
    Reject a series that is too long for the detector, and say which interval would fit.

    Parameters
    ----------
    epochs : np.ndarray
        Sample times, Unix seconds.
    minutes : int
        Interval length.
    limits : Limits
        Limits in force.

    Raises
    ------
    AnalysisError
        If there are more than ``limits.intervals`` intervals.
    """
    count = interval_count(epochs, minutes)
    if count <= limits.intervals:
        return
    fitting = [
        choice
        for choice in INTERVAL_CHOICES
        if choice > minutes and interval_count(epochs, choice) <= limits.intervals
    ]
    advice = (
        f"Set the minimum-RTT interval to {fitting[0]} minutes or more."
        if fitting
        else "Use a shorter series, or install Jitterbug and run it on your computer."
    )
    raise AnalysisError(
        f"This series has {count:,} intervals of {minutes} minutes; the demo analyzes at "
        f"most {limits.intervals:,} in the browser. {advice}"
    )


def analyze(
    source: Path | pd.DataFrame, config: JitterbugConfig, limits: Limits = LIMITS
) -> Analysis:
    """
    Check the input against the limits and analyze it.

    Parameters
    ----------
    source : Path | pd.DataFrame
        A file in any format Jitterbug reads, or raw rows.
    config : JitterbugConfig
        Complete configuration, ``input`` included.
    limits : Limits
        Limits in force.

    Returns
    -------
    Analysis
        The result and the series to draw.

    Raises
    ------
    AnalysisError
        If the input is over a limit or too short.
    ValueError
        If Jitterbug cannot read the input.
    """
    loader = DataLoader(config.input)
    rows = (
        len(source) if isinstance(source, pd.DataFrame) else len(loader.read_raw(source)[1].frame)
    )
    if rows > limits.rows:
        raise AnalysisError(f"The file has {rows:,} rows; the demo reads at most {limits.rows:,}.")
    data = (
        loader.load_from_dataframe(source)
        if isinstance(source, pd.DataFrame)
        else loader.load_from_file(source)
    )
    samples = _as_array(data)
    minutes = config.data_processing.minimum_interval_minutes
    check_intervals(samples[0], minutes, limits)

    analyzer = JitterbugAnalyzer(config)
    # JitterbugAnalyzer configures INFO logging; the worker's console does not need it.
    logging.getLogger().setLevel(logging.WARNING)
    result = analyzer.analyze(data)
    if "error" in result.metadata or analyzer.min_rtt_data is None:
        raise AnalysisError(
            f"The series is too short: it needs samples in at least two intervals of "
            f"{minutes} minutes."
        )
    return Analysis(
        result=result,
        samples=samples,
        minimum=_as_array(analyzer.min_rtt_data),
        change_points=[point.epoch for point in analyzer.change_points or []],
    )


def _as_array(data: RTTDataset) -> np.ndarray:
    """Return epochs and RTTs as the two rows of one array."""
    return np.array([(m.epoch, m.rtt_value) for m in data.measurements], dtype=float).T
