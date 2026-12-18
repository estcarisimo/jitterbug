"""
Run one Jitterbug analysis in a separate process, within fixed limits.

The analysis itself is `jitterbug.JitterbugAnalyzer`; this module only checks the input
against the limits and turns failures into messages for the visitor. A process, unlike a
thread, can be stopped when it takes too long and can have its memory capped. Processes
are forked from a server that has already imported the libraries, so starting one is fast.
"""

import logging
import multiprocessing
import resource
import sys
import traceback
from dataclasses import dataclass
from multiprocessing.connection import Connection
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
        both detectors at least quadratic time.
    seconds : float
        Longest run.
    memory_mb : int
        Memory an analysis may allocate on top of the imported libraries.
    """

    upload_mb: int = 20
    rows: int = 200_000
    intervals: int = 3_000
    seconds: float = 120
    memory_mb: int = 3_072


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
    Reject a series that is too long for the detectors, and say which interval would fit.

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
        f"most {limits.intervals:,}. {advice}"
    )


def analyze(source: Path | pd.DataFrame, config: JitterbugConfig, limits: Limits) -> Analysis:
    """
    Check the input against the limits and analyze it, in the current process.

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
    # A small compressed file can expand to any size; the memory cap of `run` stops that.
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


def run(source: Path | pd.DataFrame, config: JitterbugConfig, limits: Limits = LIMITS) -> Analysis:
    """
    Run :func:`analyze` in its own process and stop it at the time limit.

    Parameters
    ----------
    source : Path | pd.DataFrame
        A file, or raw rows.
    config : JitterbugConfig
        Complete configuration.
    limits : Limits
        Limits in force.

    Returns
    -------
    Analysis
        The analysis.

    Raises
    ------
    AnalysisError
        With a message for the visitor, for every failure.
    """
    context = _context()
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_work, args=(sender, source, config, limits), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(limits.seconds):
            raise AnalysisError(
                f"The analysis was stopped after {limits.seconds:.0f} seconds. Try a longer "
                "minimum-RTT interval or the other detector."
            )
        outcome = receiver.recv()
    except EOFError as e:
        logger.error("The analysis process ended without a result")
        raise AnalysisError(_OUT_OF_MEMORY) from e
    finally:
        process.kill()
        process.join()
        receiver.close()
    if isinstance(outcome, Analysis):
        return outcome
    raise AnalysisError(outcome)


_OUT_OF_MEMORY = (
    "The analysis needed more memory than the demo allows. Try a longer minimum-RTT interval "
    "or a shorter series."
)


def warm_up() -> None:
    """Start the process server, so that the first visitor does not wait for the imports."""
    process = _context().Process(target=int, daemon=True)
    process.start()
    process.join()


def _context() -> multiprocessing.context.ForkServerContext:
    """Return the fork server context, with the slow imports done once in the server."""
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(
        [
            __name__,
            # Jitterbug imports these when it first needs them.
            "ruptures",
            "bayesian_changepoint_detection.bayesian_models",
            "pyarrow.parquet",
        ]
    )
    return context


def _work(
    sender: Connection, source: Path | pd.DataFrame, config: JitterbugConfig, limits: Limits
) -> None:
    """Entry point of the process: send an `Analysis`, or the text of an error."""
    # Otherwise JitterbugAnalyzer configures INFO logging, which names uploaded files.
    logging.basicConfig(level=logging.WARNING)
    try:
        _cap_memory(limits.memory_mb)
        outcome: Analysis | str = analyze(source, config, limits)
    except AnalysisError as e:
        outcome = str(e)
    except MemoryError:
        outcome = _OUT_OF_MEMORY
    except Exception as e:
        outcome = _describe(e, source)
    sender.send(outcome)
    sender.close()


def _describe(error: Exception, source: Path | pd.DataFrame) -> str:
    """Turn a library error into a message, without the server's path to the file."""
    text = str(error)
    if "alloc" in text.lower():  # the detectors and readers wrap MemoryError in other errors
        return _OUT_OF_MEMORY
    if not isinstance(error, ValueError | ImportError):
        # Not the message, which could quote an uploaded file.
        where = "".join(traceback.format_tb(error.__traceback__))
        logger.error("Analysis failed: %s\n%s", type(error).__name__, where)
        return "The analysis failed with an unexpected error."
    if isinstance(source, Path):
        text = text.replace(str(source), source.name)
    return f"Jitterbug could not read this input: {text}"


def _cap_memory(megabytes: int) -> None:
    """Limit the address space to its current size plus ``megabytes`` (Linux only)."""
    if sys.platform != "linux":
        return
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    limit = pages * resource.getpagesize() + megabytes * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
