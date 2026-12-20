"""
Data side of the evaluation harness: the Hugging Face dataset, analysis windows and hosts.

The dataset (``estcarisimo/jitterbug-tslp-rtt``) is never in Git. It is read from a folder
holding ``rtt.parquet`` and ``labels.parquet``; when the files are missing they are fetched
with ``huggingface/dataset/download.py``, which pins the revision of ``manifest.json`` and
checks the digests.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import eval_scoring as scoring
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_SCRIPTS = ROOT / "huggingface" / "dataset"
DEFAULT_FOLDER = DATASET_SCRIPTS / "data"
FILES = ("rtt.parquet", "labels.parquet")


@dataclass(frozen=True)
class Window:
    """
    One analysis window: the raw RTT samples of a series over at most ``window_days``.

    Attributes
    ----------
    series_id : str
        Series the window belongs to.
    index : int
        Position of the window in its series, from 0.
    epochs, rtt : np.ndarray
        Sample times (Unix seconds) and RTTs (ms), sorted by time.
    bins : int
        Minimum-RTT bins with data.
    """

    series_id: str
    index: int
    epochs: np.ndarray
    rtt: np.ndarray
    bins: int

    def frame(self) -> pd.DataFrame:
        """Return the samples as the DataFrame Jitterbug loads."""
        return pd.DataFrame({"epoch": self.epochs, "rtt": self.rtt})


@dataclass(frozen=True)
class Host:
    """
    A quiet stretch that planted changes are added to: raw samples of consecutive
    ``no_congestion`` days of one series.
    """

    series_id: str
    start_day: str
    days: int
    epochs: np.ndarray
    rtt: np.ndarray

    def frame(self) -> pd.DataFrame:
        """Return the samples as the DataFrame Jitterbug loads."""
        return pd.DataFrame({"epoch": self.epochs, "rtt": self.rtt})


def manifest() -> dict[str, Any]:
    """Return ``huggingface/dataset/manifest.json``."""
    loaded: dict[str, Any] = json.loads((DATASET_SCRIPTS / "manifest.json").read_text())
    return loaded


def _verify_file(path: Path, pinned: dict[str, Any]) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != pinned["files"][path.name]["sha256"]:
        raise ValueError(
            f"{path} is not the file of revision {pinned['revision']} "
            "(digest differs from huggingface/dataset/manifest.json)"
        )


def load_groups(folder: Path, group_by: str, dataset: dict[str, str]) -> dict[str, str]:
    """Map series to networks or monitors from the same revision as the results."""
    if group_by not in ("neighbor_id", "monitor_id"):
        raise ValueError("Choose neighbor_id or monitor_id")
    pinned = manifest()
    if any(dataset.get(key) != pinned[key] for key in ("repo_id", "revision")):
        raise ValueError("Results do not match the pinned dataset revision")
    path = folder / "series.parquet"
    _verify_file(path, pinned)
    series = pd.read_parquet(path, columns=["series_id", group_by])
    return series.set_index("series_id")[group_by].astype(str).to_dict()


def ensure_dataset(folder: Path, download: bool = True) -> dict[str, Any]:
    """
    Make sure the dataset is in ``folder`` and matches the manifest.

    Parameters
    ----------
    folder : Path
        Folder with (or for) the Parquet files.
    download : bool
        Fetch missing files with ``huggingface/dataset/download.py`` (needs ``uv`` and the
        network).

    Returns
    -------
    dict[str, Any]
        ``repo_id``, ``revision`` and ``folder``, for the results file.

    Raises
    ------
    FileNotFoundError
        If a file is missing and ``download`` is off.
    ValueError
        If a file does not have the digest of the manifest.
    """
    pinned = manifest()
    if any(not (folder / name).is_file() for name in FILES):
        if not download:
            raise FileNotFoundError(
                f"{folder} does not hold {', '.join(FILES)}; fetch them with "
                f"`uv run huggingface/dataset/download.py {folder}`"
            )
        subprocess.run(
            ["uv", "run", str(DATASET_SCRIPTS / "download.py"), str(folder)],
            check=True,
        )
    for name in FILES:
        _verify_file(folder / name, pinned)
    return {
        "repo_id": pinned["repo_id"],
        "revision": pinned["revision"],
        "folder": str(folder),
    }


def load_tables(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read the samples and the labels.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``rtt`` (``series_id``, ``epoch``, ``rtt_ms``, sorted) and ``labels``
        (``series_id``, ``day_utc``, ``congested_intervals``, ``assertion``).
    """
    rtt = pd.read_parquet(folder / "rtt.parquet", columns=["series_id", "epoch", "rtt_ms"])
    labels = pd.read_parquet(folder / "labels.parquet")
    return rtt.sort_values(["series_id", "epoch"], kind="stable"), labels


def label_map(labels: pd.DataFrame) -> dict[tuple[str, str], tuple[str, int]]:
    """Return ``(series_id, day) -> (assertion, congested_intervals)``."""
    return {
        (str(row.series_id), str(row.day_utc)): (str(row.assertion), int(row.congested_intervals))
        for row in labels.itertuples()
    }


def build_windows(
    rtt: pd.DataFrame,
    window_days: int,
    min_window_bins: int,
    bin_seconds: int,
    series: list[str] | None = None,
) -> tuple[list[Window], list[dict[str, Any]]]:
    """
    Cut every series into consecutive analysis windows.

    Parameters
    ----------
    rtt : pd.DataFrame
        Samples of :func:`load_tables`.
    window_days : int
        Length of a window. Offline Bayesian detection needs time and memory quadratic in
        the number of bins, so long series cannot be analyzed whole.
    min_window_bins : int
        Windows with fewer bins (the tail of a long series, mostly) are dropped.
    bin_seconds : int
        Length of a minimum-RTT bin.
    series : list[str] or None
        Series to keep; all of them by default.

    Returns
    -------
    tuple[list[Window], list[dict[str, Any]]]
        The windows, and one record per dropped window (``series_id``, ``index``, ``bins``).
    """
    windows: list[Window] = []
    dropped: list[dict[str, Any]] = []
    for series_id, one in rtt.groupby("series_id", sort=True):
        if series is not None and series_id not in series:
            continue
        epochs = one["epoch"].to_numpy()
        values = one["rtt_ms"].to_numpy(dtype=float)
        starts = scoring.window_starts(float(epochs[0]), float(epochs[-1]), window_days)
        edges = np.searchsorted(epochs, [*starts, float(epochs[-1]) + 1])
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            bins = len(np.unique(epochs[low:high] // bin_seconds))
            if bins < min_window_bins:
                dropped.append({"series_id": str(series_id), "index": index, "bins": bins})
                continue
            windows.append(Window(str(series_id), index, epochs[low:high], values[low:high], bins))
    return windows, dropped


def build_hosts(
    rtt: pd.DataFrame,
    labels: pd.DataFrame,
    host_days: int,
    hosts_per_series: int,
    max_hosts: int,
    bin_seconds: int,
    min_day_coverage: float = 0.95,
    series: list[str] | None = None,
) -> list[Host]:
    """
    Pick the quiet stretches that host planted changes.

    Hosts are blocks of ``host_days`` consecutive ``no_congestion`` days with at least
    ``min_day_coverage`` of their bins (:func:`eval_scoring.quiet_blocks`). To spread them
    over the dataset the first block of every series is taken, then the second, and so on,
    up to ``hosts_per_series`` per series and ``max_hosts`` in all; the choice depends only
    on the data.
    """
    bins_per_day = scoring.DAY_SECONDS // bin_seconds
    candidates: dict[str, list[Host]] = {}
    for series_id, one in rtt.groupby("series_id", sort=True):
        if series is not None and series_id not in series:
            continue
        own = labels[labels["series_id"] == series_id]
        assertions = {
            scoring.day_from_string(day): assertion
            for day, assertion in zip(own["day_utc"], own["assertion"], strict=True)
        }
        epochs = one["epoch"].to_numpy()
        values = one["rtt_ms"].to_numpy(dtype=float)
        bins = scoring.count_by_day(np.unique(epochs // bin_seconds) * bin_seconds)
        blocks = scoring.quiet_blocks(
            assertions, bins, host_days, int(np.ceil(min_day_coverage * bins_per_day))
        )
        for start in blocks[:hosts_per_series]:
            low, high = np.searchsorted(
                epochs, [start * scoring.DAY_SECONDS, (start + host_days) * scoring.DAY_SECONDS]
            )
            candidates.setdefault(str(series_id), []).append(
                Host(
                    str(series_id),
                    scoring.day_string(start),
                    host_days,
                    epochs[low:high],
                    values[low:high],
                )
            )
    hosts: list[Host] = []
    for rank in range(hosts_per_series):
        for series_id in sorted(candidates):
            if rank < len(candidates[series_id]):
                hosts.append(candidates[series_id][rank])
    return hosts[:max_hosts]
