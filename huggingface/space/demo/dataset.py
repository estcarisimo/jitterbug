"""Access to the Jitterbug TSLP RTT dataset, on the Hugging Face Hub or in a local folder."""

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

DATASET_REPO_ID = "estcarisimo/jitterbug-tslp-rtt"
"""Dataset repository. This constant and `DATASET_REVISION` are the only places to change."""
DATASET_REVISION = "v1.0.0"
"""Pinned tag (or commit) of the dataset repository."""
DATASET_DIR_VARIABLE = "DATASET_DIR"
"""Environment variable naming a local folder to read instead of the Hub."""

RTT_FILE = "rtt.parquet"
SERIES_FILE = "series.parquet"
LABELS_FILE = "labels.parquet"
RTT_COLUMN = "rtt_ms"
SERIES_COLUMN = "series_id"


@dataclass(frozen=True)
class Dataset:
    """
    The three Parquet files of the dataset.

    Attributes
    ----------
    rtt_path, series_path, labels_path : Path
        Local copies of the files.
    origin : str
        What the footer shows: the pinned revision, or that the files are a local copy.
    """

    rtt_path: Path
    series_path: Path
    labels_path: Path
    origin: str

    @cached_property
    def series(self) -> pd.DataFrame:
        """One row per series, indexed by ``series_id``."""
        return pd.read_parquet(self.series_path).set_index(SERIES_COLUMN).sort_index()

    @cached_property
    def _labels(self) -> pd.DataFrame:
        return pd.read_parquet(self.labels_path)

    def labels(self, series_id: str) -> pd.DataFrame:
        """
        Return the daily labels of one series.

        Parameters
        ----------
        series_id : str
            Series identifier, ``s001`` to ``s115``.

        Returns
        -------
        pd.DataFrame
            ``day_utc``, ``assertion`` and ``congested_intervals``, in day order.
        """
        rows = self._labels[self._labels[SERIES_COLUMN] == series_id]
        columns = ["day_utc", "assertion", "congested_intervals"]
        return rows.sort_values("day_utc")[columns].reset_index(drop=True)

    def samples(self, series_id: str) -> pd.DataFrame:
        """
        Return the RTT samples of one series.

        Parameters
        ----------
        series_id : str
            Series identifier.

        Returns
        -------
        pd.DataFrame
            ``series_id``, ``epoch`` and ``rtt_ms``.
        """
        return pd.read_parquet(
            self.rtt_path,
            columns=[SERIES_COLUMN, "epoch", RTT_COLUMN],
            filters=[(SERIES_COLUMN, "==", series_id)],
        )


def open_dataset() -> Dataset:
    """
    Open the local folder named by ``DATASET_DIR``, or download the pinned revision.

    Returns
    -------
    Dataset
        The dataset, with all three files on disk.

    Raises
    ------
    FileNotFoundError
        If ``DATASET_DIR`` is set and a file is missing from it.
    """
    names = (RTT_FILE, SERIES_FILE, LABELS_FILE)
    folder = os.environ.get(DATASET_DIR_VARIABLE)
    if folder:
        paths = [Path(folder) / name for name in names]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"{DATASET_DIR_VARIABLE} has no {path.name}: {path}")
        return Dataset(*paths, origin="local copy")

    from huggingface_hub import hf_hub_download

    paths = [
        Path(
            hf_hub_download(DATASET_REPO_ID, name, repo_type="dataset", revision=DATASET_REVISION)
        )
        for name in names
    ]
    return Dataset(*paths, origin=f"revision {DATASET_REVISION}")
