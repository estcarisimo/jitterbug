"""
The Jitterbug TSLP RTT dataset, read over HTTP at a pinned revision.

``series.parquet`` and ``labels.parquet`` are small and fetched whole. ``rtt.parquet`` holds
every series; reading one fetches only the file footer and the three columns it needs of the
row groups that can hold the series, with HTTP range requests, about half of the file.
"""

import io
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import pandas as pd
import pyarrow.parquet as pq

DATASET_REPO_ID = "estcarisimo/jitterbug-tslp-rtt"
"""Dataset repository. This constant and `DATASET_REVISION` are the only places to change."""
DATASET_REVISION = "v1.0.0"
"""Pinned tag (or commit) of the dataset repository."""
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_REPO_ID}"

RTT_FILE = "rtt.parquet"
SERIES_FILE = "series.parquet"
LABELS_FILE = "labels.parquet"
RTT_COLUMN = "rtt_ms"
SERIES_COLUMN = "series_id"
SAMPLE_COLUMNS = (SERIES_COLUMN, "epoch", RTT_COLUMN)
LABEL_COLUMNS = ("day_utc", "assertion", "congested_intervals")

TAIL_BYTES = 64 * 1024
"""Bytes fetched from the end of a file to find its footer; one request is usually enough."""

Fetch = Callable[[str, str], Awaitable[tuple[bytes, int]]]
"""
``fetch(url, range_header)`` returns the body of a range request and the size of the file.

The browser implementation is `fetch_range` in :mod:`jitterbug_web.worker_api`; the tests
read a local file.
"""


def file_url(name: str) -> str:
    """
    Return the download URL of a dataset file at the pinned revision.

    Parameters
    ----------
    name : str
        File name, such as ``rtt.parquet``.

    Returns
    -------
    str
        A ``resolve`` URL of the Hub; it answers range requests and allows any origin.
    """
    return f"{DATASET_URL}/resolve/{DATASET_REVISION}/{name}"


class SparseFile(io.RawIOBase):
    """
    A read-only file of known size of which only some byte ranges are present.

    Reading outside them raises `OSError`, so a wrong range computation fails loudly instead
    of returning zeros.

    Parameters
    ----------
    size : int
        Size of the whole file.
    chunks : dict[int, bytes]
        Start offset and content of each present range.
    """

    def __init__(self, size: int, chunks: dict[int, bytes]) -> None:
        super().__init__()
        self._size = size
        self._chunks = sorted(chunks.items())
        self._position = 0

    def readable(self) -> bool:
        """Return ``True``."""
        return True

    def seekable(self) -> bool:
        """Return ``True``."""
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the position, as `io.RawIOBase.seek` does."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = max(0, base + offset)
        return self._position

    def tell(self) -> int:
        """Return the position."""
        return self._position

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read from the present range that holds the position."""
        wanted = min(len(buffer), self._size - self._position)
        if wanted <= 0:
            return 0
        for start, content in self._chunks:
            offset = self._position - start
            if offset >= 0 and offset + wanted <= len(content):
                buffer[:wanted] = content[offset : offset + wanted]
                self._position += wanted
                return wanted
        raise OSError(f"bytes {self._position}-{self._position + wanted - 1} were not fetched")


def footer_length(tail: bytes) -> int:
    """
    Return the length of the Parquet footer, metadata and trailer included.

    Parameters
    ----------
    tail : bytes
        The last bytes of the file, at least 8.

    Returns
    -------
    int
        Bytes from the start of the footer metadata to the end of the file.

    Raises
    ------
    ValueError
        If the file does not end with the Parquet magic bytes.
    """
    if len(tail) < 8 or tail[-4:] != b"PAR1":
        raise ValueError("not a Parquet file")
    return int.from_bytes(tail[-8:-4], "little") + 8


@dataclass
class RemoteParquet:
    """
    A Parquet file on a web server that answers range requests.

    Fetched ranges are kept, so a second series in the same row group costs no download.

    Attributes
    ----------
    url : str
        Address of the file.
    fetch : Fetch
        Range request function.
    """

    url: str
    fetch: Fetch
    _size: int = 0
    _chunks: dict[int, bytes] = field(default_factory=dict)
    _metadata: pq.FileMetaData | None = None
    downloaded: int = 0
    """Bytes fetched so far."""

    async def _get(self, range_header: str) -> tuple[bytes, int]:
        """Make one range request and count its bytes."""
        content, size = await self.fetch(self.url, range_header)
        self.downloaded += len(content)
        return content, size

    async def metadata(self) -> pq.FileMetaData:
        """
        Return the footer metadata, fetching it the first time.

        Returns
        -------
        pq.FileMetaData
            Row groups, columns and statistics.
        """
        if self._metadata is None:
            tail, self._size = await self._get(f"bytes=-{TAIL_BYTES}")
            length = footer_length(tail)
            if length > len(tail):
                start = self._size - length
                tail, _ = await self._get(f"bytes={start}-{self._size - 1}")
            # The thrift metadata holds absolute offsets but parses on its own; parsing it
            # alone avoids pyarrow's speculative read of the last 64 KiB of the file.
            self._metadata = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-length:]))
        return self._metadata

    async def read_series(self, series_id: str) -> pd.DataFrame:
        """
        Read the samples of one series.

        Parameters
        ----------
        series_id : str
            Value of ``series_id``.

        Returns
        -------
        pd.DataFrame
            ``series_id``, ``epoch`` and ``rtt_ms`` of the series, in file order; empty if
            no row group holds it.
        """
        metadata = await self.metadata()
        names = [metadata.schema.column(i).name for i in range(metadata.num_columns)]
        indices = [names.index(name) for name in SAMPLE_COLUMNS]
        groups = [
            group
            for group in range(metadata.num_row_groups)
            if _may_hold(metadata.row_group(group).column(names.index(SERIES_COLUMN)), series_id)
        ]
        for group in groups:
            for index in indices:
                start, length = _column_range(metadata.row_group(group).column(index))
                if not self._has(start, length):
                    content, _ = await self._get(f"bytes={start}-{start + length - 1}")
                    self._chunks[start] = content
        if not groups:
            return pd.DataFrame(columns=list(SAMPLE_COLUMNS))
        reader = pq.ParquetFile(self._file(), metadata=metadata, pre_buffer=False)
        table = reader.read_row_groups(groups, columns=list(SAMPLE_COLUMNS))
        frame = table.to_pandas()
        frame[SERIES_COLUMN] = frame[SERIES_COLUMN].astype(str)
        return frame[frame[SERIES_COLUMN] == series_id].reset_index(drop=True)

    def _has(self, start: int, length: int) -> bool:
        """Tell whether a fetched range already holds these bytes."""
        return any(
            begin <= start and start + length <= begin + len(chunk)
            for begin, chunk in self._chunks.items()
        )

    def _file(self) -> SparseFile:
        return SparseFile(self._size, self._chunks)


def _may_hold(column: pq.ColumnChunkMetaData, value: str) -> bool:
    """Tell from the statistics whether a column chunk can contain ``value``."""
    statistics = column.statistics
    if statistics is None or not statistics.has_min_max:
        return True
    return bool(statistics.min <= value <= statistics.max)


def _column_range(column: pq.ColumnChunkMetaData) -> tuple[int, int]:
    """Return the first byte and the length of a column chunk, dictionary page included."""
    start = column.data_page_offset
    if column.has_dictionary_page and column.dictionary_page_offset is not None:
        start = min(start, column.dictionary_page_offset)
    return start, column.total_compressed_size


@dataclass(frozen=True)
class Catalog:
    """
    The series table and the daily labels.

    Attributes
    ----------
    series : pd.DataFrame
        One row per series, indexed by ``series_id``.
    all_labels : pd.DataFrame
        Every daily label.
    """

    series: pd.DataFrame
    all_labels: pd.DataFrame

    @classmethod
    def from_bytes(cls, series: bytes, labels: bytes) -> "Catalog":
        """
        Read the two small files.

        Parameters
        ----------
        series, labels : bytes
            Contents of ``series.parquet`` and ``labels.parquet``.

        Returns
        -------
        Catalog
            Both tables.
        """
        frame = pd.read_parquet(io.BytesIO(series))
        frame[SERIES_COLUMN] = frame[SERIES_COLUMN].astype(str)
        all_labels = pd.read_parquet(io.BytesIO(labels))
        all_labels[SERIES_COLUMN] = all_labels[SERIES_COLUMN].astype(str)
        return cls(frame.set_index(SERIES_COLUMN).sort_index(), all_labels)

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
        rows = self.all_labels[self.all_labels[SERIES_COLUMN] == series_id]
        return rows.sort_values("day_utc")[list(LABEL_COLUMNS)].reset_index(drop=True)

    def choices(self) -> list[dict[str, str]]:
        """
        Return the entries of the series menu.

        Returns
        -------
        list[dict[str, str]]
            ``value`` (series id) and ``label`` (id, days and samples) of each series.
        """
        return [
            {
                "value": series_id,
                "label": f"{series_id}: {row.days} days, {row.n_samples:,} samples",
            }
            for series_id, row in self.series.iterrows()
        ]
