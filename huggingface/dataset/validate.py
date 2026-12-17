# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.0", "pyarrow>=14.0.1", "typer>=0.12"]
# ///
"""
Check a local copy of the Jitterbug TSLP RTT dataset before it is published or used.

Compares the three Parquet files of a folder with ``manifest.json`` (SHA-256, row counts)
and checks their columns, ids, keys, order and the per-series summaries, and that no
string looks like an IP address. Values that fail an id or address check are counted, never
printed, because they could identify a network.

    uv run huggingface/dataset/validate.py FOLDER
"""

import base64
import hashlib
import ipaddress
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"

SCHEMAS: dict[str, pa.Schema] = {
    "rtt.parquet": pa.schema(
        [
            ("series_id", pa.dictionary(pa.int8(), pa.string())),
            ("epoch", pa.int64()),
            ("rtt_ms", pa.float64()),
            ("near_id", pa.dictionary(pa.int8(), pa.string())),
            ("destination_id", pa.dictionary(pa.int16(), pa.string())),
        ]
    ),
    "series.parquet": pa.schema(
        [
            ("series_id", pa.large_string()),
            ("monitor_id", pa.large_string()),
            ("neighbor_id", pa.large_string()),
            ("far_id", pa.large_string()),
            ("start_epoch", pa.int64()),
            ("end_epoch", pa.int64()),
            ("start_utc", pa.large_string()),
            ("days", pa.int64()),
            ("n_samples", pa.int64()),
            ("first_epoch", pa.int64()),
            ("last_epoch", pa.int64()),
            ("n_near", pa.int64()),
            ("n_destinations", pa.int64()),
            ("rtt_min_ms", pa.float64()),
            ("rtt_median_ms", pa.float64()),
        ]
    ),
    "labels.parquet": pa.schema(
        [
            ("series_id", pa.large_string()),
            ("day_utc", pa.large_string()),
            ("congested_intervals", pa.int16()),
            ("assertion", pa.large_string()),
        ]
    ),
}
"""Columns of each file, in order, with their exact Arrow types."""

STRING_PATTERNS: dict[str, re.Pattern[str]] = {
    "series_id": re.compile(r"s[0-9]{3}"),
    "monitor_id": re.compile(r"m[0-9]{2}"),
    "neighbor_id": re.compile(r"n[0-9]{2}"),
    "far_id": re.compile(r"f[0-9]{3}"),
    "near_id": re.compile(r"r[0-9]{3}"),
    "destination_id": re.compile(r"d[0-9]{4}"),
    "day_utc": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    "start_utc": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"),
    "assertion": re.compile(
        "congestion|uncorrelated|no_congestion|error|insufficient_samples|near_side_congestion"
    ),
}
"""The form every value of a string column must have; every string column is listed."""

INTERVALS_PER_DAY = 96
"""15-minute intervals in a day, the upper limit of ``congested_intervals``."""

_IPV4 = re.compile(r"(?<![0-9])[0-9]{1,3}(?:[.\-_][0-9]{1,3}){3}(?![0-9])")
_IPV6_CANDIDATE = re.compile(r"[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:]*")


@dataclass(frozen=True)
class FileEntry:
    """Expected row count and SHA-256 digest of one data file."""

    rows: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    """The Hugging Face repository, the version tag, and the data files of that version."""

    repo_id: str
    revision: str
    files: dict[str, FileEntry]


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    """
    Read the manifest that is kept in Git.

    Parameters
    ----------
    path : Path
        JSON file with ``repo_id``, ``revision`` and ``files``.

    Returns
    -------
    Manifest
        The parsed manifest.

    Raises
    ------
    ValueError
        If the files listed are not exactly the three of the dataset.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = {name: FileEntry(**entry) for name, entry in raw["files"].items()}
    if files.keys() != SCHEMAS.keys():
        raise ValueError(f"{path} must list exactly {sorted(SCHEMAS)}, not {sorted(files)}")
    return Manifest(repo_id=raw["repo_id"], revision=raw["revision"], files=files)


def contains_ip_address(text: str) -> bool:
    """
    Tell whether ``text`` contains something that looks like an IP address.

    IPv4 addresses are also recognized with ``-`` or ``_`` between the octets, as in host
    names. The check prefers false alarms to misses: octets above 255 count too.

    Parameters
    ----------
    text : str
        Any string.

    Returns
    -------
    bool
        True if an IPv4-like or a valid IPv6 address is found.
    """
    if _IPV4.search(text):
        return True
    for candidate in _IPV6_CANDIDATE.findall(text):
        try:
            ipaddress.IPv6Address(candidate)
        except ValueError:
            continue
        return True
    return False


def _distinct_strings(column: pa.ChunkedArray) -> set[str]:
    """Return the distinct strings of a column, unused dictionary entries included."""
    if pa.types.is_dictionary(column.type):
        values = {value for chunk in column.chunks for value in chunk.dictionary.to_pylist()}
    else:
        values = set(column.unique().to_pylist())
    return {value for value in values if isinstance(value, str)}


def _metadata_strings(file: pq.ParquetFile) -> Iterable[str]:
    """Yield every free-form string of the Parquet footer."""
    yield file.metadata.created_by or ""
    schemas = [file.schema_arrow]
    for key, value in (file.metadata.metadata or {}).items():
        yield key.decode("utf-8", "replace")
        if key == b"ARROW:schema":  # base64, so an address inside it would not be seen
            schemas.append(pa.ipc.read_schema(pa.BufferReader(base64.b64decode(value))))
        else:
            yield value.decode("utf-8", "replace")
    for schema in schemas:
        containers = [schema.metadata, *(field.metadata for field in schema)]
        yield from schema.names
        for metadata in containers:
            for item in (metadata or {}).items():
                yield from (part.decode("utf-8", "replace") for part in item)


def _check_strings(name: str, file: pq.ParquetFile, table: pa.Table) -> list[str]:
    """Check the form of the string columns and look for IP addresses everywhere."""
    problems = []
    if any(contains_ip_address(text) for text in _metadata_strings(file)):
        problems.append(f"{name}: the Parquet metadata contains an IP-address-like string")
    for column_name, column in zip(table.column_names, table.columns, strict=True):
        values = _distinct_strings(column)
        addresses = sum(contains_ip_address(value) for value in values)
        if addresses:
            problems.append(f"{name}: {column_name} has {addresses} IP-address-like value(s)")
        pattern = STRING_PATTERNS.get(column_name)
        bad = sum(not pattern.fullmatch(value) for value in values) if pattern else 0
        if bad:
            problems.append(f"{name}: {column_name} has {bad} value(s) not of the expected form")
    return problems


def _check_schema(name: str, table: pa.Table) -> list[str]:
    """Check column names, order and types, and that there are no nulls or NaN."""
    expected = [(field.name, str(field.type)) for field in SCHEMAS[name]]
    actual = [(field.name, str(field.type)) for field in table.schema]
    if actual != expected:
        missing = [column for column in expected if column not in actual]
        unexpected = [column for column in actual if column not in expected]
        detail = f"missing {missing}, unexpected {unexpected}" if missing or unexpected else "order"
        return [f"{name}: the columns differ from the expected ones: {detail}"]
    problems = []
    for column_name, column in zip(table.column_names, table.columns, strict=True):
        nulls = column.null_count
        if pa.types.is_floating(column.type):
            nulls += int((~np.isfinite(column.drop_null().to_numpy())).sum())
        if nulls:
            problems.append(f"{name}: {column_name} has {nulls} null or non-finite value(s)")
    return problems


def _is_sorted(frame: pd.DataFrame, first: str, second: str) -> bool:
    """Tell whether the rows are ordered by ``first``, then ``second``."""
    a, b = frame[first].to_numpy(), frame[second].to_numpy()
    ordered = (a[1:] > a[:-1]) | ((a[1:] == a[:-1]) & (b[1:] >= b[:-1]))
    return bool(ordered.all())


def _check_summaries(rtt: pd.DataFrame, series: pd.DataFrame) -> list[str]:
    """Compare the per-series summary columns of ``series`` with the RTT rows."""
    actual = (
        rtt.groupby("series_id")
        .agg(
            n_samples=("epoch", "size"),
            first_epoch=("epoch", "min"),
            last_epoch=("epoch", "max"),
            n_near=("near_id", "nunique"),
            n_destinations=("destination_id", "nunique"),
            rtt_min_ms=("rtt_ms", "min"),
            rtt_median_ms=("rtt_ms", "median"),
        )
        .reindex(series["series_id"])
    )
    problems = []
    for column in actual.columns:
        wrong = ~np.isclose(
            series[column].to_numpy(dtype=float),
            actual[column].to_numpy(dtype=float),
            rtol=0,
            atol=1e-9,
        )
        if wrong.any():
            ids = ", ".join(series["series_id"][wrong].head(5))
            problems.append(
                f"series.parquet: {column} does not match the rows of rtt.parquet "
                f"for {wrong.sum()} series ({ids})"
            )
    return problems


def _check_contents(tables: dict[str, pa.Table]) -> list[str]:
    """Check values, order and keys across tables whose columns are known to be right."""
    rtt, series, labels = (tables[name].to_pandas() for name in SCHEMAS)
    for frame in (rtt, series, labels):
        frame["series_id"] = frame["series_id"].astype(str)
    problems = []

    if (rtt["rtt_ms"] <= 0).any():
        problems.append("rtt.parquet: rtt_ms has values that are not positive")
    if not labels["congested_intervals"].between(0, INTERVALS_PER_DAY).all():
        problems.append(
            f"labels.parquet: congested_intervals has values outside 0-{INTERVALS_PER_DAY}"
        )
    if pd.to_datetime(labels["day_utc"], format="%Y-%m-%d", errors="coerce").isna().any():
        problems.append("labels.parquet: day_utc has values that are not dates")

    if not _is_sorted(rtt, "series_id", "epoch"):
        problems.append("rtt.parquet: the rows are not sorted by series_id, epoch")
    if not series["series_id"].is_monotonic_increasing:
        problems.append("series.parquet: the rows are not sorted by series_id")
    if not _is_sorted(labels, "series_id", "day_utc"):
        problems.append("labels.parquet: the rows are not sorted by series_id, day_utc")

    if labels.duplicated(["series_id", "day_utc"]).any():
        problems.append("labels.parquet: a series has more than one label for a day")
    known = set(series["series_id"])
    for name, frame in (("rtt.parquet", rtt), ("labels.parquet", labels)):
        used = set(frame["series_id"].unique())
        if used - known:
            problems.append(
                f"{name}: {len(used - known)} series_id value(s) are not in series.parquet"
            )
        if known - used:
            problems.append(f"{name}: {len(known - used)} series of series.parquet have no rows")

    if series["series_id"].is_unique:
        problems += _check_summaries(rtt, series)
    else:
        problems.append("series.parquet: series_id is not unique")
    return problems


def validate_folder(folder: Path, manifest: Manifest) -> list[str]:
    """
    Run every check on the data files of ``folder``.

    Parameters
    ----------
    folder : Path
        Folder with ``rtt.parquet``, ``series.parquet`` and ``labels.parquet``. Other files
        are ignored.
    manifest : Manifest
        Expected row counts and digests.

    Returns
    -------
    list[str]
        One message per problem; empty if the folder is valid. The checks across tables
        run only once every table is readable and has the right columns and no nulls.
    """
    problems: list[str] = []
    tables: dict[str, pa.Table] = {}
    for name, entry in manifest.files.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name}: not found in {folder}")
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry.sha256:
            problems.append(f"{name}: SHA-256 is {digest}, the manifest has {entry.sha256}")
        try:
            with pq.ParquetFile(path) as file:
                table = file.read()
                problems += _check_strings(name, file, table)
        except (pa.ArrowException, OSError) as error:
            problems.append(f"{name}: not a readable Parquet file ({type(error).__name__})")
            continue
        if table.num_rows != entry.rows:
            problems.append(f"{name}: {table.num_rows} rows, the manifest has {entry.rows}")
        schema_problems = _check_schema(name, table)
        problems += schema_problems
        if not schema_problems:
            tables[name] = table
    if tables.keys() == SCHEMAS.keys():
        problems += _check_contents(tables)
    return problems


def report(problems: list[str], subject: Any) -> None:
    """
    Print the outcome of a validation, and stop the command if it failed.

    Parameters
    ----------
    problems : list[str]
        Messages to print, one per line, on standard error.
    subject : Any
        What was checked, for the message.

    Raises
    ------
    typer.Exit
        With code 1 if there are problems.
    """
    if problems:
        typer.echo(f"INVALID: {subject}", err=True)
        for problem in problems:
            typer.echo(f"  - {problem}", err=True)
        raise typer.Exit(1)
    typer.echo(f"OK: {subject}")


def main(
    folder: Annotated[Path, typer.Argument(help="Folder with the three Parquet files.")],
) -> None:
    """Check a local copy of the dataset; exit with code 1 if anything is wrong."""
    report(validate_folder(folder, load_manifest()), folder)


if __name__ == "__main__":
    typer.run(main)
