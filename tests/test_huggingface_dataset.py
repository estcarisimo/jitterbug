"""Tests of ``huggingface/dataset/`` on small synthetic tables; nothing touches the network."""

import hashlib
import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

SCRIPTS = Path(__file__).resolve().parents[1] / "huggingface" / "dataset"
Tables = dict[str, pd.DataFrame]

READY_CARD = "---\nlicense: mit\n---\n\n# Data\n"


@pytest.fixture(scope="module")
def scripts() -> Any:
    """Import the scripts the way ``python huggingface/dataset/x.py`` resolves them."""
    sys.path.insert(0, str(SCRIPTS))
    names = ("validate", "publish", "download")
    try:
        yield SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    finally:
        sys.path.remove(str(SCRIPTS))
        for name in names:
            sys.modules.pop(name, None)


@pytest.fixture
def tables() -> Tables:
    """Two series with consistent keys and summaries."""
    day = 1_600_000_000 // 86400 * 86400
    rtt = pd.DataFrame(
        {
            "series_id": ["s001", "s001", "s001", "s002", "s002"],
            "epoch": [day, day, day + 60, day + 10, day + 20],
            "rtt_ms": [10.0, 12.0, 11.0, 30.5, 20.5],
            "near_id": ["r001", "r002", "r001", "r003", "r003"],
            "destination_id": ["d0001", "d0002", "d0001", "d0003", "d0004"],
        }
    )
    series = pd.DataFrame(
        {
            "series_id": ["s001", "s002"],
            "monitor_id": ["m01", "m02"],
            "neighbor_id": ["n01", "n01"],
            "far_id": ["f001", "f002"],
            "start_epoch": [day, day],
            "end_epoch": [day + 86399, day + 86399],
            "start_utc": ["2020-09-13T00:00:00Z"] * 2,
            "days": [1, 1],
            "n_samples": [3, 2],
            "first_epoch": [day, day + 10],
            "last_epoch": [day + 60, day + 20],
            "n_near": [2, 1],
            "n_destinations": [2, 2],
            "rtt_min_ms": [10.0, 20.5],
            "rtt_median_ms": [11.0, 25.5],
        }
    )
    labels = pd.DataFrame(
        {
            "series_id": ["s001", "s001", "s002"],
            "day_utc": ["2020-09-13", "2020-09-14", "2020-09-13"],
            "congested_intervals": [0, 96, 5],
            "assertion": ["no_congestion", "congestion", "near_side_congestion"],
        }
    )
    return {"rtt.parquet": rtt, "series.parquet": series, "labels.parquet": labels}


def write(scripts: Any, folder: Path, tables: Tables) -> Any:
    """Write ``tables`` with the expected types and return a manifest that matches them."""
    for name, frame in tables.items():
        schema = scripts.validate.SCHEMAS[name]
        pq.write_table(pa.Table.from_pandas(frame, schema=schema), folder / name)
    return manifest_of(scripts, folder)


def manifest_of(scripts: Any, folder: Path) -> Any:
    """Build the manifest of the files that are in ``folder``."""
    entries = {
        name: scripts.validate.FileEntry(
            rows=pq.read_metadata(folder / name).num_rows,
            sha256=hashlib.sha256((folder / name).read_bytes()).hexdigest(),
        )
        for name in scripts.validate.SCHEMAS
    }
    return scripts.validate.Manifest("owner/name", "v1.2.3", entries)


def test_valid_folder_has_no_problems(scripts: Any, tmp_path: Path, tables: Tables) -> None:
    manifest = write(scripts, tmp_path, tables)
    assert scripts.validate.validate_folder(tmp_path, manifest) == []


@pytest.mark.parametrize(
    ("name", "row", "column", "value", "message"),
    [
        ("series.parquet", 0, "monitor_id", "host1", "monitor_id has 1 value(s) not of the"),
        ("series.parquet", 0, "neighbor_id", "n1", "neighbor_id has 1 value(s) not of the"),
        ("series.parquet", 0, "far_id", "f0001", "far_id has 1 value(s) not of the"),
        ("series.parquet", 0, "start_utc", "2020-09-13", "start_utc has 1 value(s) not of the"),
        ("rtt.parquet", 0, "near_id", "x001", "near_id has 1 value(s) not of the"),
        ("rtt.parquet", 0, "destination_id", "d001", "destination_id has 1 value(s) not of the"),
        ("rtt.parquet", 0, "series_id", "S001", "series_id has 1 value(s) not of the"),
        ("rtt.parquet", 0, "near_id", "192.0.2.1", "near_id has 1 IP-address-like"),
        ("rtt.parquet", 4, "series_id", "s003", "1 series_id value(s) are not in series"),
        ("labels.parquet", 2, "series_id", "s003", "1 series_id value(s) are not in series"),
        ("labels.parquet", 2, "series_id", "s003", "1 series of series.parquet have no rows"),
        ("labels.parquet", 0, "assertion", "maybe", "assertion has 1 value(s) not of the"),
        ("labels.parquet", 0, "congested_intervals", 97, "outside 0-96"),
        ("labels.parquet", 0, "congested_intervals", -1, "outside 0-96"),
        ("labels.parquet", 1, "day_utc", "2020-09-31", "day_utc has values that are not dates"),
        ("labels.parquet", 1, "day_utc", "2020-09-13", "more than one label for a day"),
        ("labels.parquet", 0, "day_utc", "2020-09-15", "not sorted by series_id, day_utc"),
        ("rtt.parquet", 0, "epoch", 1_700_000_000, "not sorted by series_id, epoch"),
        ("rtt.parquet", 0, "rtt_ms", 0.0, "not positive"),
        ("rtt.parquet", 0, "rtt_ms", float("inf"), "rtt_ms has 1 null or non-finite"),
        ("rtt.parquet", 0, "near_id", None, "near_id has 1 null or non-finite"),
        ("series.parquet", 1, "series_id", "s001", "series_id is not unique"),
        ("series.parquet", 0, "n_samples", 4, "n_samples does not match"),
        ("series.parquet", 0, "rtt_median_ms", 12.0, "rtt_median_ms does not match"),
        ("series.parquet", 1, "n_near", 3, "n_near does not match"),
    ],
)
def test_bad_value_is_reported(
    scripts: Any,
    tmp_path: Path,
    tables: Tables,
    name: str,
    row: int,
    column: str,
    value: Any,
    message: str,
) -> None:
    tables[name].loc[row, column] = value
    manifest = write(scripts, tmp_path, tables)
    problems = scripts.validate.validate_folder(tmp_path, manifest)
    assert any(message in problem and name in problem for problem in problems), problems


def test_unsorted_series_are_reported(scripts: Any, tmp_path: Path, tables: Tables) -> None:
    tables["series.parquet"] = tables["series.parquet"][::-1].reset_index(drop=True)
    problems = scripts.validate.validate_folder(tmp_path, write(scripts, tmp_path, tables))
    assert problems == ["series.parquet: the rows are not sorted by series_id"]


def test_bad_values_are_not_echoed(scripts: Any, tmp_path: Path, tables: Tables) -> None:
    tables["series.parquet"].loc[0, "monitor_id"] = "secret-host"
    tables["rtt.parquet"].loc[0, "near_id"] = "192.0.2.1"
    problems = scripts.validate.validate_folder(tmp_path, write(scripts, tmp_path, tables))
    assert len(problems) >= 2
    assert not any("secret-host" in text or "192.0.2.1" in text for text in problems)


def test_unused_dictionary_entries_are_checked(
    scripts: Any, tmp_path: Path, tables: Tables
) -> None:
    write(scripts, tmp_path, tables)
    path = tmp_path / "rtt.parquet"
    table = pq.read_table(path)
    codes = pa.array([0, 1, 0, 2, 2], pa.int8())
    values = pa.array(["r001", "r002", "r003", "192.0.2.1"])
    column = pa.DictionaryArray.from_arrays(codes, values)
    index = table.column_names.index("near_id")
    pq.write_table(table.set_column(index, "near_id", column), path)
    problems = scripts.validate.validate_folder(tmp_path, manifest_of(scripts, tmp_path))
    assert "rtt.parquet: near_id has 1 IP-address-like value(s)" in problems


def test_wrong_type_and_extra_column_are_reported(
    scripts: Any, tmp_path: Path, tables: Tables
) -> None:
    write(scripts, tmp_path, tables)
    path = tmp_path / "labels.parquet"
    table = pq.read_table(path)
    pq.write_table(table.append_column("note", pa.array(["a", "b", "2001:db8::1"])), path)
    problems = scripts.validate.validate_folder(tmp_path, manifest_of(scripts, tmp_path))
    assert "labels.parquet: note has 1 IP-address-like value(s)" in problems
    assert any("unexpected [('note', 'string')]" in problem for problem in problems)

    wide = table.set_column(2, "congested_intervals", table.column(2).cast(pa.int64()))
    pq.write_table(wide, path)
    problems = scripts.validate.validate_folder(tmp_path, manifest_of(scripts, tmp_path))
    assert any("('congested_intervals', 'int64')" in problem for problem in problems)

    pq.write_table(table.select(table.column_names[::-1]), path)
    problems = scripts.validate.validate_folder(tmp_path, manifest_of(scripts, tmp_path))
    assert problems == ["labels.parquet: the columns differ from the expected ones: order"]


@pytest.mark.parametrize("place", ["schema", "field", "file"])
def test_address_in_metadata_is_reported(
    scripts: Any, tmp_path: Path, tables: Tables, place: str
) -> None:
    write(scripts, tmp_path, tables)
    path = tmp_path / "series.parquet"
    table = pq.read_table(path)
    note = {"note": "from 192.0.2.1"}
    if place == "schema":
        table = table.replace_schema_metadata(note)
    elif place == "field":
        table = table.cast(table.schema.set(0, table.schema.field(0).with_metadata(note)))
    with pq.ParquetWriter(path, table.schema) as writer:
        writer.write_table(table)
        if place == "file":
            writer.add_key_value_metadata(note)
    problems = scripts.validate.validate_folder(tmp_path, manifest_of(scripts, tmp_path))
    assert problems == ["series.parquet: the Parquet metadata contains an IP-address-like string"]


def test_digest_row_count_missing_and_corrupt_files(
    scripts: Any, tmp_path: Path, tables: Tables
) -> None:
    manifest = write(scripts, tmp_path, tables)
    entry = scripts.validate.FileEntry(rows=99, sha256="0" * 64)
    wrong = replace(manifest, files={**manifest.files, "rtt.parquet": entry})
    problems = scripts.validate.validate_folder(tmp_path, wrong)
    assert len(problems) == 2
    assert "SHA-256" in problems[0]
    assert "5 rows, the manifest has 99" in problems[1]

    (tmp_path / "rtt.parquet").write_bytes(b"not parquet")
    (tmp_path / "labels.parquet").unlink()
    problems = scripts.validate.validate_folder(tmp_path, manifest)
    assert any("rtt.parquet: not a readable Parquet file" in problem for problem in problems)
    assert any("labels.parquet: not found" in problem for problem in problems)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("192.0.2.1", True),
        ("to 192.0.2.1.", True),
        ("host-192-0-2-1.example", True),
        ("2001:db8::1", True),
        ("[fe80::1]:80", True),
        ("2001:db8:0:0:0:0:0:1", True),
        ("2021-04-24T00:00:00Z", False),
        ("version 26.0.1", False),
        ("s001", False),
        ("10.1007/978-3-030-98785-5_7", False),
    ],
)
def test_contains_ip_address(scripts: Any, text: str, expected: bool) -> None:
    assert scripts.validate.contains_ip_address(text) is expected


def test_committed_manifest(scripts: Any, tmp_path: Path) -> None:
    manifest = scripts.validate.load_manifest()
    assert manifest.repo_id == "estcarisimo/jitterbug-tslp-rtt"
    rows = {name: entry.rows for name, entry in manifest.files.items()}
    assert rows == {"rtt.parquet": 2_277_227, "series.parquet": 115, "labels.parquet": 2_362}

    raw = json.loads(scripts.validate.MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["files"]["extra.csv"] = {"rows": 1, "sha256": "0" * 64}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly"):
        scripts.validate.load_manifest(path)


@pytest.mark.parametrize(
    ("card", "message"),
    [
        (READY_CARD + "\nTODO: decide\n", "README.md:7: unfinished"),
        (READY_CARD.replace("license: mit", "# license: todo"), "README.md:2: unfinished"),
        (READY_CARD.replace("license: mit", "language: en"), "no license in the front matter"),
        (READY_CARD.replace("license: mit", "license:"), "no license in the front matter"),
        (READY_CARD.replace("license: mit", "a: [") + "license: mit", "not valid YAML"),
        ("# Data\n\nlicense: mit\n", "no YAML front matter"),
        (READY_CARD + "\nfrom 192.0.2.1\n", "IP-address-like"),
    ],
)
def test_unfinished_card_is_rejected(scripts: Any, card: str, message: str) -> None:
    assert any(message in problem for problem in scripts.publish.check_card(card))


def test_ready_card_is_accepted(scripts: Any) -> None:
    assert scripts.publish.check_card(READY_CARD) == []


def test_committed_card_is_ready(scripts: Any) -> None:
    card = (SCRIPTS / "README.md").read_text(encoding="utf-8")
    assert scripts.publish.check_card(card) == []
    assert "\nlicense: cc-by-4.0\n" in card
    unlicensed = card.replace("\nlicense: cc-by-4.0\n", "\n")
    assert scripts.publish.check_card(unlicensed) == ["README.md: no license in the front matter"]


class FakeApi:
    """The part of ``huggingface_hub.HfApi`` that ``publish.py`` uses, recording calls."""

    def __init__(self, exists: bool = True, tags: tuple[str, ...] = ()) -> None:
        self.exists = exists
        self.tags = tags
        self.writes: list[tuple[str, dict[str, Any]]] = []

    def repo_exists(self, repo_id: str, *, repo_type: str) -> bool:
        return self.exists

    def list_repo_refs(self, repo_id: str, *, repo_type: str) -> SimpleNamespace:
        return SimpleNamespace(tags=[SimpleNamespace(name=tag) for tag in self.tags])

    def create_commit(self, **kwargs: Any) -> SimpleNamespace:
        self.writes.append(("commit", kwargs))
        return SimpleNamespace(oid="abc123")

    def create_tag(self, **kwargs: Any) -> None:
        self.writes.append(("tag", kwargs))


@pytest.fixture
def run_publish(
    scripts: Any, tmp_path: Path, tables: Tables, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Return a function that runs ``publish.py`` on a valid folder with a fake hub."""
    data, home = tmp_path / "data", tmp_path / "home"
    data.mkdir()
    home.mkdir()
    manifest = write(scripts, data, tables)
    (data / "private.csv").write_text("not for upload", encoding="utf-8")
    monkeypatch.setattr(scripts.publish, "HERE", home)
    monkeypatch.setattr(scripts.publish, "load_manifest", lambda: manifest)

    def run(*options: str, card: str = READY_CARD, api: FakeApi | None = None) -> Any:
        (home / "README.md").write_text(card, encoding="utf-8")
        hub = ModuleType("huggingface_hub")
        if api is not None:
            hub.HfApi = lambda: api  # type: ignore[attr-defined]
            hub.CommitOperationAdd = SimpleNamespace  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        return CliRunner().invoke(scripts.publish.app, [str(data), *options])

    return run


def test_publish_is_a_dry_run_by_default(run_publish: Any) -> None:
    result = run_publish()  # the hub module is empty: any use of it would fail
    assert result.exit_code == 0, result.output
    assert "Dry run, nothing uploaded" in result.output


def test_publish_refuses_an_unfinished_card(run_publish: Any) -> None:
    api = FakeApi()
    result = run_publish("--upload", card=READY_CARD + "TODO\n", api=api)
    assert result.exit_code == 1
    assert "unfinished" in result.output
    assert api.writes == []


def test_publish_refuses_invalid_data(run_publish: Any, tmp_path: Path) -> None:
    (tmp_path / "data" / "labels.parquet").unlink()
    api = FakeApi()
    result = run_publish("--upload", api=api)
    assert result.exit_code == 1
    assert "labels.parquet: not found" in result.output
    assert api.writes == []


def test_publish_uploads_only_the_allow_list_and_tags_it(run_publish: Any) -> None:
    api = FakeApi(tags=("v1.0.0",))
    result = run_publish("--upload", api=api)
    assert result.exit_code == 0, result.output
    (_, commit), (_, tag) = api.writes
    assert [operation.path_in_repo for operation in commit["operations"]] == [
        "README.md",
        "rtt.parquet",
        "series.parquet",
        "labels.parquet",
    ]
    assert commit["operations"][0].path_or_fileobj == READY_CARD.encode()
    assert (commit["repo_id"], commit["repo_type"]) == ("owner/name", "dataset")
    assert tag == {
        "repo_id": "owner/name",
        "repo_type": "dataset",
        "tag": "v1.2.3",
        "revision": "abc123",
    }


@pytest.mark.parametrize(
    ("api", "message"),
    [
        (FakeApi(exists=False), "does not exist"),
        (FakeApi(tags=("v1.2.3",)), "already has the tag v1.2.3"),
    ],
)
def test_publish_refuses_missing_repository_or_existing_tag(
    run_publish: Any, api: FakeApi, message: str
) -> None:
    result = run_publish("--upload", api=api)
    assert result.exit_code == 1
    assert message in result.output
    assert api.writes == []


def test_download_fetches_the_pinned_version_and_validates(
    scripts: Any, tmp_path: Path, tables: Tables, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    manifest = write(scripts, source, tables)
    calls: list[dict[str, Any]] = []

    def snapshot_download(**kwargs: Any) -> None:
        calls.append(kwargs)
        kwargs["local_dir"].mkdir(exist_ok=True)
        for name in manifest.files:
            (kwargs["local_dir"] / name).write_bytes((source / name).read_bytes())

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(scripts.download, "load_manifest", lambda: manifest)

    result = CliRunner().invoke(scripts.download.app, [str(target)])
    assert result.exit_code == 0, result.output
    assert calls == [
        {
            "repo_id": "owner/name",
            "repo_type": "dataset",
            "revision": "v1.2.3",
            "local_dir": target,
            "allow_patterns": ["README.md", *manifest.files],
        }
    ]

    tables["rtt.parquet"].loc[0, "rtt_ms"] = 10.5
    write(scripts, source, tables)
    result = CliRunner().invoke(scripts.download.app, [str(target)])
    assert result.exit_code == 1
    assert "SHA-256" in result.output
