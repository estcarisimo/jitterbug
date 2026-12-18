"""The static Hugging Face Space (`huggingface/space-static/`): its Python side and its files.

The Python side runs in Pyodide in the browser; here it runs with CPython, which needs pyarrow
and matplotlib, so the tests are skipped without them. Without the real
``bayesian-changepoint`` (and PyTorch), the ``bcp`` detector runs on the Space's NumPy port, as
in the browser; with it (the `test-bcp` and `space-static` CI jobs), the port is also compared
with the real package. With ``PYODIDE_CHECK`` set (`space-static`), one more test runs the page's
Python side in Pyodide under Node and compares the results with the native CLI.
"""

import asyncio
import base64
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("matplotlib")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).parents[1]
SPACE = ROOT / "huggingface" / "space-static"
sys.path.insert(0, str(SPACE))

from jitterbug_web import dataset, runner, worker_api  # noqa: E402
from jitterbug_web.dataset import RemoteParquet, SparseFile, footer_length  # noqa: E402
from jitterbug_web.runner import AnalysisError, Limits  # noqa: E402
from jitterbug_web.settings import (  # noqa: E402
    BROWSER_DETECTORS,
    DEFAULT_DETECTOR,
    DETECTORS,
    Settings,
)

from jitterbug import JitterbugAnalyzer, JitterbugConfig  # noqa: E402
from jitterbug.io import ResultExporter  # noqa: E402
from jitterbug.models import CongestionInferenceResult  # noqa: E402

BCP_PACKAGE = "bayesian_changepoint_detection"
BCP_MODULES = ("bayesian_models", "offline_likelihoods", "priors")
HAS_REAL_BCP = importlib.util.find_spec(BCP_PACKAGE) is not None
real_bcp = pytest.mark.skipif(not HAS_REAL_BCP, reason="bayesian-changepoint not installed")
RAW_CSV = ROOT / "examples/network_analysis/data/raw.csv"

DAY = 86_400
START = 1_512_172_800  # 2017-12-02 00:00 UTC
WORKER = (SPACE / "worker.js").read_text()


def make_samples(days: int = 4, seed: int = 0) -> pd.DataFrame:
    """Samples every two minutes, with six hours of higher RTT and jitter every day."""
    rng = np.random.default_rng(seed)
    epoch = START + np.arange(0, days * DAY, 120)
    busy = (epoch % DAY) >= 18 * 3600
    values = 20 + rng.exponential(np.where(busy, 12.0, 0.5)) + np.where(busy, 25.0, 0.0)
    return pd.DataFrame({"epoch": epoch, "values": values})


def js_list(name: str) -> list[str]:
    """Return the strings of a ``const NAME = [...]`` of worker.js."""
    match = re.search(rf"const {name} = \[(.*?)\];", WORKER, re.S)
    assert match, name
    return re.findall(r'"([^"]+)"', match.group(1))


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The three files of the dataset for three synthetic series, in several row groups."""
    folder = tmp_path_factory.mktemp("dataset")
    frames, series, labels = [], [], []
    for seed, series_id in enumerate(("s001", "s050", "s106")):
        samples = make_samples(seed=seed).rename(columns={"values": "rtt_ms"})
        frames.append(samples.assign(series_id=series_id, near_id="n1", destination_id="d1"))
        series.append({"series_id": series_id, "days": 4, "n_samples": len(samples)})
        for day, assertion in enumerate(("congestion", "congestion", "no_congestion", "error")):
            labels.append(
                {
                    "series_id": series_id,
                    "day_utc": f"2017-12-0{day + 2}",
                    "congested_intervals": 24,
                    "assertion": assertion,
                }
            )
    rows = pd.concat(frames)[["series_id", "epoch", "rtt_ms", "near_id", "destination_id"]]
    for column in ("series_id", "near_id", "destination_id"):
        rows[column] = rows[column].astype("category")
    # 2,880 rows per series and 2,000 per group: s050 spans two row groups.
    pq.write_table(
        pa.Table.from_pandas(rows, preserve_index=False),
        folder / "rtt.parquet",
        row_group_size=2_000,
        compression="zstd",
    )
    pd.DataFrame(series).to_parquet(folder / "series.parquet")
    pd.DataFrame(labels).to_parquet(folder / "labels.parquet")
    return folder


class LocalFetch:
    """A `dataset.Fetch` that reads the dataset folder and records the ranges asked for."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.ranges: list[tuple[str, str]] = []

    async def __call__(self, url: str, range_header: str) -> tuple[bytes, int]:
        name = url.rsplit("/", 1)[-1]
        self.ranges.append((name, range_header))
        content = (self.folder / name).read_bytes()
        return worker_api._slice(content, range_header), len(content)


def install_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the NumPy port importable as `bayesian_changepoint_detection`, as the worker does."""
    port = importlib.import_module("bcp_numpy")
    monkeypatch.setitem(sys.modules, BCP_PACKAGE, port)
    for name in BCP_MODULES:
        module = importlib.import_module(f"bcp_numpy.{name}")
        monkeypatch.setitem(sys.modules, f"{BCP_PACKAGE}.{name}", module)


@pytest.fixture(autouse=True)
def bcp_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the real package, the default detector runs on the port, as in the browser."""
    if not HAS_REAL_BCP:
        install_port(monkeypatch)


@pytest.fixture(autouse=True)
def small_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetch less than the synthetic footer first, so the second footer request is tested."""
    monkeypatch.setattr(dataset, "TAIL_BYTES", 1_024)


def run(coroutine):  # noqa: ANN001, ANN201
    return asyncio.run(coroutine)


# --- files of the Space -------------------------------------------------------------------


def test_readme_header_declares_a_static_space() -> None:
    header = (SPACE / "README.md").read_text().split("---")[1]
    assert re.search(r"^sdk: static$", header, re.M)
    assert re.search(r"^app_file: index.html$", header, re.M)
    assert "estcarisimo/jitterbug-tslp-rtt" in header


def test_readme_lists_every_file_of_the_space() -> None:
    readme = (SPACE / "README.md").read_text()
    listed = readme.split("## Files of the Space")[1].split("```")[1].split()
    present = [
        str(p.relative_to(SPACE))
        for p in SPACE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    assert sorted(listed) == sorted(present)


def test_worker_installs_every_module_of_the_port() -> None:
    port = sorted(p.name for p in (SPACE / "bcp_numpy").glob("*.py"))
    assert sorted(js_list("BCP_PORT")) == port
    assert f'const BCP_PACKAGE = "{BCP_PACKAGE}"' in WORKER


def test_worker_lists_every_module_of_the_package() -> None:
    assert sorted(js_list("MODULES")) == sorted(
        p.name for p in (SPACE / "jitterbug_web").glob("*.py")
    )


def test_shipped_wheels_exist_and_match_the_pins() -> None:
    wheels = js_list("WHEELS")
    local = [w for w in wheels if not w.startswith("https://")]
    assert local, "ruptures is shipped with the Space"
    for wheel in local:
        assert (SPACE / wheel).is_file()
    assert sorted(p.name for p in (SPACE / "wheels").iterdir()) == sorted(
        Path(w).name for w in local
    )
    # The versions are those the Gradio Space pins.
    gradio = (ROOT / "huggingface/space/requirements.txt").read_text()
    for wheel in wheels:
        name, version = Path(wheel).name.split("-")[:2]
        if name.startswith("python_dotenv"):
            continue  # not pinned by the Gradio Space
        assert re.search(
            rf"^{name.replace('_', '-')}(\[[^\]]*\])?=={re.escape(version)}", gradio, re.M
        ), wheel


def test_pyodide_version_is_the_same_everywhere() -> None:
    version = re.search(r'const PYODIDE_VERSION = "([^"]+)"', WORKER).group(1)
    script = (ROOT / "tools/build_ruptures_wasm_wheel.sh").read_text()
    assert f'PYODIDE_VERSION="{version}"' in script
    package = json.loads((ROOT / "tests/space_static/package.json").read_text())
    assert package["dependencies"]["pyodide"] == version
    assert f"Pyodide {version}" in (SPACE / "README.md").read_text()


def test_page_links_the_paper_and_the_dataset() -> None:
    page = (SPACE / "index.html").read_text()
    assert "https://estcarisimo.github.io/assets/pdf/papers/2022-pam-jitterbug.pdf" in page
    assert f"https://huggingface.co/datasets/{dataset.DATASET_REPO_ID}" in page
    for asset in re.findall(r'(?:src|href)="([\w./-]+\.(?:js|css))"', page):
        assert (SPACE / asset).is_file(), asset


class _Notice(HTMLParser):
    """The text, links and ancestors of the page's ``#bcp-notice`` element."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, dict[str, str | None]]] = []
        self.ancestors: list[str] | None = None
        self.depth = 0
        self.text: list[str] = []
        self.links: list[str] = []
        self.attributes: dict[str, str | None] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if self.depth:
            self.depth += 1
            if tag == "a":
                self.links.append(attributes.get("href") or "")
        elif attributes.get("id") == "bcp-notice":
            self.ancestors = [t for t, _ in self.stack]
            self.attributes = attributes | {"tag": tag}
            self.depth = 1
        if tag not in {"meta", "link", "input", "br"}:
            self.stack.append((tag, attributes))

    def handle_endtag(self, tag: str) -> None:
        if self.stack:
            self.stack.pop()
        if self.depth:
            self.depth -= 1

    def handle_data(self, data: str) -> None:
        if self.depth:
            self.text.append(data)


def test_page_shows_the_bcp_notice_near_the_top() -> None:
    notice = _Notice()
    notice.feed((SPACE / "index.html").read_text())
    assert notice.ancestors == ["html", "body", "header"]
    assert notice.attributes["role"] == "note"
    assert "hidden" not in notice.attributes and "callout" in notice.attributes["class"]
    text = " ".join(" ".join(notice.text).split())
    for words in (
        "Jitterbug recommends the Bayesian change point detector (bcp)",
        "PyTorch, which is not available in the browser",
        "NumPy port",
        "checked against the reference",
        'pip install "jitterbug-inference[bcp]"',
    ):
        assert words in text
    assert notice.links == ["https://pypi.org/project/bayesian-changepoint/"]
    # Always visible: nothing on the page closes or rewrites it.
    assert "bcp-notice" not in (SPACE / "app.js").read_text()
    assert ".callout" in (SPACE / "style.css").read_text()


def test_page_shows_worker_output_as_text_only() -> None:
    assert "innerHTML" not in (SPACE / "app.js").read_text()


def test_dataset_revision_is_the_manifest_one() -> None:
    manifest = json.loads((ROOT / "huggingface/dataset/manifest.json").read_text())
    assert (
        manifest["repo_id"],
        manifest["revision"],
    ) == (dataset.DATASET_REPO_ID, dataset.DATASET_REVISION)
    assert dataset.file_url("rtt.parquet").endswith(f"/resolve/{manifest['revision']}/rtt.parquet")


# --- settings -----------------------------------------------------------------------------


def test_default_settings_are_the_library_defaults_but_the_detector() -> None:
    expected = JitterbugConfig(change_point_detection={"algorithm": DEFAULT_DETECTOR})
    assert Settings().to_config().model_dump() == expected.model_dump()
    assert DEFAULT_DETECTOR == "bcp"


def test_settings_from_the_page_convert_numbers() -> None:
    chosen = Settings.from_page({"interval_minutes": "30", "latency_threshold": "1.5"})
    assert (chosen.interval_minutes, chosen.latency_threshold) == (30, 1.5)
    assert chosen.method == Settings().method


def test_both_detectors_run_in_the_browser_bcp_first() -> None:
    assert set(DETECTORS) == {"ruptures", "bcp"}
    assert BROWSER_DETECTORS == ("bcp", "ruptures")


# --- range reads --------------------------------------------------------------------------


def test_sparse_file_reads_only_what_was_fetched() -> None:
    file = SparseFile(100, {10: b"abcdef", 90: bytes(10)})
    file.seek(12)
    assert file.read(3) == b"cde"
    file.seek(-10, 2)
    assert file.read() == bytes(10)
    file.seek(0)
    with pytest.raises(OSError, match="bytes 0-"):
        file.read(4)


def test_footer_length() -> None:
    assert footer_length(b"xxxx" + (100).to_bytes(4, "little") + b"PAR1") == 108
    with pytest.raises(ValueError, match="Parquet"):
        footer_length(b"not parquet")


@pytest.mark.parametrize(
    ("header", "expected"),
    [("bytes=-3", b"789"), ("bytes=2-4", b"234"), ("bytes=0-", b"0123456789")],
)
def test_whole_file_answer_is_sliced(header: str, expected: bytes) -> None:
    assert worker_api._slice(b"0123456789", header) == expected


@pytest.mark.parametrize("series_id", ["s001", "s050", "s106"])
def test_series_read_by_range_equals_a_full_read(dataset_dir: Path, series_id: str) -> None:
    fetch = LocalFetch(dataset_dir)
    remote = RemoteParquet("https://example.org/rtt.parquet", fetch)
    frame = run(remote.read_series(series_id))
    full = pd.read_parquet(dataset_dir / "rtt.parquet", columns=list(dataset.SAMPLE_COLUMNS))
    full = full[full["series_id"] == series_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame, full.astype({"series_id": str}))
    assert remote.downloaded < (dataset_dir / "rtt.parquet").stat().st_size


def test_ranges_are_fetched_once(dataset_dir: Path) -> None:
    fetch = LocalFetch(dataset_dir)
    remote = RemoteParquet("https://example.org/rtt.parquet", fetch)
    run(remote.read_series("s050"))
    asked = len(fetch.ranges)
    run(remote.read_series("s050"))
    assert len(fetch.ranges) == asked


def test_unknown_series_reads_nothing_more_than_the_footer(dataset_dir: Path) -> None:
    content = (dataset_dir / "rtt.parquet").read_bytes()
    remote = RemoteParquet("https://example.org/rtt.parquet", LocalFetch(dataset_dir))
    assert run(remote.read_series("s999")).empty
    # The short first request, then the whole footer.
    assert remote.downloaded == dataset.TAIL_BYTES + footer_length(content[-8:])


# --- worker API ---------------------------------------------------------------------------


@pytest.fixture
def session(dataset_dir: Path) -> worker_api.Session:
    return worker_api.Session(LocalFetch(dataset_dir))


def test_options_offer_what_the_page_needs(session: worker_api.Session) -> None:
    offer = json.loads(run(session.options()))
    assert [s["value"] for s in offer["series"]] == ["s001", "s050", "s106"]
    assert offer["examples"][0]["value"] == "s106"
    assert [(d["value"], d["available"]) for d in offer["detectors"]] == [
        ("bcp", True),
        ("ruptures", True),
    ]
    assert offer["defaults"]["detector"] == "bcp"
    assert offer["limits"] == runner.LIMITS.to_dict()
    assert offer["dataset"]["revision"] == dataset.DATASET_REVISION


def test_series_page(session: worker_api.Session) -> None:
    page = json.loads(run(session.analyze_series("s106", "{}", False)))
    assert page["name"] == "s106"
    assert base64.b64decode(page["figure"]).startswith(b"\x89PNG")
    assert len(page["periods"]["rows"]) == len(page["congested"])
    assert page["labels"]["rows"][0][:2] == ["2017-12-02", "Congestion"]
    assert page["command"] == (
        "jitterbug analyze rtt.parquet --config s106-config.yaml --output result.json"
    )
    assert set(page["files"]) == {"s106-result.json", "s106-config.yaml"}


def test_series_pages_are_cached(dataset_dir: Path) -> None:
    fetch = LocalFetch(dataset_dir)
    session = worker_api.Session(fetch)
    first = run(session.analyze_series("s106", '{"method": "ks_test"}', True))
    asked = len(fetch.ranges)
    assert run(session.analyze_series("s106", '{"method": "ks_test"}', True)) == first
    assert len(fetch.ranges) == asked


def test_series_download_reproduces_the_run(
    session: worker_api.Session, dataset_dir: Path, tmp_path: Path
) -> None:
    """The downloaded configuration, on the complete rtt.parquet, gives the same periods."""
    page = json.loads(run(session.analyze_series("s050", '{"method": "ks_test"}', False)))
    config_path = tmp_path / "s050-config.yaml"
    config_path.write_text(page["files"]["s050-config.yaml"])
    config = JitterbugConfig.from_file(config_path)
    native = JitterbugAnalyzer(config).analyze_from_file(dataset_dir / "rtt.parquet")
    exported = json.loads(page["files"]["s050-result.json"])
    assert len(exported["inferences"]) == len(native.inferences)
    assert [i["is_congested"] for i in exported["inferences"]] == [
        i.is_congested for i in native.inferences
    ]


@pytest.mark.parametrize(
    ("series_id", "settings", "message"),
    [
        ("s999", "{}", "Choose a series"),
        ("s106", '{"detector": "rbeast"}', "does not run in the browser"),
        ("s106", '{"change_point_threshold": 5}', "threshold"),
    ],
)
def test_series_errors(
    session: worker_api.Session, series_id: str, settings: str, message: str
) -> None:
    page = json.loads(run(session.analyze_series(series_id, settings, False)))
    assert message in page["error"]


def test_too_many_intervals_names_one_that_fits() -> None:
    epochs = START + np.arange(0, 60 * DAY, 300)
    with pytest.raises(AnalysisError, match="120 minutes or more"):
        runner.check_intervals(epochs, 15, Limits(intervals=1_000))


def test_too_short_series() -> None:
    samples = make_samples().iloc[:3]
    with pytest.raises(AnalysisError, match="too short"):
        runner.analyze(samples, JitterbugConfig())


def test_upload_is_analyzed_and_deleted(tmp_path: Path) -> None:
    path = tmp_path / "my series.csv"
    make_samples().to_csv(path, index=False)
    page = json.loads(worker_api.analyze_upload(str(path), "{}", '{"rtt_column": " "}', False))
    assert page["name"] == "my series.csv"
    assert page["labels"] is None
    assert not path.exists()


def test_upload_options_reach_the_library(tmp_path: Path) -> None:
    path = tmp_path / "rtt.csv"
    make_samples().rename(columns={"epoch": "t", "values": "rtt"}).assign(
        t=lambda f: f.t * 1000
    ).to_csv(path, index=False)
    options = json.dumps({"time_column": "t", "rtt_column": "rtt", "time_unit": "ms"})
    page = json.loads(worker_api.analyze_upload(str(path), "{}", options, False))
    assert "error" not in page, page
    assert page["facts"].startswith("2,880 RTT samples")


def test_unreadable_upload_is_deleted_and_its_path_is_not_shown(tmp_path: Path) -> None:
    path = tmp_path / "broken.csv"
    path.write_text("nothing,useful\n1,2\n")
    page = json.loads(worker_api.analyze_upload(str(path), "{}", "{}", False))
    assert str(tmp_path) not in page["error"]
    assert not path.exists()


def test_upload_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "big.csv"
    path.write_bytes(b"0" * 2_000)
    monkeypatch.setattr(worker_api, "LIMITS", Limits(upload_mb=0))
    page = json.loads(worker_api.analyze_upload(str(path), "{}", "{}", False))
    assert "larger than 0 MB" in page["error"]
    assert not path.exists()


def test_unexpected_errors_name_only_their_type(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise KeyError("/secret/path")

    monkeypatch.setattr(worker_api.runner, "analyze", broken)
    page = json.loads(worker_api.analyze_upload("/nonexistent/upload.csv", "{}", "{}", False))
    assert "/secret/path" not in page["error"]


def test_version_names_the_libraries() -> None:
    versions = json.loads(worker_api.version())
    assert set(versions) == {"jitterbug", "ruptures", "bcp", "python"}
    expected = "bayesian-changepoint 1.3.0" if HAS_REAL_BCP else "NumPy port of"
    assert versions["bcp"].startswith(expected)


def test_version_names_the_port_in_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    install_port(monkeypatch)
    assert worker_api.bcp_implementation() == "NumPy port of bayesian-changepoint==1.3.0"


# --- the NumPy port of bayesian-changepoint ----------------------------------------------


def synthetic_series() -> dict[str, np.ndarray]:
    """Series with level and variance changes, pure noise, and a large offset."""
    rng = np.random.default_rng(1)
    return {
        "steps": np.concatenate(
            [rng.normal(10, 1, 100), rng.normal(15, 2, 80), rng.normal(9, 0.5, 120)]
        ),
        "noise": rng.normal(0, 1, 400),
        "offset": 1e6 + rng.normal(0, 0.01, 200),
        "short": np.array([1.0, 5.0]),
    }


def paper_minimum_rtt() -> np.ndarray:
    """The minimum-RTT series that Jitterbug's detector receives for the paper dataset."""
    from jitterbug.io import DataLoader
    from jitterbug.models import InputConfig

    data = DataLoader(InputConfig()).load_from_file(RAW_CSV)
    return data.compute_minimum_intervals(15).to_arrays()[1]


def offline(package: str, values: np.ndarray) -> list[np.ndarray]:
    """Q, P and Pcp of one package, called exactly as Jitterbug's detector calls it."""
    models = importlib.import_module(f"{package}.bayesian_models")
    likelihoods = importlib.import_module(f"{package}.offline_likelihoods")
    priors = importlib.import_module(f"{package}.priors")
    n = len(values)
    tables = models.offline_changepoint_detection(
        values,
        lambda x: float(priors.const_prior(x, p=1 / (n + 1))),
        likelihoods.StudentT(device="cpu"),
        device="cpu",
    )
    return [np.asarray(t.detach().cpu().numpy() if hasattr(t, "detach") else t) for t in tables]


def standardized(values: np.ndarray) -> np.ndarray:
    """The series as Jitterbug's detector hands it over (`bcp_standardize`, since 2.7.0)."""
    from jitterbug.detection import algorithms

    center, scale = algorithms.robust_location_scale(values)
    return (values - center) / scale


@real_bcp
@pytest.mark.parametrize(
    "name", ["steps", "noise", "offset", "short", "paper", "paper standardized"]
)
def test_port_equals_the_real_package(name: str) -> None:
    values = series_by_name(name)
    # Both compute a segment's moments from prefix sums. On the standardized series two of the
    # million segment likelihoods (segments of one and two points) differ by 5e-11 in rounding.
    tolerance = 1e-9 if name.endswith("standardized") else 1e-11
    for real, port in zip(offline(BCP_PACKAGE, values), offline("bcp_numpy", values), strict=True):
        assert real.shape == port.shape
        np.testing.assert_array_equal(np.isneginf(port), np.isneginf(real))
        finite = np.isfinite(real)
        np.testing.assert_allclose(port[finite], real[finite], rtol=tolerance, atol=tolerance)
    probabilities = [np.exp(offline(p, values)[2]).sum(0) for p in (BCP_PACKAGE, "bcp_numpy")]
    np.testing.assert_allclose(probabilities[1], probabilities[0], rtol=0, atol=1e-11)


def marginals(package: str, values: np.ndarray) -> np.ndarray:
    """The log marginals of one package, called exactly as Jitterbug's detector calls it."""
    models = importlib.import_module(f"{package}.bayesian_models")
    likelihoods = importlib.import_module(f"{package}.offline_likelihoods")
    priors = importlib.import_module(f"{package}.priors")
    n = len(values)
    result = models.offline_changepoint_marginals(
        values,
        lambda x: float(priors.const_prior(x, p=1 / (n + 1))),
        likelihoods.StudentT(device="cpu"),
        device="cpu",
    )
    return np.asarray(result.detach().cpu().numpy() if hasattr(result, "detach") else result)


def series_by_name(name: str) -> np.ndarray:
    if name.startswith("paper"):
        values = paper_minimum_rtt()
        return standardized(values) if name.endswith("standardized") else values
    return synthetic_series()[name]


SERIES = [*synthetic_series(), "paper", "paper standardized"]


@pytest.mark.parametrize("name", SERIES)
def test_port_marginals_are_the_column_sums_of_its_table(name: str) -> None:
    """`exp(marginals) == exp(Pcp).sum(0)`: what Jitterbug read before, without the table."""
    values = series_by_name(name)
    port = marginals("bcp_numpy", values)
    assert port.shape == (len(values) - 1,) and port.dtype == np.float64
    table = np.exp(offline("bcp_numpy", values)[2]).sum(0)
    np.testing.assert_allclose(np.exp(port), table, rtol=0, atol=1e-9)
    # The same indices pass Jitterbug's default threshold, and none is near it.
    np.testing.assert_array_equal(np.exp(port) > 0.25, table > 0.25)
    assert np.abs(table - 0.25).min() > 1e-6


@real_bcp
@pytest.mark.parametrize("name", SERIES)
def test_port_marginals_equal_the_real_package(name: str) -> None:
    values = series_by_name(name)
    real, port = marginals(BCP_PACKAGE, values), marginals("bcp_numpy", values)
    assert real.shape == port.shape and real.dtype == port.dtype
    np.testing.assert_allclose(np.exp(port), np.exp(real), rtol=0, atol=1e-9)
    # In log space too, wherever the probability is not negligible.
    visible = real > -30
    np.testing.assert_allclose(port[visible], real[visible], rtol=0, atol=1e-8)
    table = np.exp(offline(BCP_PACKAGE, values)[2]).sum(0)
    np.testing.assert_allclose(np.exp(port), table, rtol=0, atol=1e-9)


def test_port_marginals_of_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    models = importlib.import_module("bcp_numpy.bayesian_models")
    likelihoods = importlib.import_module("bcp_numpy.offline_likelihoods")

    def log_marginals(values: np.ndarray) -> np.ndarray:
        prior = np.log(1 / (len(values) + 1))
        return models.offline_changepoint_marginals(values, lambda _: prior, likelihoods.StudentT())

    assert log_marginals(np.array([3.0])).shape == (0,)
    # Past the budget the forward pass evaluates the likelihoods again: the same numbers.
    values = synthetic_series()["steps"]
    kept = log_marginals(values)
    monkeypatch.setattr(models, "_MARGINALS_CACHE_BYTES", 0)
    np.testing.assert_array_equal(log_marginals(values), kept)


@real_bcp
def test_port_prior_is_the_float32_log_of_the_original() -> None:
    real = importlib.import_module(f"{BCP_PACKAGE}.priors")
    port = importlib.import_module("bcp_numpy.priors")
    for p in (1 / 1441, 1 / 3, 0.25, 1.0):
        assert port.const_prior(5, p=p) == real.const_prior(5, p=p)


def test_port_rejects_what_the_original_rejects() -> None:
    models = importlib.import_module("bcp_numpy.bayesian_models")
    likelihoods = importlib.import_module("bcp_numpy.offline_likelihoods")
    with pytest.raises(ValueError, match="NaN"):
        models.offline_changepoint_detection(
            np.array([1.0, np.nan]), lambda _: -1.0, likelihoods.StudentT()
        )
    with pytest.raises(ValueError, match="total mass"):
        models.offline_changepoint_detection(
            np.arange(10.0), lambda _: np.log(0.5), likelihoods.StudentT()
        )
    with pytest.raises(ValueError, match="NaN"):
        models.offline_changepoint_marginals(
            np.array([1.0, np.nan]), lambda _: -1.0, likelihoods.StudentT()
        )
    with pytest.raises(ValueError, match="total mass"):
        models.offline_changepoint_marginals(
            np.arange(10.0), lambda _: np.log(0.5), likelihoods.StudentT()
        )


def paper_inferences(method: str) -> tuple[list[dict], CongestionInferenceResult]:
    """BCP on the paper dataset with the method: the exported inferences and the result."""
    config = JitterbugConfig(
        change_point_detection={"algorithm": "bcp"}, jitter_analysis={"method": method}
    )
    result = JitterbugAnalyzer(config).analyze_from_file(RAW_CSV)
    return json.loads(result.model_dump_json())["inferences"], result


BCP_GOLDEN = (35, 15)
"""Periods and congested periods of `bcp` on the paper dataset, with the standardized input
that is the default since 2.7.0 (`tests/test_paper_regression.py`). These tests run on the
repository's package (`test` jobs) and on the released one the page pins (`space-static` job)."""


@pytest.mark.parametrize("method", ["ks_test", "jitter_dispersion"])
def test_released_jitterbug_runs_bcp_on_the_port(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paper goldens of `tests/test_paper_regression.py`, on the port."""
    install_port(monkeypatch)
    from jitterbug.detection import get_available_algorithms

    assert "bcp" in get_available_algorithms()
    port, result = paper_inferences(method)
    assert (len(result.inferences), len(result.get_congested_periods())) == BCP_GOLDEN
    if HAS_REAL_BCP:
        monkeypatch.undo()
        real, _ = paper_inferences(method)
        assert port == real


# --- Pyodide ------------------------------------------------------------------------------


def same_times(value: object) -> object:
    """Parse ``*_timestamp`` strings: the CLI writes ``2017-12-02 12:30:10+00:00``, the
    exporter the page uses ``2017-12-02T12:30:10+00:00``."""
    if isinstance(value, dict):
        return {
            k: datetime.fromisoformat(v) if k.endswith("_timestamp") else same_times(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [same_times(v) for v in value]
    return value


GOLDENS = {"bcp": BCP_GOLDEN, "ruptures": (22, 11)}
"""Periods and congested periods on the paper dataset with the release that `worker.js` pins,
2.8.0, whose `bcp` standardizes its input (`bcp_standardize`) and reads the change point
probabilities from `offline_changepoint_marginals`."""


@pytest.mark.skipif(not os.environ.get("PYODIDE_CHECK"), reason="set PYODIDE_CHECK to run")
def test_pyodide_results_equal_native_results(tmp_path: Path) -> None:
    """
    Run the page's Python side in Pyodide on the paper dataset, with both detectors and both
    jitter methods, and compare each result with the native CLI run on the configuration the
    page exports. ``bcp`` runs on the NumPy port in Pyodide and on the real package natively.
    """
    node = shutil.which("node")
    assert node, "the Pyodide check needs Node"
    output = tmp_path / "pyodide.json"
    subprocess.run(
        [node, ROOT / "tests/space_static/pyodide_check.mjs", SPACE, output, RAW_CSV, "s106"],
        check=True,
        timeout=1800,
    )
    results = json.loads(output.read_text())
    assert results["version"]["ruptures"] == "1.1.10"
    assert results["version"]["bcp"] == "NumPy port of bayesian-changepoint==1.3.0"
    cli = shutil.which("jitterbug")
    for key, outcome in results["uploads"].items():
        detector = key.split()[0]
        assert outcome["deleted"]
        inferences = outcome["result"]["inferences"]
        congested = sum(i["is_congested"] for i in inferences)
        assert (len(inferences), congested) == GOLDENS[detector], key
        if detector == "bcp" and not HAS_REAL_BCP:
            continue
        config = tmp_path / f"{key.replace(' ', '-')}.yaml"
        config.write_text(outcome["config"])
        native = tmp_path / f"{key.replace(' ', '-')}.json"
        if cli:
            command = [cli, "analyze", RAW_CSV, "--config", config, "--output", native]
            subprocess.run(command, check=True, capture_output=True, timeout=600)
        else:  # the CLI's dependencies are missing: same analysis through the API
            result = JitterbugAnalyzer(JitterbugConfig.from_file(config)).analyze_from_file(RAW_CSV)
            ResultExporter().export_to_json(result, native)
        expected = json.loads(native.read_text())["inferences"]
        assert same_times(inferences) == same_times(expected), key
    # s106 of the dataset is the series of the paper dataset; the page analyzes it with bcp.
    assert results["series"]["verdict"].startswith("Congestion in 15 of 35 periods")
    assert results["series"]["downloaded"] < 7_618_022 / 2
