"""The Hugging Face Space (`huggingface/space/`): its non-UI functions and a smoke test.

Gradio is not a dependency of the package, so these tests are skipped without it. The `space`
CI job runs them with the Space's own `requirements.txt`.
"""

import base64
import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gradio")
pytest.importorskip("pyarrow")

ROOT = Path(__file__).parents[1]
SPACE = ROOT / "huggingface" / "space"
sys.path.insert(0, str(SPACE))

import httpx  # noqa: E402
import yaml  # noqa: E402
from demo import dataset as dataset_module  # noqa: E402
from demo import figure, page, runner, ui  # noqa: E402
from demo.runner import AnalysisError, Limits  # noqa: E402
from demo.settings import DETECTORS, METHODS, Settings  # noqa: E402

from jitterbug import JitterbugAnalyzer, JitterbugConfig  # noqa: E402

DAY = 86_400
START = 1_512_172_800  # 2017-12-02 00:00 UTC


def make_samples(days: int = 4, seed: int = 0) -> pd.DataFrame:
    """Samples every two minutes, with six hours of higher RTT and jitter every day."""
    rng = np.random.default_rng(seed)
    epoch = START + np.arange(0, days * DAY, 120)
    busy = (epoch % DAY) >= 18 * 3600
    values = 20 + rng.exponential(np.where(busy, 12.0, 0.5)) + np.where(busy, 25.0, 0.0)
    return pd.DataFrame({"epoch": epoch, "values": values})


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with the three files of the dataset, for two synthetic series."""
    folder = tmp_path_factory.mktemp("dataset")
    frames, series, labels = [], [], []
    for seed, series_id in enumerate(("s001", "s106")):
        samples = make_samples(seed=seed).rename(columns={"values": "rtt_ms"})
        frames.append(samples.assign(series_id=series_id))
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
    pd.concat(frames).to_parquet(folder / "rtt.parquet")
    pd.DataFrame(series).to_parquet(folder / "series.parquet")
    pd.DataFrame(labels).to_parquet(folder / "labels.parquet")
    return folder


@pytest.fixture
def local_dataset(dataset_dir: Path, monkeypatch: pytest.MonkeyPatch) -> dataset_module.Dataset:
    """The synthetic dataset, opened as the app opens a local folder."""
    monkeypatch.setenv(dataset_module.DATASET_DIR_VARIABLE, str(dataset_dir))
    return dataset_module.open_dataset()


@pytest.fixture(scope="module")
def analysis() -> runner.Analysis:
    """One analysis of the synthetic series, with the defaults."""
    return runner.analyze(make_samples(), JitterbugConfig(), Limits())


# --- settings -----------------------------------------------------------------------------


def test_default_settings_are_the_library_defaults() -> None:
    assert Settings().to_config().model_dump() == JitterbugConfig().model_dump()


def test_offered_choices_come_from_the_models() -> None:
    assert set(DETECTORS) == {"ruptures", "bcp"}
    assert set(METHODS) == {"jitter_dispersion", "ks_test"}


# --- dataset ------------------------------------------------------------------------------


def test_local_folder_replaces_the_hub(local_dataset: dataset_module.Dataset) -> None:
    assert local_dataset.origin == "local copy"
    assert list(local_dataset.series.index) == ["s001", "s106"]
    assert set(local_dataset.samples("s106")["series_id"]) == {"s106"}
    assert list(local_dataset.labels("s106")["day_utc"])[0] == "2017-12-02"


def test_missing_local_file_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dataset_module.DATASET_DIR_VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="rtt.parquet"):
        dataset_module.open_dataset()


def test_hub_download_is_pinned(dataset_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def download(repo_id: str, name: str, *, repo_type: str, revision: str) -> str:
        calls.append((repo_id, repo_type, revision))
        return str(dataset_dir / name)

    monkeypatch.delenv(dataset_module.DATASET_DIR_VARIABLE, raising=False)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    opened = dataset_module.open_dataset()

    manifest = json.loads((ROOT / "huggingface/dataset/manifest.json").read_text())
    assert set(calls) == {(manifest["repo_id"], "dataset", manifest["revision"])}
    assert manifest["revision"] in opened.origin


# --- runner -------------------------------------------------------------------------------


@pytest.mark.parametrize("detector", DETECTORS)
@pytest.mark.parametrize("method", METHODS)
def test_run_returns_what_the_library_returns(detector: str, method: str) -> None:
    config = Settings(detector=detector, method=method).to_config()
    samples = make_samples()
    ours = runner.run(samples, config)
    direct = JitterbugAnalyzer(config).analyze_from_dataframe(samples)
    assert ours.result.model_dump() == direct.model_dump()
    assert ours.result.get_congested_periods()
    assert ours.samples.shape == (2, len(samples))


def test_too_many_intervals_names_one_that_fits() -> None:
    epochs = START + np.arange(0, 40 * DAY, 300)
    with pytest.raises(AnalysisError, match=r"3,840 intervals of 15 minutes.*to 30 minutes"):
        runner.check_intervals(epochs, 15, Limits())


def test_too_many_intervals_at_every_length() -> None:
    epochs = START + np.arange(0, 40 * DAY, 300)
    with pytest.raises(AnalysisError, match="shorter series"):
        runner.check_intervals(epochs, 15, Limits(intervals=5))


def test_row_limit() -> None:
    with pytest.raises(AnalysisError, match="2,880 rows; the demo reads at most 100"):
        runner.run(make_samples(), JitterbugConfig(), Limits(rows=100))


def test_too_short_series() -> None:
    with pytest.raises(AnalysisError, match="at least two intervals"):
        runner.run(make_samples().head(3), JitterbugConfig())


def test_time_limit() -> None:
    with pytest.raises(AnalysisError, match="stopped after 0 seconds"):
        runner.run(make_samples(), JitterbugConfig(), Limits(seconds=0.001))


@pytest.mark.skipif(sys.platform != "linux", reason="the memory cap is Linux only")
def test_memory_limit() -> None:
    with pytest.raises(AnalysisError, match="more memory"):
        runner.run(make_samples(days=30), JitterbugConfig(), Limits(memory_mb=20))


def test_unexpected_errors_are_logged_without_their_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    try:
        raise KeyError("10.0.0.1")
    except KeyError as e:
        message = runner._describe(e, Path("rtts.csv"))
    assert "unexpected error" in message
    assert "KeyError" in caplog.text
    assert "10.0.0.1" not in message + caplog.text.replace('raise KeyError("10.0.0.1")', "")


@pytest.mark.skipif(sys.platform != "linux", reason="the memory cap is Linux only")
def test_compressed_file_that_expands_too_much(tmp_path: Path) -> None:
    path = tmp_path / "rtts.csv.gz"
    with gzip.open(path, "wt") as file:
        file.write("epoch,values\n")
        for _ in range(100):
            file.write("1512172800,20.0\n" * 100_000)
    assert path.stat().st_size < 1_000_000
    with pytest.raises(AnalysisError, match="more memory|rows"):
        runner.run(path, JitterbugConfig(), Limits(memory_mb=200))


# --- uploads ------------------------------------------------------------------------------


def test_upload_is_analyzed_and_deleted(tmp_path: Path) -> None:
    path = tmp_path / "rtts.csv"
    make_samples().to_csv(path, index=False)
    result = ui.analyze_upload(path, Settings(), {"time_column": "epoch", "rtt_column": " "})
    assert "Congestion in" in result.summary
    assert result.labels.empty
    assert not path.exists()


def test_upload_options_reach_the_library(tmp_path: Path) -> None:
    path = tmp_path / "rtts.csv"
    samples = make_samples()
    pd.DataFrame({"when": samples["epoch"] * 1000, "us": samples["values"] * 1000}).to_csv(
        path, index=False
    )
    options = {"time_column": "when", "rtt_column": "us", "time_unit": "ms", "rtt_unit": "us"}
    assert "Congestion in" in ui.analyze_upload(path, Settings(), options).summary


def test_unreadable_upload_is_deleted_and_its_path_is_not_shown(tmp_path: Path) -> None:
    path = tmp_path / "rtts.csv"
    path.write_text("a,b\n1,2\n")
    with pytest.raises(AnalysisError) as caught:
        ui.analyze_upload(path, Settings(), {})
    assert "epoch" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)
    assert not path.exists()


def test_upload_size_limit(tmp_path: Path) -> None:
    path = tmp_path / "rtts.csv"
    with path.open("wb") as file:
        file.truncate(runner.LIMITS.upload_mb * 2**20 + 1)
    with pytest.raises(AnalysisError, match="larger than 20 MB"):
        ui.analyze_upload(path, Settings(), {})
    assert not path.exists()


def test_analyze_without_a_file() -> None:
    with pytest.raises(AnalysisError, match="Choose a file"):
        ui.analyze_upload(None, Settings(), {})


# --- figure -------------------------------------------------------------------------------


def test_thin_keeps_every_kth_sample_under_the_limit() -> None:
    samples = np.arange(20.0).reshape(2, 10)
    kept, step = figure.thin(samples, limit=4)
    assert step == 3
    np.testing.assert_allclose(kept[0], [0, 3, 6, 9])
    assert figure.thin(samples, limit=10)[1] == 1


def test_axis_top_ignores_rare_spikes_but_not_the_minimum() -> None:
    rtt = np.full(1000, 10.0)
    rtt[0] = 900.0
    samples = np.vstack([np.arange(1000.0), rtt])
    assert figure.axis_top(samples, np.array([[0.0, 1.0], [10.0, 10.0]])) < 20
    assert figure.axis_top(samples, np.array([[0.0, 1.0], [10.0, 80.0]])) > 80


def test_break_gaps_stops_the_line_where_samples_are_missing() -> None:
    minimum = np.array([[0.0, 900.0, 90_000.0], [1.0, 2.0, 3.0]])
    np.testing.assert_allclose(
        figure.break_gaps(minimum, 15)[1], [1.0, 2.0, np.nan, 3.0], equal_nan=True
    )


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("labeled", [False, True])
def test_render_returns_a_png(
    analysis: runner.Analysis,
    local_dataset: dataset_module.Dataset,
    narrow: bool,
    labeled: bool,
) -> None:
    labels = local_dataset.labels("s106") if labeled else None
    assert figure.render(analysis, labels, narrow).startswith(b"\x89PNG")


# --- page ---------------------------------------------------------------------------------


def test_series_page(local_dataset: dataset_module.Dataset) -> None:
    result = ui.analyze_series(local_dataset, "s106", Settings())
    assert "Congestion in" in result.summary
    assert len(result.periods) > 2
    assert set(result.periods["Congested"]) == {"Yes", "No"}
    assert list(result.labels["Label"]) == ["Congestion", "Congestion", "No congestion", "Error"]


def test_unknown_series(local_dataset: dataset_module.Dataset) -> None:
    with pytest.raises(AnalysisError, match="Choose a series"):
        ui.analyze_series(local_dataset, "s999", Settings())


def test_downloads_reproduce_the_run_on_the_complete_file(
    local_dataset: dataset_module.Dataset, tmp_path: Path
) -> None:
    downloads = ui.analyze_series(local_dataset, "s106", Settings(detector="bcp")).downloads
    files = dict(re.findall(r'download="s106-([^"]+)" href="data:[^,]+,([^"]+)"', downloads))
    result = json.loads(base64.b64decode(files["result.json"]))
    config_path = tmp_path / "config.yaml"
    config_path.write_bytes(base64.b64decode(files["config.yaml"]))

    analyzer = JitterbugAnalyzer(JitterbugConfig.from_file(config_path))
    again = analyzer.analyze_from_file(local_dataset.rtt_path)
    assert [p["start_epoch"] for p in result["inferences"]] == [
        p.start_epoch for p in again.inferences
    ]
    assert result["metadata"]["config"] == again.metadata["config"]
    assert result["metadata"]["config"]["change_point_detection"]["algorithm"] == "bcp"


def test_file_names_and_messages_are_escaped(analysis: runner.Analysis) -> None:
    name = '<img src=x>".csv'
    shown = page.result_page(analysis, JitterbugConfig(), name, name)
    assert "<img src=x>" not in shown.summary + shown.figure + shown.downloads
    assert "<b>" not in page.error_page("<b>").summary


def test_no_change_points_is_explained() -> None:
    flat = make_samples().assign(values=20.0)
    quiet = runner.analyze(flat, JitterbugConfig(), Limits())
    shown = page.result_page(quiet, JitterbugConfig(), "flat", "flat.csv")
    assert "No period to classify" in shown.summary
    assert list(shown.periods.columns) == page.PERIOD_COLUMNS


# --- Space repository ---------------------------------------------------------------------


def test_readme_header_matches_the_code() -> None:
    header = yaml.safe_load((SPACE / "README.md").read_text(encoding="utf-8").split("---")[1])
    requirements = (SPACE / "requirements.txt").read_text()
    assert header["sdk"] == "gradio"
    assert (SPACE / header["app_file"]).is_file()
    assert f"gradio=={header['sdk_version']}\n" in requirements
    assert header["datasets"] == [dataset_module.DATASET_REPO_ID]


def test_app_starts_and_analyzes_the_default_example(dataset_dir: Path, tmp_path: Path) -> None:
    """Start `python app.py` as the Space does and replay the browser's first request."""
    space = tmp_path / "space"  # a copy, so that nothing outside the folder is needed
    shutil.copytree(SPACE, space, ignore=shutil.ignore_patterns("__pycache__"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    environment = {
        **os.environ,
        "DATASET_DIR": str(dataset_dir),
        "GRADIO_SERVER_PORT": str(port),
        "GRADIO_ANALYTICS_ENABLED": "False",
    }
    log = tmp_path / "app.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=space,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 120
        while True:
            assert process.poll() is None, log.read_text()
            assert time.monotonic() < deadline, log.read_text()
            try:
                config = httpx.get(f"{url}/config", timeout=5).json()
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        assert config["title"] == "Jitterbug demo"
        load = next(d for d in config["dependencies"] if [None, "load"] in _targets(d))
        values = {c["id"]: c["props"].get("value") for c in config["components"]}
        body = {
            "data": [values[component] for component in load["inputs"]],
            "fn_index": load["id"],
            "session_hash": "smoke",
        }
        httpx.post(f"{url}/gradio_api/queue/join", json=body, timeout=10).raise_for_status()
        stream = httpx.get(
            f"{url}/gradio_api/queue/data", params={"session_hash": "smoke"}, timeout=120
        ).text
        assert '"msg":"process_completed"' in stream.replace(" ", "")
        assert "Congestion in" in stream
        assert "data:image/png;base64" in stream
    finally:
        process.kill()
        process.wait()


def _targets(dependency: dict) -> list:
    """Return the (component, event) pairs of a dependency, with ``None`` for the page."""
    return [
        [None if event == "load" else component, event]
        for component, event in dependency["targets"]
    ]
