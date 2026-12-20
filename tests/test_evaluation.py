"""
Tests of the evaluation harness (``tools/evaluation``): its scoring functions on hand-made
cases, and one small end-to-end run on a synthetic series; nothing touches the network.
"""

import importlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from typer.testing import CliRunner

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "evaluation"
MODULES = (
    "eval_scoring",
    "eval_data",
    "eval_report",
    "eval_workload",
    "eval_runner",
    "evaluate",
    "profile_bcp",
    "tcpd_online",
)
DAY = 86_400
DAY0 = 17_000  # 2016-07-18, a day index
BIN = 900


@pytest.fixture(scope="module")
def tools() -> Any:
    """Import the harness the way ``python tools/evaluation/evaluate.py`` resolves it."""
    sys.path.insert(0, str(TOOLS))
    try:
        yield SimpleNamespace(**{name: importlib.import_module(name) for name in MODULES})
    finally:
        sys.path.remove(str(TOOLS))
        for name in MODULES:
            sys.modules.pop(name, None)


def record(
    tools: Any, assertion: str, change_points: int = 0, congested_bins: int = 0, **more: Any
):
    """Build a day record with defaults."""
    fields = {
        "series_id": "s1",
        "day": "2020-01-01",
        "assertion": assertion,
        "congested_intervals": 10,
        "bins": 96,
        "change_points": change_points,
        "congested_bins": congested_bins,
    }
    return tools.eval_scoring.DayRecord(**{**fields, **more})


# ---------------------------------------------------------------------------- days and bins
def test_day_helpers_round_trip(tools: Any) -> None:
    scoring = tools.eval_scoring
    assert scoring.day_index(0) == 0
    assert scoring.day_index(DAY - 1) == 0
    assert scoring.day_index(DAY) == 1
    assert scoring.day_string(0) == "1970-01-01"
    assert scoring.day_from_string("1970-01-02") == 1
    assert scoring.day_from_string(scoring.day_string(DAY0)) == DAY0


def test_count_by_day(tools: Any) -> None:
    counts = tools.eval_scoring.count_by_day([10, 20, DAY + 5, 3 * DAY])
    assert counts == Counter({0: 2, 1: 1, 3: 1})


def test_congested_bins_by_day_is_half_open_and_splits_at_midnight(tools: Any) -> None:
    bins = [DAY - 2 * BIN, DAY - BIN, DAY, DAY + BIN, DAY + 2 * BIN]
    counts = tools.eval_scoring.congested_bins_by_day(bins, [(DAY - BIN, DAY + 2 * BIN)])
    # The period holds the last bin of day 0 and the first two of day 1; its end is outside.
    assert counts == Counter({0: 1, 1: 2})
    assert tools.eval_scoring.congested_bins_by_day(bins, []) == Counter()


def test_window_starts(tools: Any) -> None:
    starts = tools.eval_scoring.window_starts
    assert starts(100.0, 100.0 + 15 * DAY - 1, 15) == [100.0]
    assert starts(100.0, 100.0 + 15 * DAY, 15) == [100.0, 100.0 + 15 * DAY]
    assert len(starts(0.0, 40 * DAY, 15)) == 3


# ---------------------------------------------------------------------------- agreement
def test_confusion_counts_and_scores(tools: Any) -> None:
    scores = tools.eval_scoring.confusion(
        [True, True, False, True, False], [True, True, True, False, False]
    )
    assert (scores["tp"], scores["fp"], scores["fn"], scores["tn"]) == (2, 1, 1, 1)
    assert_allclose(scores["precision"], 2 / 3)
    assert_allclose(scores["recall"], 2 / 3)
    assert_allclose(scores["f1"], 2 / 3)
    assert_allclose(scores["false_positive_rate"], 0.5)


def test_confusion_undefined_scores_are_none(tools: Any) -> None:
    scores = tools.eval_scoring.confusion([False, False], [True, False])
    assert scores["precision"] is None
    assert scores["recall"] == 0
    assert scores["f1"] == 0
    assert tools.eval_scoring.confusion([], [])["f1"] is None
    with pytest.raises(ValueError, match="same length"):
        tools.eval_scoring.confusion([True], [])


def test_day_agreement_uses_the_stage_and_leaves_other_classes_out(tools: Any) -> None:
    days = [
        record(tools, "congestion", change_points=2, congested_bins=8, congested_intervals=30),
        record(tools, "congestion", change_points=1, congested_bins=0, congested_intervals=10),
        record(tools, "congestion", change_points=0, congested_bins=0, congested_intervals=0),
        record(tools, "no_congestion", change_points=1, congested_bins=0),
        record(tools, "no_congestion"),
        record(tools, "uncorrelated", change_points=3, congested_bins=5),
        record(tools, "uncorrelated"),
        record(tools, "near_side_congestion", change_points=1),
        record(tools, "error", change_points=9, congested_bins=9),
        record(tools, "insufficient_samples", change_points=9, congested_bins=9),
    ]
    points = tools.eval_scoring.day_agreement(days, "change_points")
    assert (points["tp"], points["fp"], points["fn"], points["tn"]) == (2, 1, 1, 1)
    assert_allclose(points["weighted_recall"], 1.0)  # the missed day has no interval
    final = tools.eval_scoring.day_agreement(days, "inference")
    assert (final["tp"], final["fp"], final["fn"], final["tn"]) == (1, 0, 2, 2)
    assert final["precision"] == 1
    assert_allclose(final["recall"], 1 / 3)
    assert_allclose(final["weighted_recall"], 30 / 40)
    assert final["other"]["uncorrelated"] == {"days": 2, "flagged": 1, "rate": 0.5}
    assert points["other"]["near_side_congestion"] == {"days": 1, "flagged": 1, "rate": 1.0}
    assert final["excluded"] == {"error": 1, "insufficient_samples": 1}
    with pytest.raises(ValueError, match="unknown stage"):
        tools.eval_scoring.day_agreement(days, "jitter")


def test_false_alarms_only_look_at_quiet_days(tools: Any) -> None:
    days = [
        record(tools, "no_congestion", change_points=3),
        record(tools, "no_congestion"),
        record(tools, "no_congestion"),
        record(tools, "no_congestion", change_points=1),
        record(tools, "congestion", change_points=50),
    ]
    alarms = tools.eval_scoring.false_alarms(days)
    assert alarms == {"days": 4, "change_points": 4, "per_day": 1.0, "days_with_change_point": 0.5}
    assert tools.eval_scoring.false_alarms([])["per_day"] is None


def test_detection_counts(tools: Any) -> None:
    days = [
        record(tools, "congestion", series_id="b"),
        record(tools, "no_congestion", series_id="c"),
    ]
    counts = tools.eval_scoring.detection_counts(
        {"a": 6, "b": 0, "c": 0}, {"a": 15, "b": 15, "c": 10}, days
    )
    assert counts["change_points"] == 6
    assert counts["series_days"] == 40
    assert_allclose(counts["per_series_day"], 0.15)
    assert counts["series_without_detection"] == ["b", "c"]
    assert counts["series_with_congestion_days_without_detection"] == ["b"]


def test_assemble_days_merges_windows_and_skips_unlabeled_days(tools: Any) -> None:
    start = DAY0 * DAY
    day = tools.eval_scoring.day_string
    windows = [
        {
            "series_id": "s1",
            "day_bins": {DAY0: 96, DAY0 + 1: 40},
            "bin_epochs": [start + 10 * BIN, start + 11 * BIN, start + DAY + BIN],
            "change_points": [start + 10 * BIN, start + 12 * BIN],
            "congested": [[start + 10 * BIN, start + 12 * BIN]],
        },
        {  # the next window of the same series: its first day is the previous one's last
            "series_id": "s1",
            "day_bins": {DAY0 + 1: 56, DAY0 + 2: 96},
            "bin_epochs": [start + DAY + 50 * BIN],
            "change_points": [start + DAY + 50 * BIN],
            "congested": [],
        },
        {  # an analysis that failed reports nothing
            "series_id": "s2",
            "day_bins": {DAY0: 90},
            "bin_epochs": [],
            "change_points": [],
            "congested": [],
        },
    ]
    labels = {
        ("s1", day(DAY0)): ("congestion", 12),
        ("s1", day(DAY0 + 1)): ("no_congestion", 0),
        ("s2", day(DAY0)): ("congestion", 3),
        ("s2", day(DAY0 + 5)): ("congestion", 3),  # no data: not a record
    }
    records = tools.eval_scoring.assemble_days(windows, labels)
    assert [(r.series_id, r.day) for r in records] == [
        ("s1", day(DAY0)),
        ("s1", day(DAY0 + 1)),
        ("s2", day(DAY0)),
    ]
    first, second, failed = records
    assert (first.bins, first.change_points, first.congested_bins) == (96, 2, 2)
    assert (second.bins, second.change_points, second.congested_bins) == (96, 1, 0)
    assert (failed.assertion, failed.change_points, failed.congested_bins) == ("congestion", 0, 0)


# ---------------------------------------------------------------------------- planted changes
def test_robust_sigma_ignores_outliers(tools: Any) -> None:
    values = np.array([50.0, 51.0, 49.0, 50.0, 52.0, 48.0, 50.0, 500.0])
    assert_allclose(tools.eval_scoring.robust_sigma(values), 1.4826 * 1.0)
    assert tools.eval_scoring.robust_sigma(np.full(10, 3.0)) == 0


def test_plant_keeps_the_level_and_the_input(tools: Any) -> None:
    plant = tools.eval_scoring.plant
    values = np.full(10, 55.0)
    assert_allclose(plant(values, "step", 6, 4.0), [55] * 6 + [59] * 4)
    assert_allclose(plant(values, "boxcar", 3, 2.5, 4), [55] * 3 + [57.5] * 4 + [55] * 3)
    assert_allclose(values, 55.0)
    for arguments in (("step", 0, 1.0), ("boxcar", 3, 1.0), ("boxcar", 5, 1.0, 5), ("ramp", 3, 1)):
        with pytest.raises(ValueError):
            plant(values, *arguments)


@pytest.mark.parametrize(
    ("detections", "expected"),
    [([47], True), ([52], True), ([46], False), ([53], False), ([], False), ([3, 49, 90], True)],
)
def test_edge_detected_tolerance(tools: Any, detections: list[int], expected: bool) -> None:
    # The change sits between 49 and 50; with a tolerance of 2, indices 47..52 count.
    assert tools.eval_scoring.edge_detected(detections, 50, 2) is expected


def test_planted_outcome(tools: Any) -> None:
    outcome = tools.eval_scoring.planted_outcome
    assert outcome([49], [], 50, None, 2) == {
        "contaminated": False,
        "onset": True,
        "end": None,
        "both": True,
    }
    boxcar = outcome([49, 80], [10], 50, 16, 2)
    assert (boxcar["onset"], boxcar["end"], boxcar["both"]) == (True, False, False)
    assert outcome([49, 66], [], 50, 16, 2)["both"] is True
    # The unchanged stretch already had a detection at the falling edge.
    assert outcome([49, 66], [65], 50, 16, 2)["contaminated"] is True
    assert outcome([], [51], 50, None, 2)["contaminated"] is True


def test_power_table_groups_and_drops_contaminated_trials(tools: Any) -> None:
    def trial(height: float, onset: bool, both: bool, contaminated: bool = False) -> dict:
        return {
            "unit": "sigma",
            "shape": "boxcar",
            "duration": 4,
            "height": height,
            "onset": onset,
            "both": both,
            "contaminated": contaminated,
        }

    trials = [
        trial(5, True, True),
        trial(5, True, False),
        trial(5, False, False),
        trial(5, True, True, contaminated=True),
        trial(2, False, False),
        {**trial(5, True, True), "unit": "ms", "shape": "step", "duration": None},
    ]
    rows = tools.eval_scoring.power_table(trials)
    assert [(r["unit"], r["shape"], r["duration"], r["height"]) for r in rows] == [
        ("ms", "step", None, 5.0),
        ("sigma", "boxcar", 4, 2.0),
        ("sigma", "boxcar", 4, 5.0),
    ]
    assert (rows[2]["trials"], rows[2]["contaminated"]) == (3, 1)
    assert_allclose(rows[2]["onset"], 2 / 3)
    assert_allclose(rows[2]["both"], 1 / 3)
    assert rows[1]["onset"] == 0


def test_quiet_blocks(tools: Any) -> None:
    quiet, congested = "no_congestion", "congestion"
    labels = [quiet] * 7 + [congested] + [quiet] * 2 + [congested] + [quiet] * 3
    assertions = dict(enumerate(labels))
    bins = dict.fromkeys(assertions, 96)
    blocks = tools.eval_scoring.quiet_blocks
    # Days 0-6 give two blocks of three, 8-9 none, 11-13 one.
    assert blocks(assertions, bins, 3, 90) == [0, 3, 11]
    # A day with too few bins breaks its run.
    assert blocks(assertions, {**bins, 1: 50}, 3, 90) == [2, 11]
    # A missing day breaks it too.
    assert blocks({d: a for d, a in assertions.items() if d != 12}, bins, 3, 90) == [0, 3]


def test_trial_plan_is_reproducible_and_inside_the_host(tools: Any) -> None:
    plan = tools.eval_scoring.trial_plan
    arguments = (288, 0.5, [3.0, 10.0], [5.0], [4, 16], 2)
    first = plan(*arguments, np.random.default_rng([7, 0]))
    assert first == plan(*arguments, np.random.default_rng([7, 0]))
    assert first != plan(*arguments, np.random.default_rng([7, 1]))
    assert len(first) == 3 * 2 * 3  # heights x repeats x (step + two boxcars)
    assert {t["height_ms"] for t in first if t["unit"] == "sigma"} == {1.5, 5.0}
    for trial in first:
        if trial["shape"] == "step":
            assert 96 <= trial["start"] < 192
        else:
            assert trial["start"] >= 24 and trial["start"] + trial["duration"] <= 288 - 24
    # A host without noise cannot take heights in noise units.
    assert {t["unit"] for t in plan(288, 0.0, [3.0], [5.0], [4], 1, np.random.default_rng(0))} == {
        "ms"
    }
    with pytest.raises(ValueError, match="too short"):
        plan(60, 1.0, [3.0], [], [16], 1, np.random.default_rng(0))


# ---------------------------------------------------------------------------- data
def synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One series of eight days sampled every five minutes: 20 ms with little jitter, and on
    days 3 and 4 six hours at 35 ms with a lot of it. Days 0-2 and 5-7 are quiet.
    """
    rng = np.random.default_rng(3)
    epochs = DAY0 * DAY + np.arange(0, 8 * DAY, 300)
    day = (epochs // DAY) - DAY0
    second = epochs % DAY
    busy = np.isin(day, (3, 4)) & (second >= 12 * 3600) & (second < 18 * 3600)
    rtt = 20 + rng.exponential(0.3, len(epochs)) + busy * (15 + rng.exponential(6.0, len(epochs)))
    labels = pd.DataFrame(
        {
            "series_id": "s001",
            "day_utc": [
                pd.Timestamp((DAY0 + d) * DAY, unit="s").strftime("%Y-%m-%d") for d in range(8)
            ],
            "congested_intervals": [24 if d in (3, 4) else 0 for d in range(8)],
            "assertion": ["congestion" if d in (3, 4) else "no_congestion" for d in range(8)],
        }
    )
    return pd.DataFrame({"series_id": "s001", "epoch": epochs, "rtt_ms": rtt}), labels


def test_build_windows_cuts_long_series_and_drops_short_tails(tools: Any) -> None:
    rtt, _ = synthetic_tables()
    windows, dropped = tools.eval_data.build_windows(rtt, 15, 192, BIN)
    assert [(w.series_id, w.index, w.bins) for w in windows] == [("s001", 0, 8 * 96)]
    assert dropped == []
    windows, dropped = tools.eval_data.build_windows(rtt, 3, 200, BIN)
    assert [w.bins for w in windows] == [288, 288]
    assert dropped == [{"series_id": "s001", "index": 2, "bins": 192}]
    assert sum(len(w.epochs) for w in windows) == 6 * 288
    assert tools.eval_data.build_windows(rtt, 15, 192, BIN, series=["s999"]) == ([], [])


def test_build_hosts_takes_quiet_blocks_in_rounds(tools: Any) -> None:
    rtt, labels = synthetic_tables()
    hosts = tools.eval_data.build_hosts(rtt, labels, 3, 2, 10, BIN)
    assert [h.start_day for h in hosts] == [
        tools.eval_scoring.day_string(DAY0),
        tools.eval_scoring.day_string(DAY0 + 5),
    ]
    assert all(len(h.epochs) == 3 * 288 for h in hosts)
    assert len(tools.eval_data.build_hosts(rtt, labels, 3, 1, 10, BIN)) == 1
    assert tools.eval_data.build_hosts(rtt, labels, 4, 2, 10, BIN) == []


# ---------------------------------------------------------------------------- end to end
def test_run_and_report_on_a_synthetic_series(
    tools: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole harness with the default detector: files, measures and both commands."""
    rtt, labels = synthetic_tables()
    monkeypatch.setattr(
        tools.eval_data,
        "ensure_dataset",
        lambda folder, download: {"repo_id": "synthetic", "revision": "test", "folder": "-"},
    )
    monkeypatch.setattr(tools.eval_data, "load_tables", lambda folder: (rtt, labels))
    configs = tmp_path / "configs.yaml"
    configs.write_text("ruptures: {}\nruptures-ks:\n  jitter_analysis: {method: ks_test}\n")
    runner = CliRunner()
    arguments = ["run", "--configs", str(configs), "--output-dir", str(tmp_path), "--quick"]
    arguments += ["--label", "test", "--workers", "1", "--max-hosts", "1"]
    done = runner.invoke(tools.evaluate.app, arguments)
    assert done.exit_code == 0, done.output

    results = json.loads((tmp_path / "test.json").read_text())
    assert results["label"] == "test"
    assert results["data"]["days"] == {"congestion": 2, "no_congestion": 6}
    assert results["data"]["hosts"] == 1
    assert set(results["configs"]) == {"ruptures", "ruptures-ks"}
    default = results["configs"]["ruptures"]
    assert default["config"]["change_point_detection"]["algorithm"] == "ruptures"
    assert default["failed_windows"] == 0
    assert default["agreement"]["change_points"]["recall"] == 1
    # The pipeline classifies the periods between change points from the second one on, so
    # the first episode of a series is never inferred: one of the two days, no false positive.
    final = default["agreement"]["inference"]
    assert (final["tp"], final["fp"], final["fn"], final["tn"]) == (1, 0, 1, 6)
    assert len(default["windows"][0]["change_points"]) == 4
    assert len(default["windows"][0]["congested"]) == 1
    assert default["detections"]["series_without_detection"] == []
    planted = default["planted"]
    assert planted["hosts"] == 1 and planted["failed_hosts"] == 0
    assert {(r["unit"], r["shape"]) for r in planted["power"]} == {
        ("sigma", "step"),
        ("sigma", "boxcar"),
        ("ms", "step"),
        ("ms", "boxcar"),
    }
    tall = [r for r in planted["power"] if r["unit"] == "ms" and r["height"] == 15]
    assert all(r["onset"] == 1 for r in tall)
    # Both jitter methods share the change point stage, hence the planted runs.
    assert results["configs"]["ruptures-ks"]["planted"]["power"] == planted["power"]
    markdown = (tmp_path / "test.md").read_text()
    assert "| ruptures | 1.000 | 0.500 | 0.667 | 0.000 | 1.000 | 0.000 |" in markdown
    assert "boxcar of 16 bins, height in ms" in markdown

    both = runner.invoke(
        tools.evaluate.app, ["report", str(tmp_path / "test.json"), str(tmp_path / "test.json")]
    )
    assert both.exit_code == 0, both.output
    assert both.output.count("| test: ruptures-ks |") >= 2
    (tmp_path / "other.json").write_text("{}")
    assert (
        runner.invoke(tools.evaluate.app, ["report", str(tmp_path / "other.json")]).exit_code != 0
    )


def test_a_crash_is_recorded_and_scored_as_no_detection(
    tools: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configuration that crashes is reported as such, not silently as "nothing found"."""
    rtt, labels = synthetic_tables()
    windows, _ = tools.eval_data.build_windows(rtt, 15, 192, BIN)
    hosts = tools.eval_data.build_hosts(rtt, labels, 3, 1, 10, BIN)

    def crash(*arguments: Any, **keywords: Any) -> None:
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(tools.eval_runner, "JitterbugAnalyzer", crash)
    monkeypatch.setattr(tools.eval_runner, "ChangePointDetector", crash)
    output = tools.eval_runner.analyze_window({}, windows[0])
    assert output["error"] == "RuntimeError: detector exploded"
    assert output["change_points"] == [] and output["congested"] == []

    class WithoutStageOutputs:
        """An analyzer of another checkout that no longer exposes its stage outputs."""

        def analyze_from_dataframe(self, frame: pd.DataFrame) -> Any:
            return SimpleNamespace(inferences=[])

    monkeypatch.setattr(tools.eval_runner, "JitterbugAnalyzer", lambda _: WithoutStageOutputs())
    output = tools.eval_runner.analyze_window({}, windows[0])
    assert output["error"].startswith("AttributeError")
    scored = tools.evaluate.score_config(windows, [output], tools.eval_data.label_map(labels), BIN)
    assert scored["failed_windows"] == 1
    assert scored["errors"][0]["series_id"] == "s001"
    assert scored["agreement"]["inference"]["fn"] == 2
    assert scored["detections"]["series_with_congestion_days_without_detection"] == ["s001"]
    settings = {**tools.evaluate.QUICK, "tolerance_bins": 2, "seed": 1}
    host = tools.eval_runner.planted_host({}, hosts[0], 0, settings)
    assert host["error"] == "RuntimeError: detector exploded" and host["trials"] == []
    planted = tools.evaluate.score_planted([host], 3)
    assert (planted["hosts"], planted["failed_hosts"], planted["power"]) == (0, 1, [])


def test_configs_file_is_valid_and_names_both_detectors(tools: Any) -> None:
    from jitterbug.models import JitterbugConfig

    configs = tools.evaluate.load_configs(tools.evaluate.DEFAULT_CONFIGS, None)
    algorithms = {
        name: JitterbugConfig(**overrides).change_point_detection.algorithm
        for name, overrides in configs.items()
    }
    assert algorithms["bcp"] == "bcp" and algorithms["ruptures"] == "ruptures"
    assert list(tools.evaluate.load_configs(tools.evaluate.DEFAULT_CONFIGS, ["bcp"])) == ["bcp"]
    keys = {name: tools.eval_runner.detection_key(overrides) for name, overrides in configs.items()}
    assert keys["bcp"] == keys["bcp-ks"] != keys["ruptures"] == keys["ruptures-ks"]
    online = {name for name, overrides in configs.items() if tools.eval_runner.is_online(overrides)}
    assert online == {name for name in configs if name.startswith("online-")}
    assert keys["online-bocpd"] == keys["online-bocpd-ks"] != keys["online-bocpd-std"]
    assert keys["online-bocpd"] != keys["ruptures"]  # same detector settings, another back end


# ---------------------------------------------------------------------------- online back ends
def _event(kind: str, emitted_at: float, start: float, **more: Any) -> Any:
    from jitterbug.streaming import StreamingEvent

    return StreamingEvent(kind=kind, emitted_at=emitted_at, start_epoch=start, **more)  # type: ignore[arg-type]


def test_online_outcome_applies_revisions_and_leaves_the_stream_start_out(tools: Any) -> None:
    final = {"stage": "final"}
    events = [
        _event("change_point", 900, 0),  # the stream start
        _event("change_point", 9_900, 9_000),
        _event("verdict", 9_900, 0, end_epoch=9_000, is_congested=False, **final),
        _event("revision", 11_700, 9_900, revised_from=9_000),
        _event("verdict", 12_000, 9_900, stage="provisional", is_congested=True),
        _event("change_point", 20_700, 18_000),
        _event("verdict", 20_700, 9_900, end_epoch=18_000, is_congested=True, **final),
    ]
    assert tools.eval_runner.online_outcome(events) == {
        "change_points": [9_900.0, 18_000.0],
        "congested": [[9_900.0, 18_000.0]],
        "periods": 2,
        "change_point_delays": [900.0, 2_700.0],
        "final_delays": [900.0, 2_700.0],
    }


def test_online_summary_and_window_cost(tools: Any) -> None:
    hour = 3600.0
    windows = [
        {"change_point_delays": [900.0], "final_delays": [hour, 7 * hour], "seconds": 2.0},
        {"change_point_delays": [], "final_delays": [3 * hour], "seconds": 4.0, "peak_rss_mb": 300},
        {"change_point_delays": [], "final_delays": [], "seconds": 9.0, "error": "boom"},
    ]
    summary = tools.eval_scoring.online_summary(windows)
    assert summary["change_point_delay_s"] == {"count": 1, "median": 900, "p90": 900, "max": 900}
    assert summary["final_delay_s"]["median"] == 3 * hour
    assert (summary["late_finals"], summary["final_delay_s"]["count"]) == (1, 3)
    assert_allclose(summary["late_final_rate"], 1 / 3)
    assert tools.eval_scoring.online_summary([{"seconds": 1.0}]) is None  # offline
    cost = tools.eval_scoring.window_cost(windows)
    assert (cost["seconds"]["count"], cost["seconds"]["median"]) == (2, 3.0)  # no failed window
    assert cost["peak_rss_mb"] == {"count": 1, "median": 300, "p90": 300, "max": 300}


def test_run_replays_an_online_configuration(
    tools: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configuration with a ``streaming`` section is replayed; its events are scored."""
    rtt, labels = synthetic_tables()
    monkeypatch.setattr(
        tools.eval_data,
        "ensure_dataset",
        lambda folder, download: {"repo_id": "synthetic", "revision": "test", "folder": "-"},
    )
    monkeypatch.setattr(tools.eval_data, "load_tables", lambda folder: (rtt, labels))
    configs = tmp_path / "configs.yaml"
    # The window back end with the default detector needs no extra.
    configs.write_text(
        "window:\n  streaming: {backend: window, rerun_every_bins: 8}\n"
        "  jitter_analysis: {method: ks_test}\n"
    )
    arguments = ["run", "--configs", str(configs), "--output-dir", str(tmp_path), "--quick"]
    arguments += ["--label", "online", "--workers", "1", "--max-hosts", "1", "--fresh-processes"]
    done = CliRunner().invoke(tools.evaluate.app, arguments)
    assert done.exit_code == 0, done.output

    result = json.loads((tmp_path / "online.json").read_text())["configs"]["window"]
    assert result["failed_windows"] == 0
    assert result["agreement"]["change_points"]["recall"] == 1
    assert len(result["windows"][0]["change_points"]) == 4  # the stream start is not counted
    online = result["online"]
    assert online["change_point_delay_s"]["count"] == 4
    assert 0 < online["change_point_delay_s"]["median"] <= 6 * 3600
    assert (online["final_delay_s"]["count"], result["congested_periods"]) == (3, 2)
    assert result["window_cost"]["peak_rss_mb"]["max"] > 0
    tall = [r for r in result["planted"]["power"] if r["unit"] == "ms" and r["height"] == 15]
    assert tall and all(r["onset"] == 1 for r in tall)
    markdown = (tmp_path / "online.md").read_text()
    assert "## Online back ends: when events are reported" in markdown
    assert "peak memory of the process (MB)" in markdown


def test_offline_report_has_no_online_table(tools: Any) -> None:
    assert (
        tools.eval_report.online_table([{"label": "x", "configs": {"a": {"online": None}}}]) == ""
    )


def test_tcpd_detect_reports_the_index_of_a_step_and_renders(tools: Any) -> None:
    overrides = {"streaming": {"backend": "window", "rerun_every_bins": 8}}
    values = np.random.default_rng(5).normal(0.0, 1.0, 240)
    values[120:] += 12.0  # negative values too: the series is shifted before it is pushed
    found = tools.tcpd_online.detect(overrides, values)
    assert len(found) == 1 and abs(found[0] - 120) <= 2

    scores = {"f1": 0.5, "cover": 0.25, "cps": [3]}
    moved = {**scores, "cps": [4]}
    results = {
        "configs": {"a": {}, "b": {}},
        "series_scored": 1,
        "series": {
            "nile": {"standardized": {"a": scores, "b": moved}, "raw": {"a": scores, "b": scores}}
        },
    }
    table = tools.tcpd_online.render(results)
    assert "| standardized | b | 0.500 | 0.250 | 1 | 1 |" in table
    assert "| raw | b | 0.500 | 0.250 | 1 | 0 |" in table


# ---------------------------------------------------------------------------- profiling
def test_workload_series_differ_only_in_level(tools: Any) -> None:
    high = tools.eval_workload.series(192, "high-level")
    low = tools.eval_workload.series(192, "low-level")
    assert_allclose(high - low, 54.0)
    assert_allclose(high, tools.eval_workload.series(192, "high-level"))
    assert low.min() > 0
    assert_allclose(np.median(low[72:88]) - np.median(low[:72]), 15.0, atol=0.5)


def test_profile_measures_the_default_detector_and_renders(tools: Any) -> None:
    profile = tools.profile_bcp
    measured = profile.measure_here("ruptures", 192, "low-level", profile=True)
    assert measured["change_points"] >= 2
    assert measured["seconds"] > 0 and measured["cpu_seconds"] > 0
    assert measured["peak_mb"] >= measured["baseline_mb"]
    assert len(measured["functions"]) == 5
    skipped = {"backend": "torch", "length": 11520, "workload": "low-level", "skipped": "skipped"}
    table = profile.render([measured, skipped])
    assert "| ruptures | low-level | 192 |" in table
    assert "| torch | low-level | 11,520 | skipped | | | | | |" in table
    assert_allclose(profile.predicted_table_gb(11520, 6), 6.37, atol=0.01)


def test_bayesian_candidates_match_public_profiles(tools: Any) -> None:
    from jitterbug.models import JitterbugConfig

    configs = tools.evaluate.load_configs(TOOLS / "bayesian.yaml", None)
    for name in ("bocpd-balanced", "bocpd-f1", "bcp-local"):
        assert tools.eval_runner.build_config(configs[name]) == JitterbugConfig.from_profile(name)


def test_grouped_selection_uses_only_other_networks(tools: Any) -> None:
    groups = {"a": "west", "b": "west", "c": "east"}
    candidates = {
        name: [
            record(tools, "congestion", congested_bins=int(group == name), series_id=sid)
            for sid, group in groups.items()
        ]
        for name in ("west", "east")
    }
    groups["d"] = "unscored"
    for days in candidates.values():
        days.append(record(tools, "uncorrelated", series_id="d"))
    validate = tools.eval_scoring.grouped_validation
    result = validate(candidates, groups)
    assert [(f["group"], f["selected"]) for f in result["folds"]] == [
        ("east", "west"),
        ("west", "east"),
    ]
    assert result["pooled"]["fn"] == 3
    assert result["pooled"]["f1"] == 0
    ties = validate({"z": candidates["west"], "a": candidates["west"]}, groups)
    assert all(f["selected"] == "z" for f in ties["folds"])
    assert ties["pooled"]["f1"] == pytest.approx(0.8)


def test_grouped_selection_rejects_incomparable_days(tools: Any) -> None:
    validate = tools.eval_scoring.grouped_validation
    groups = {"s1": "a", "s2": "b"}
    first = record(tools, "congestion")
    second = record(tools, "no_congestion", series_id="s2")
    with pytest.raises(ValueError, match="same labeled days"):
        validate({"a": [first, second], "b": [first]}, groups)
    with pytest.raises(ValueError, match="same labeled days"):
        validate({"a": [first, first]}, groups)
    with pytest.raises(ValueError, match="two groups"):
        validate({"a": [first]}, groups)
    with pytest.raises(ValueError, match="No congestion"):
        validate({"a": [first, second]}, groups)
    with pytest.raises(ValueError, match="Missing group"):
        validate({"a": [first, second]}, {})


def test_cross_validate_uses_pinned_series_and_one_mode(
    tools: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    pytest.importorskip("pyarrow")
    path = tmp_path / "series.parquet"
    pd.DataFrame(
        {
            "series_id": ["a", "b", "c"],
            "neighbor_id": ["x", "x", "y"],
            "monitor_id": ["1", "2", "3"],
        }
    ).to_parquet(path)
    dataset = {"repo_id": "test", "revision": "v1"}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pinned = {**dataset, "files": {path.name: {"sha256": digest}}}
    monkeypatch.setattr(tools.eval_data, "manifest", lambda: pinned)
    days = [record(tools, "congestion", series_id=sid).to_dict() for sid in "abc"]
    configs = {
        "online": {"overrides": {"streaming": {}}, "failed_windows": 0, "days": days},
        "offline": {"overrides": {}, "failed_windows": 1, "days": days},
    }
    file = tmp_path / "run.json"
    file.write_text(json.dumps({"dataset": dataset, "schema": 1, "configs": configs}))
    args = ["cross-validate", str(file), "--data", str(tmp_path), "--mode"]
    cli = CliRunner()
    for group, count in (("neighbor_id", 2), ("monitor_id", 3)):
        result = cli.invoke(tools.evaluate.app, [*args, "online", "--group-by", group])
        assert result.exit_code == 0, result.output
        folds = json.loads(result.output)["folds"]
        assert len(folds) == count
        assert all(f["selected"] == "online" for f in folds)
    assert "failed windows" in cli.invoke(tools.evaluate.app, [*args, "offline"]).output
    pinned["revision"] = "v2"
    assert "revision" in cli.invoke(tools.evaluate.app, [*args, "online"]).output
    pinned["revision"] = "v1"
    path.write_bytes(b"invalid")
    assert cli.invoke(tools.evaluate.app, [*args, "online"]).exit_code == 2
