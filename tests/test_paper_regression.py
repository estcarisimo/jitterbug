"""
Regression tests against the PAM 2022 dataset bundled in ``examples/network_analysis``.

Two kinds of assertion, deliberately kept apart:

* **Golden values** pin what the current implementation produces (period and congestion
  counts). They exist to catch unintended behavior changes; if a change is intended,
  update the numbers and say why in the changelog.
* **Agreement with the paper's reference output** (``expected_results/*.csv``, produced
  by the 1.x scripts) is measured by interval overlap, because the 2.x minimum-RTT binning
  does not reproduce the 1.x interval boundaries exactly. The thresholds are the current
  recall with zero spurious detections; they must not go down.
"""

import csv
import importlib.util
from pathlib import Path

import pytest
from numpy.testing import assert_allclose

from jitterbug import JitterbugAnalyzer, JitterbugConfig
from jitterbug.io import DataLoader
from jitterbug.models import CongestionInferenceResult
from jitterbug.streaming import replay

from .conftest import needs_rust_backend

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "network_analysis"
RAW_CSV = DATA_DIR / "data" / "raw.csv"
REFERENCE = {
    "jitter_dispersion": DATA_DIR / "expected_results" / "jd_inferences.csv",
    "ks_test": DATA_DIR / "expected_results" / "kstest_inferences.csv",
}

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="PAM 2022 dataset not present")

Interval = tuple[float, float]


def _reference_congested(method: str) -> list[Interval]:
    with REFERENCE[method].open() as f:
        rows = list(csv.DictReader(f))
    return [(float(r["starts"]), float(r["ends"])) for r in rows if float(r["congestion"]) == 1]


def _congested(results: CongestionInferenceResult) -> list[Interval]:
    return [(p.start_epoch, p.end_epoch) for p in results.inferences if p.is_congested]


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _covers(needle: Interval, haystack: list[Interval]) -> bool:
    """True when some interval in ``haystack`` overlaps more than half of ``needle``."""
    return any(_overlap(needle, other) > 0.5 * (needle[1] - needle[0]) for other in haystack)


def _agreement(results: CongestionInferenceResult, method: str) -> tuple[int, int, int]:
    """Return (reference periods recovered, reference periods, spurious detections)."""
    ours, theirs = _congested(results), _reference_congested(method)
    recovered = sum(_covers(ref, ours) for ref in theirs)
    spurious = sum(not _covers(mine, theirs) for mine in ours)
    return recovered, len(theirs), spurious


def _run(algorithm: str, method: str) -> CongestionInferenceResult:
    config = JitterbugConfig()
    config.change_point_detection.algorithm = algorithm  # type: ignore[assignment]
    config.jitter_analysis.method = method  # type: ignore[assignment]
    return JitterbugAnalyzer(config).analyze_from_file(RAW_CSV)


@pytest.fixture(scope="module")
def ruptures_jd() -> CongestionInferenceResult:
    return _run("ruptures", "jitter_dispersion")


def test_ruptures_jitter_dispersion_golden(ruptures_jd: CongestionInferenceResult) -> None:
    assert len(ruptures_jd.inferences) == 22
    assert len(_congested(ruptures_jd)) == 11
    assert ruptures_jd.metadata["total_measurements"] == 47163


def test_ruptures_jitter_dispersion_agrees_with_paper(
    ruptures_jd: CongestionInferenceResult,
) -> None:
    recovered, total, spurious = _agreement(ruptures_jd, "jitter_dispersion")
    assert total == 15
    assert recovered >= 11
    assert spurious == 0


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
class TestBayesianKSTest:
    """The paper's configuration: Bayesian change points + Kolmogorov-Smirnov test."""

    @pytest.fixture(scope="class")
    def bcp_ks(self) -> CongestionInferenceResult:
        return _run("bcp", "ks_test")

    def test_golden(self, bcp_ks: CongestionInferenceResult) -> None:
        # 28 / 14 up to 2.6, when the detector ran on the raw series (`test_raw_input_golden`).
        assert len(bcp_ks.inferences) == 35
        assert len(_congested(bcp_ks)) == 15

    def test_agrees_with_paper(self, bcp_ks: CongestionInferenceResult) -> None:
        recovered, total, spurious = _agreement(bcp_ks, "ks_test")
        assert total == 15
        assert recovered >= 14
        # The hour before the episode of December 3 (11:00 to 12:00), when the minimum RTT is
        # already 2 to 3 ms above the baseline: a congested period of its own next to the
        # episode, a quarter of it inside the reference episode, which starts at 11:45.
        assert spurious == 1

    def test_raw_input_golden(self) -> None:
        """`bcp_standardize: false` reproduces the results of 2.6 and earlier."""
        config = JitterbugConfig()
        config.change_point_detection.algorithm = "bcp"  # type: ignore[assignment]
        config.change_point_detection.bcp_standardize = False
        config.jitter_analysis.method = "ks_test"  # type: ignore[assignment]
        raw = JitterbugAnalyzer(config).analyze_from_file(RAW_CSV)
        assert len(raw.inferences) == 28
        assert len(_congested(raw)) == 14
        assert _agreement(raw, "ks_test") == (14, 15, 0)


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
class TestOnlineReplay:
    """The online mode (MAP rule, defaults, KS test) replayed over the paper dataset."""

    @pytest.fixture(scope="class")
    def summary(self) -> dict:
        from jitterbug.io import DataLoader
        from jitterbug.streaming import replay, score

        config = JitterbugConfig()
        config.jitter_analysis.method = "ks_test"  # type: ignore[assignment]
        dataset = DataLoader().load_from_file(RAW_CSV)
        return score(replay(dataset, config), REFERENCE["ks_test"])

    def test_golden(self, summary: dict) -> None:
        assert summary["change_points"] == 33
        assert summary["periods"] == 31
        assert summary["congested"] == 15
        assert summary["provisional_pairs"] == 31
        assert summary["provisional_flips"] == 0

    def test_agrees_with_paper(self, summary: dict) -> None:
        assert summary["reference_congested"] == 15
        assert summary["recovered"] >= 14
        assert summary["spurious"] == 0
        assert summary["boundaries_within_30min"] == 20
        assert summary["boundaries_within_5min"] == 8
        assert_allclose(summary["boundary_offset_min_mean"], 18.1, atol=0.05)
        assert summary["reference_boundaries"] == 30
        assert summary["revisions"] == 0

    def test_detection_delays(self, summary: dict) -> None:
        # One bin is 15 min; delays are measured to the sample that closes the bin.
        assert_allclose(summary["onset_delay_min_median"], 15.0, atol=0.1)
        assert_allclose(summary["onset_delay_min_max"], 90.0, atol=0.1)
        assert_allclose(summary["return_delay_min_median"], 135.0, atol=0.1)
        assert_allclose(summary["return_delay_min_max"], 255.0, atol=0.1)


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
class TestOnlineDispersionReplay:
    """The online mode with causal jitter dispersion, against the paper's dispersion reference."""

    @pytest.fixture(scope="class")
    def summary(self) -> dict:
        from jitterbug.io import DataLoader
        from jitterbug.streaming import replay, score

        config = JitterbugConfig()
        config.change_point_detection.algorithm = "bcp"  # type: ignore[assignment]
        config.jitter_analysis.method = "jitter_dispersion"  # type: ignore[assignment]
        dataset = DataLoader().load_from_file(RAW_CSV)
        return score(replay(dataset, config), REFERENCE["jitter_dispersion"])

    def test_golden(self, summary: dict) -> None:
        assert summary["change_points"] == 33
        assert summary["periods"] == 31
        assert summary["congested"] == 15
        assert summary["provisional_pairs"] == 31
        assert summary["provisional_flips"] == 0

    def test_agrees_with_paper(self, summary: dict) -> None:
        assert summary["reference_congested"] == 15
        assert summary["recovered"] >= 14
        assert summary["spurious"] == 0


@pytest.fixture(scope="module")
def runs() -> dict:
    """State-change replays per jitter method, run once each when first needed."""
    return {}


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
@pytest.mark.parametrize("method", ["ks_test", "jitter_dispersion"])
class TestStateChangeReplay:
    """State changes on top of the incremental back end (defaults, one bin for the early rule)."""

    GOLDEN = {
        "ks_test": {
            "state_changes": 29,
            "suspected": 14,
            "suspected_onsets": 14,
            "suspected_returns": 0,
            "suspected_confirmed": 14,
            "suspected_retracted": 0,
            "confirmed_without_suspicion": 15,
            "corrected_by_final": 0,
            "reference_congested_suspected": 13,
            "suspected_onsets_outside_reference": 1,
        },
        "jitter_dispersion": {
            "state_changes": 29,
            "suspected": 24,
            "suspected_onsets": 15,
            "suspected_returns": 9,
            "suspected_confirmed": 24,
            "suspected_retracted": 0,
            "confirmed_without_suspicion": 5,
            "corrected_by_final": 0,
            "reference_congested_suspected": 14,
            "suspected_onsets_outside_reference": 1,
        },
    }
    # (delay median, delay max, lead median, lead max) in minutes
    TIMES = {
        "ks_test": (15.0, 30.0, 30.0, 31.9),
        "jitter_dispersion": (15.0, 150.0, 150.0, 150.0),
    }

    def _get(self, runs: dict, method: str) -> tuple[dict, list, list]:
        from jitterbug.io import DataLoader
        from jitterbug.streaming import replay_state_changes, score_state_changes

        if method not in runs:
            config = JitterbugConfig()
            config.jitter_analysis.method = method  # type: ignore[assignment]
            events, changes = replay_state_changes(DataLoader().load_from_file(RAW_CSV), config)
            summary = score_state_changes(events, changes, REFERENCE[method])
            runs[method] = (summary, events, changes)
        return runs[method]

    def test_golden(self, runs: dict, method: str) -> None:
        summary, _, _ = self._get(runs, method)
        for key, value in self.GOLDEN[method].items():
            assert summary[key] == value, key
        assert summary["reference_congested"] == 15
        delay_med, delay_max, lead_med, lead_max = self.TIMES[method]
        assert_allclose(summary["suspected_delay_min_median"], delay_med, atol=0.1)
        assert_allclose(summary["suspected_delay_min_max"], delay_max, atol=0.1)
        assert_allclose(summary["suspected_lead_min_median"], lead_med, atol=0.1)
        assert_allclose(summary["suspected_lead_min_max"], lead_max, atol=0.1)

    def test_events_are_those_of_the_plain_replay(self, runs: dict, method: str) -> None:
        from jitterbug.io import DataLoader
        from jitterbug.streaming import replay

        _, events, _ = self._get(runs, method)
        config = JitterbugConfig()
        config.jitter_analysis.method = method  # type: ignore[assignment]
        plain = replay(DataLoader().load_from_file(RAW_CSV), config)
        assert [e.to_dict() for e in events] == [e.to_dict() for e in plain]

    def test_every_change_ends_confirmed_by_a_final_verdict(self, runs: dict, method: str) -> None:
        """One change per flip of the verdict chain, all confirmed (agreement, not truth)."""
        _, events, changes = self._get(runs, method)
        last = {c.id: c for c in changes}
        assert all(c.status == "confirmed" for c in last.values())
        verdicts = [e for e in events if e.stage == "final"]
        if events[-1].stage == "provisional":
            verdicts.append(events[-1])  # the open period at the end of the data
        states = [False] + [bool(e.is_congested) for e in verdicts]
        assert len(last) == sum(a != b for a, b in zip(states, states[1:], strict=False))


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
@pytest.mark.parametrize("method", ["ks_test", "jitter_dispersion"])
class TestRevisionReplay:
    """``streaming.revise_change_points`` on the incremental back end (defaults otherwise).

    Against the default replay (``TestOnlineReplay``): the same change points, periods,
    recovered and spurious counts and no provisional flip; 13 instead of 8 reference
    boundaries within 5 min, 19 instead of 20 within 30 min (one revision moves a boundary
    from 15 to 60 min after the reference), and the same state changes, 6 of them revised.
    """

    GOLDEN = {
        "change_points": 33,
        "periods": 31,
        "congested": 15,
        "provisional_pairs": 31,
        "provisional_flips": 0,
        "revisions": 8,
        "revised_change_points": 7,
        "provisional_superseded_changed": 0,
        "recovered": 14,
        "spurious": 0,
        "boundaries_within_30min": 19,
        "boundaries_within_5min": 13,
        "reference_boundaries": 30,
    }
    SUPERSEDED = {"ks_test": 8, "jitter_dispersion": 7}
    STATE_CHANGES = {
        "ks_test": {"state_changes": 29, "state_changes_revised": 6, "suspected_confirmed": 14},
        "jitter_dispersion": {
            "state_changes": 29,
            "state_changes_revised": 6,
            "suspected_confirmed": 24,
        },
    }

    def _get(self, runs: dict, method: str) -> tuple[dict, dict]:
        from jitterbug.io import DataLoader
        from jitterbug.streaming import replay_state_changes, score, score_state_changes

        key = ("revise_change_points", method)
        if key not in runs:
            config = JitterbugConfig()
            config.jitter_analysis.method = method  # type: ignore[assignment]
            config.streaming.revise_change_points = True
            events, changes = replay_state_changes(DataLoader().load_from_file(RAW_CSV), config)
            runs[key] = (
                score(events, REFERENCE[method]),
                score_state_changes(events, changes, REFERENCE[method]),
            )
        return runs[key]

    def test_golden(self, runs: dict, method: str) -> None:
        summary, changes = self._get(runs, method)
        for key, value in self.GOLDEN.items():
            assert summary[key] == value, key
        assert summary["provisional_superseded"] == self.SUPERSEDED[method]
        for key, value in self.STATE_CHANGES[method].items():
            assert changes[key] == value, key
        assert changes["suspected_retracted"] == 0

    def test_revisions_and_placement(self, runs: dict, method: str) -> None:
        summary, _ = self._get(runs, method)
        # Shifts in minutes (later in time); lags after the first report.
        assert_allclose(summary["revision_shift_min_median"], 30.0, atol=0.1)
        assert_allclose(summary["revision_shift_min_max"], 45.0, atol=0.1)
        assert_allclose(summary["revision_lag_min_median"], 285.0, atol=0.1)
        assert_allclose(summary["revision_lag_min_max"], 960.0, atol=0.1)
        assert_allclose(summary["boundary_offset_min_mean"], 15.2, atol=0.05)
        # Delays are those of the first report, as without revisions.
        assert_allclose(summary["onset_delay_min_median"], 15.0, atol=0.1)
        assert_allclose(summary["return_delay_min_median"], 135.0, atol=0.1)


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("bayesian_changepoint_detection") is None,
    reason="bcp extra not installed",
)
class TestSlidingWindowReplay:
    """Sliding-window back end on the paper dataset: BCP + KS, 72 h window, rerun every 4 bins."""

    @pytest.fixture(scope="class")
    def events(self) -> list:
        from jitterbug.io import DataLoader
        from jitterbug.models import StreamingConfig
        from jitterbug.streaming import replay

        config = JitterbugConfig(streaming=StreamingConfig(backend="window", rerun_every_bins=4))
        config.change_point_detection.algorithm = "bcp"  # type: ignore[assignment]
        config.jitter_analysis.method = "ks_test"  # type: ignore[assignment]
        return replay(DataLoader().load_from_file(RAW_CSV), config)

    @pytest.fixture(scope="class")
    def summary(self, events: list) -> dict:
        from jitterbug.streaming import score

        return score(events, REFERENCE["ks_test"])

    def test_golden(self, summary: dict) -> None:
        # With the raw detector input of 2.6 and earlier: 32, 30, 15, 30 and 1.
        assert summary["change_points"] == 39
        # 36 periods and pairs up to 2.8, when a period the detector split was not judged.
        assert summary["periods"] == 37
        assert summary["congested"] == 15
        assert summary["provisional_pairs"] == 37
        assert summary["provisional_flips"] == 3

    def test_agrees_with_paper(self, summary: dict) -> None:
        assert summary["recovered"] >= 14
        # The hour before the episode of December 3, as in the offline run
        # (`TestBayesianKSTest.test_agrees_with_paper`).
        assert summary["spurious"] == 1
        # 30 of 30 with the raw input. The two missing are the ends of the episodes of
        # December 6 (the reference ends it at 17:30; here it is one period until 19:00, with
        # the raw input it was split at 17:15) and December 8 (20:00 for 19:30).
        assert summary["boundaries_within_30min"] == 28

    def test_detection_delays_are_bounded_by_the_cadence(self, summary: dict) -> None:
        # Reruns every 4 bins (1 h) and two stable runs: 2 h median delays. With the raw
        # input the returns were slower: 225, 180 and 360 min for the last three.
        assert_allclose(summary["onset_delay_min_median"], 120.0, atol=0.1)
        assert_allclose(summary["onset_delay_min_max"], 135.0, atol=0.1)
        assert_allclose(summary["return_delay_min_median"], 120.0, atol=0.1)
        assert_allclose(summary["return_delay_min_max"], 150.0, atol=0.1)

    def test_events_are_consistent(self, events: list) -> None:
        """Change points in time order; finals a contiguous chain over emitted change points."""
        cps = [e.start_epoch for e in events if e.kind == "change_point"]
        assert cps == sorted(cps) and len(cps) == len(set(cps))
        finals = [e for e in events if e.stage == "final"]
        for earlier, later in zip(finals, finals[1:], strict=False):
            assert earlier.end_epoch == later.start_epoch
        assert all(e.start_epoch in cps and e.end_epoch in cps for e in finals)
        assert all(e.n_curr > 0 and e.n_prev > 0 for e in finals)

    def test_final_verdicts_are_not_late(self, events: list) -> None:
        """Every final verdict within 4 h of the end of its period (#107).

        Up to 2.8, 18 of the 36 came more than 6 h late, up to 58 h: the chain waited for
        a detector period that ended at an emitted change point, and the detector had split
        three boundaries in two change points two bins apart.
        """
        finals = [e for e in events if e.stage == "final"]
        assert max(e.delay for e in finals) <= 4 * 3600

    def test_dispersion_final_verdicts_are_not_late(self) -> None:
        """The same bound with jitter dispersion (17 of 36 later than 6 h up to 2.8)."""
        from jitterbug.io import DataLoader
        from jitterbug.models import StreamingConfig
        from jitterbug.streaming import replay

        config = JitterbugConfig(streaming=StreamingConfig(backend="window", rerun_every_bins=4))
        config.change_point_detection.algorithm = "bcp"  # type: ignore[assignment]
        config.jitter_analysis.method = "jitter_dispersion"  # type: ignore[assignment]
        events = replay(DataLoader().load_from_file(RAW_CSV), config)
        finals = [e for e in events if e.stage == "final"]
        assert len(finals) == 36
        assert sum(e.is_congested for e in finals) == 15
        assert max(e.delay for e in finals) <= 4 * 3600


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="clustering extra not installed"
)
@pytest.mark.parametrize(
    ("algorithm", "min_recovered"),
    [("gmm", 15), ("kmeans", 14), ("kmeans_silhouette", 14)],
)
def test_clustering_mode_agrees_with_paper(algorithm: str, min_recovered: int) -> None:
    """
    Non-sequential mode (default smoothing of two intervals), compared with the KS-test
    reference. The two periods counted as spurious are at the two ends of the data, where
    the minimum RTT is elevated but the sequential reference has no verdict (its first
    period has no predecessor, its last no closing change point). The bound keeps other
    spurious detections from appearing.
    """
    config = JitterbugConfig(analysis_mode="clustering")
    config.clustering.algorithm = algorithm  # type: ignore[assignment]
    results = JitterbugAnalyzer(config).analyze_from_file(RAW_CSV)

    assert len(results.inferences) == 31
    assert len(_congested(results)) == 16
    recovered, total, spurious = _agreement(results, "ks_test")
    assert total == 15
    assert recovered >= min_recovered
    assert spurious <= 2


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="clustering extra not installed"
)
def test_clustering_ks_statistic_separates_congested_clusters() -> None:
    """
    Every cluster has p < 1e-49 against the baseline, so the p-value cannot tell them
    apart; the KS statistic can. The default ``min_ks_statistic`` (0.1) sits between the
    cluster at the baseline's latency and the congested ones.
    """
    config = JitterbugConfig(analysis_mode="clustering")
    results = JitterbugAnalyzer(config).analyze_from_file(RAW_CSV)
    clusters = results.metadata["clustering"]["clusters"][1:]
    minimum = config.clustering.min_ks_statistic

    assert all(c["p_value"] < 1e-49 for c in clusters)
    same_latency = [c for c in clusters if c["latency_jump"] < 0.1]
    assert same_latency and all(c["ks_statistic"] < minimum for c in same_latency)
    assert all(c["ks_statistic"] > 2 * minimum for c in clusters if c["is_congested"])


@pytest.mark.slow
@needs_rust_backend
class TestRustBackend:
    """`bcp_backend: rust` against the default on the paper dataset: the same results."""

    @staticmethod
    def config(bcp_backend: str) -> JitterbugConfig:
        config = JitterbugConfig()
        config.change_point_detection.algorithm = "bcp"  # type: ignore[assignment]
        config.change_point_detection.bcp_backend = bcp_backend  # type: ignore[assignment]
        config.jitter_analysis.method = "ks_test"  # type: ignore[assignment]
        return config

    def test_batch_results_are_those_of_torch(self) -> None:
        change_points, results = {}, {}
        for backend in ("torch", "rust"):
            analyzer = JitterbugAnalyzer(self.config(backend))
            results[backend] = analyzer.analyze_from_file(RAW_CSV).model_dump()
            results[backend]["metadata"].pop("config")
            change_points[backend] = analyzer.change_points
        assert len(results["rust"]["inferences"]) == 35
        assert results["rust"] == results["torch"]
        assert [cp.epoch for cp in change_points["rust"]] == [
            cp.epoch for cp in change_points["torch"]
        ]
        assert_allclose(
            [cp.confidence for cp in change_points["rust"]],
            [cp.confidence for cp in change_points["torch"]],
            rtol=0,
            atol=1e-9,
        )

    def test_online_events_are_those_of_torch(self) -> None:
        dataset = DataLoader().load_from_file(RAW_CSV)
        events = {
            backend: [event.to_dict() for event in replay(dataset, self.config(backend))]
            for backend in ("torch", "rust")
        }
        probabilities = {
            backend: [event.pop("detector_probability") for event in events[backend]]
            for backend in events
        }
        assert sum(event["kind"] == "change_point" for event in events["rust"]) == 33
        assert events["rust"] == events["torch"]
        # The torch posterior is float32.
        assert_allclose(
            [p for p in probabilities["rust"] if p is not None],
            [p for p in probabilities["torch"] if p is not None],
            rtol=0,
            atol=1e-4,
        )
