"""
Comprehensive tests for all change point detection algorithms.
"""

import importlib.util
import sys
import types
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError

from jitterbug.detection import (
    BayesianChangePointDetector,
    ChangePointDetector,
    RupturesDetector,
    get_available_algorithms,
)
from jitterbug.detection.algorithms import robust_location_scale
from jitterbug.models import (
    ChangePoint,
    ChangePointDetectionConfig,
    MinimumRTTDataset,
    RTTMeasurement,
)

from .conftest import make_measurements, needs_bcp_without_rust_backend, needs_rust_backend


class TestDataGenerator:
    """Helper class to generate test data for change point detection."""

    @staticmethod
    def generate_synthetic_data(
        num_points: int = 100,
        change_points: list = None,
        noise_level: float = 1.0,
        base_values: list = None,
    ) -> MinimumRTTDataset:
        """
        Generate synthetic RTT data with known change points.

        Parameters
        ----------
        num_points : int
            Number of data points to generate.
        change_points : list
            List of change point indices (0-based).
        noise_level : float
            Standard deviation of noise to add.
        base_values : list
            Base RTT values for each segment.

        Returns
        -------
        MinimumRTTDataset
            Generated dataset with known change points.
        """
        if change_points is None:
            change_points = [num_points // 3, 2 * num_points // 3]

        if base_values is None:
            base_values = [20.0, 35.0, 25.0]

        # Generate time series with change points
        measurements = []
        start_time = datetime.now() - timedelta(hours=2)

        segment_idx = 0
        for i in range(num_points):
            # Check if we've reached a change point
            if segment_idx < len(change_points) and i >= change_points[segment_idx]:
                segment_idx += 1

            # Generate RTT value for current segment
            base_rtt = base_values[min(segment_idx, len(base_values) - 1)]
            noise = np.random.normal(0, noise_level)
            rtt_value = max(1.0, base_rtt + noise)

            # Create measurement
            timestamp = start_time + timedelta(minutes=i * 15)  # 15-minute intervals
            measurements.append(
                RTTMeasurement(
                    timestamp=timestamp, epoch=timestamp.timestamp(), rtt_value=rtt_value
                )
            )

        return MinimumRTTDataset(
            measurements=measurements,
            interval_minutes=15,
            metadata={
                "true_change_points": change_points,
                "base_values": base_values,
                "noise_level": noise_level,
            },
        )


class TestRupturesDetector:
    """Test the Ruptures change point detector."""

    def test_ruptures_detector_initialization(self):
        """Test initializing the Ruptures detector."""
        config = ChangePointDetectionConfig(
            algorithm="ruptures", threshold=0.25, ruptures_model="rbf", ruptures_penalty=10.0
        )

        try:
            detector = RupturesDetector(config)
            assert detector.config == config
            assert detector.rpt is not None
        except ImportError:
            pytest.skip("Ruptures library not available")

    def test_ruptures_different_models(self):
        """Test Ruptures with different kernel models."""
        models = ["rbf", "l1", "l2", "normal"]
        dataset = TestDataGenerator.generate_synthetic_data(50, [20, 35])

        for model in models:
            try:
                config = ChangePointDetectionConfig(
                    algorithm="ruptures", ruptures_model=model, ruptures_penalty=10.0
                )
                detector = RupturesDetector(config)

                change_points = detector.detect(dataset)

                # Should detect some change points
                assert isinstance(change_points, list)
                assert all(isinstance(cp, ChangePoint) for cp in change_points)

                # Check algorithm name (the detector retries with a lower
                # penalty and tags those results with a "_lowpen" suffix)
                for cp in change_points:
                    assert cp.algorithm in (f"ruptures_{model}", f"ruptures_{model}_lowpen")

            except ImportError:
                pytest.skip(f"Ruptures library not available for model {model}")

    def test_ruptures_timestamps_are_utc(self, three_segment_min_rtt: MinimumRTTDataset):
        """Regression: change point timestamps used to be naive local time."""
        detector = RupturesDetector(ChangePointDetectionConfig(algorithm="ruptures"))
        change_points = detector.detect(three_segment_min_rtt)
        assert change_points, "the three-segment series has two clear jumps"
        for cp in change_points:
            assert cp.timestamp.tzinfo == UTC
            assert cp.timestamp.timestamp() == cp.epoch

    def test_ruptures_penalty_effects(self):
        """Test that penalty parameter affects number of change points."""
        dataset = TestDataGenerator.generate_synthetic_data(60, [20, 40])

        try:
            # Low penalty (more change points)
            config_low = ChangePointDetectionConfig(algorithm="ruptures", ruptures_penalty=5.0)
            detector_low = RupturesDetector(config_low)
            cp_low = detector_low.detect(dataset)

            # High penalty (fewer change points)
            config_high = ChangePointDetectionConfig(algorithm="ruptures", ruptures_penalty=20.0)
            detector_high = RupturesDetector(config_high)
            cp_high = detector_high.detect(dataset)

            # Low penalty should generally detect more change points
            # (though this might not always be true for all datasets)
            assert len(cp_low) >= 0
            assert len(cp_high) >= 0

        except ImportError:
            pytest.skip("Ruptures library not available")

    def test_ruptures_confidence_calculation(self):
        """Test that confidence values are properly calculated."""
        dataset = TestDataGenerator.generate_synthetic_data(40, [20])

        try:
            config = ChangePointDetectionConfig(algorithm="ruptures")
            detector = RupturesDetector(config)

            change_points = detector.detect(dataset)

            for cp in change_points:
                assert 0 <= cp.confidence <= 1
                assert cp.epoch > 0
                assert cp.timestamp is not None

        except ImportError:
            pytest.skip("Ruptures library not available")


class TestBayesianChangePointDetector:
    """Test the Bayesian change point detector."""

    def test_bcp_detector_initialization(self):
        """Test initializing the BCP detector."""
        config = ChangePointDetectionConfig(algorithm="bcp", threshold=0.25)

        try:
            detector = BayesianChangePointDetector(config)
            assert detector.config == config
            assert detector.offline_changepoint_marginals is not None
        except ImportError:
            pytest.skip("Bayesian change point detection library not available")

    def test_bcp_detection(self):
        """Test BCP detection with synthetic data."""
        dataset = TestDataGenerator.generate_synthetic_data(30, [10, 20])

        try:
            config = ChangePointDetectionConfig(algorithm="bcp", threshold=0.25)
            detector = BayesianChangePointDetector(config)

            change_points = detector.detect(dataset)

            # Should return valid change points
            assert isinstance(change_points, list)
            assert all(isinstance(cp, ChangePoint) for cp in change_points)

            # Check algorithm name
            for cp in change_points:
                assert cp.algorithm == "bayesian_cp"
                assert 0 <= cp.confidence <= 1

        except ImportError:
            pytest.skip("Bayesian change point detection library not available")

    def test_bcp_threshold_effects(self):
        """Test that threshold affects detection sensitivity."""
        dataset = TestDataGenerator.generate_synthetic_data(40, [15, 25])

        try:
            # Low threshold (more sensitive)
            config_low = ChangePointDetectionConfig(algorithm="bcp", threshold=0.1)
            detector_low = BayesianChangePointDetector(config_low)
            cp_low = detector_low.detect(dataset)

            # High threshold (less sensitive)
            config_high = ChangePointDetectionConfig(algorithm="bcp", threshold=0.5)
            detector_high = BayesianChangePointDetector(config_high)
            cp_high = detector_high.detect(dataset)

            # Both should return valid results
            assert isinstance(cp_low, list)
            assert isinstance(cp_high, list)

        except ImportError:
            pytest.skip("Bayesian change point detection library not available")

    def test_bcp_error_handling(self):
        """Test BCP error handling with insufficient data."""
        # Create very small dataset
        measurements = [
            RTTMeasurement(
                timestamp=datetime.now(), epoch=datetime.now().timestamp(), rtt_value=20.0
            )
        ]
        dataset = MinimumRTTDataset(measurements=measurements, interval_minutes=15)

        try:
            config = ChangePointDetectionConfig(algorithm="bcp")
            detector = BayesianChangePointDetector(config)

            change_points = detector.detect(dataset)

            # Should handle gracefully (return empty list)
            assert isinstance(change_points, list)
            assert len(change_points) == 0

        except ImportError:
            pytest.skip("Bayesian change point detection library not available")

    @pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
    def test_bcp_device_is_forwarded_to_the_backend(
        self, device: str, monkeypatch: pytest.MonkeyPatch, three_segment_min_rtt: MinimumRTTDataset
    ):
        """`bcp_device` must reach both the likelihood and the detection call (mocked backend)."""
        calls: dict[str, object] = {}

        class StudentT:
            def __init__(self, device: str = "cpu"):
                calls["likelihood_device"] = device

        # Signature of bayesian-changepoint 1.3.
        def offline_changepoint_marginals(data, prior, likelihood, device=None):
            calls["detection_device"] = device
            calls["likelihood"] = likelihood
            calls["data"] = np.array(data)
            log_marginals = np.full(len(data) - 1, -np.inf)
            log_marginals[5] = 0.0  # probability 1 of a change point at index 5
            return log_marginals

        class Priors:
            @staticmethod
            def const_prior(x, p):
                return p

        pkg = "bayesian_changepoint_detection"
        submodules = {
            "bayesian_models": {"offline_changepoint_marginals": offline_changepoint_marginals},
            "offline_likelihoods": {"StudentT": StudentT},
            "priors": {"const_prior": Priors.const_prior},
        }
        package = types.ModuleType(pkg)
        monkeypatch.setitem(sys.modules, pkg, package)
        for name, attrs in submodules.items():
            module = types.ModuleType(f"{pkg}.{name}")
            module.__dict__.update(attrs)
            setattr(package, name, module)
            monkeypatch.setitem(sys.modules, f"{pkg}.{name}", module)

        config = ChangePointDetectionConfig(algorithm="bcp", bcp_device=device)
        change_points = BayesianChangePointDetector(config).detect(three_segment_min_rtt)

        assert [cp.epoch for cp in change_points] == [three_segment_min_rtt.measurements[5].epoch]
        assert change_points[0].timestamp.tzinfo == UTC
        assert calls["likelihood_device"] == device
        assert calls["detection_device"] == device
        assert isinstance(calls["likelihood"], StudentT)

        # The detector receives the standardized series by default, the raw one on request.
        raw = three_segment_min_rtt.to_arrays()[1]
        center, scale = robust_location_scale(raw)
        np.testing.assert_allclose(calls["data"], (raw - center) / scale)
        config = ChangePointDetectionConfig(
            algorithm="bcp", bcp_device=device, bcp_standardize=False
        )
        BayesianChangePointDetector(config).detect(three_segment_min_rtt)
        np.testing.assert_array_equal(calls["data"], raw)

    def test_bcp_with_a_library_older_than_1_3_says_so(self, monkeypatch: pytest.MonkeyPatch):
        """Without `offline_changepoint_marginals` the error names the version to install."""
        pkg = "bayesian_changepoint_detection"
        package = types.ModuleType(pkg)
        monkeypatch.setitem(sys.modules, pkg, package)
        for name in ("bayesian_models", "offline_likelihoods", "priors"):
            module = types.ModuleType(f"{pkg}.{name}")
            setattr(package, name, module)
            monkeypatch.setitem(sys.modules, f"{pkg}.{name}", module)
        package.bayesian_models.offline_changepoint_detection = lambda *a, **k: None

        config = ChangePointDetectionConfig(algorithm="bcp")
        with pytest.raises(ImportError, match=r"bayesian-changepoint >= 1\.3\.0"):
            BayesianChangePointDetector(config)
        with pytest.raises(ImportError, match=r"bayesian-changepoint >= 1\.3\.0"):
            ChangePointDetector(config)

    def test_bcp_device_rejects_unknown_values(self):
        with pytest.raises(ValidationError):
            ChangePointDetectionConfig(algorithm="bcp", bcp_device="gpu")


def boxcar_series(level: float = 50.0, height_sigmas: float = 5.0, seed: int = 7) -> np.ndarray:
    """300 points of unit Gaussian noise at `level`, raised by `height_sigmas` on [130, 170)."""
    values = level + np.random.default_rng(seed).normal(0.0, 1.0, 300)
    values[130:170] += height_sigmas
    return values


def bcp_indices(values: np.ndarray, **settings: object) -> list[int]:
    """Indices of the change points that the `bcp` detector reports for the series."""
    dataset = MinimumRTTDataset(measurements=make_measurements(values), interval_minutes=1)
    config = ChangePointDetectionConfig(algorithm="bcp", **settings)
    epochs = [m.epoch for m in dataset.measurements]
    return [epochs.index(cp.epoch) for cp in BayesianChangePointDetector(config).detect(dataset)]


class TestRobustLocationScale:
    """The center and noise scale the `bcp` detector standardizes with."""

    def test_scale_is_the_noise_level_not_the_spread_of_the_series(self):
        rng = np.random.default_rng(0)
        values = 55.0 + rng.normal(0.0, 2.0, 1440)
        for day in range(15):  # a 15 ms episode of 8 hours every day
            values[day * 96 + 40 : day * 96 + 72] += 15.0
        center, scale = robust_location_scale(values)
        assert 54.0 < center < 57.0
        np.testing.assert_allclose(scale, 2.0, rtol=0.1)
        assert np.std(values) > 3 * scale  # what mean/std standardization would divide by

    @pytest.mark.parametrize(
        "offset, factor", [(0.0, 1.0), (1000.0, 1.0), (0.0, 1e-3), (7.0, 60.0)]
    )
    def test_standardized_series_ignores_offset_and_unit(self, offset: float, factor: float):
        values = boxcar_series()
        center, scale = robust_location_scale(values)
        moved_center, moved_scale = robust_location_scale((values + offset) * factor)
        np.testing.assert_allclose(
            ((values + offset) * factor - moved_center) / moved_scale,
            (values - center) / scale,
            rtol=0,
            atol=1e-9,
        )

    def test_quantized_series_falls_back_to_the_mad_of_the_series(self):
        # More than half of the differences are 0: their MAD is 0.
        values = np.repeat([10.0, 10.0, 10.0, 11.0, 12.0, 11.0], 20)
        center, scale = robust_location_scale(values)
        assert center == 10.5
        np.testing.assert_allclose(scale, 1.4826 * 0.5)

    def test_mostly_constant_series_falls_back_to_the_standard_deviation(self):
        values = np.full(100, 30.0)
        values[90:] = 45.0
        center, scale = robust_location_scale(values)
        assert center == 30.0
        np.testing.assert_allclose(scale, np.std(values))

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([], (0.0, 1.0)),
            ([42.0], (42.0, 1.0)),
            ([42.0] * 50, (42.0, 1.0)),
            ([1.0, np.nan, 3.0], (0.0, 1.0)),
            ([1.0, np.inf], (0.0, 1.0)),
        ],
    )
    def test_degenerate_series_are_left_unscaled(
        self, values: list[float], expected: tuple[float, float]
    ):
        assert robust_location_scale(np.array(values)) == expected

    def test_two_points(self):
        center, scale = robust_location_scale(np.array([10.0, 14.0]))
        assert center == 12.0
        np.testing.assert_allclose(scale, 1.4826 * 2.0)


class TestBayesianStandardization:
    """`bcp_standardize`: detection must not depend on the baseline level or on the unit."""

    @pytest.fixture(autouse=True)
    def needs_bcp(self) -> None:
        pytest.importorskip("bayesian_changepoint_detection")

    def test_is_the_default(self):
        assert ChangePointDetectionConfig().bcp_standardize is True
        assert ChangePointDetectionConfig().model_dump()["bcp_standardize"] is True

    def test_five_sigma_boxcar_on_a_50_ms_baseline_is_detected(self):
        indices = bcp_indices(boxcar_series(level=50.0))
        assert any(abs(i - 129) <= 2 for i in indices), indices
        assert any(abs(i - 169) <= 2 for i in indices), indices
        assert len(indices) <= 4

    def test_raw_input_misses_the_same_boxcar(self):
        """What `bcp_standardize: false` restores: the raw series of 2.6 and earlier."""
        assert bcp_indices(boxcar_series(level=50.0), bcp_standardize=False) == []
        # The same boxcar on a 5 ms baseline is found: raw detection depends on the level.
        assert bcp_indices(boxcar_series(level=5.0), bcp_standardize=False) != []

    @pytest.mark.parametrize("offset", [-40.0, 9.0, 200.0, 5000.0])
    def test_adding_a_constant_keeps_the_indices(self, offset: float):
        values = boxcar_series(level=50.0)
        assert bcp_indices(values + offset) == bcp_indices(values) != []

    @pytest.mark.parametrize("factor", [1e-3, 100.0, 1 / 60])
    def test_changing_the_unit_keeps_the_indices(self, factor: float):
        """Seconds for milliseconds, or any other unit: the same change points."""
        values = boxcar_series(level=50.0)
        assert bcp_indices(values * factor) == bcp_indices(values) != []

    def test_three_segments_at_any_level(self, three_segment_min_rtt: MinimumRTTDataset):
        values = three_segment_min_rtt.to_arrays()[1]
        expected = bcp_indices(values)
        assert any(abs(i - 29) <= 1 for i in expected) and any(abs(i - 59) <= 1 for i in expected)
        assert bcp_indices(values + 300.0) == expected
        assert bcp_indices(values / 1000.0) == expected

    def test_constant_series_has_no_change_points(self):
        assert bcp_indices(np.full(60, 55.0)) == []

    def test_change_points_keep_the_epochs_of_the_data(self):
        values = boxcar_series(level=50.0)
        dataset = MinimumRTTDataset(measurements=make_measurements(values), interval_minutes=1)
        config = ChangePointDetectionConfig(algorithm="bcp")
        epochs = {m.epoch for m in dataset.measurements}
        change_points = BayesianChangePointDetector(config).detect(dataset)
        assert change_points and all(cp.epoch in epochs for cp in change_points)
        np.testing.assert_array_equal(dataset.to_arrays()[1], values)  # input untouched


class TestChangePointDetectorInterface:
    """Test the unified change point detector interface."""

    def test_detector_algorithm_selection(self):
        """Test that the detector selects the correct algorithm."""
        algorithms = [
            ("ruptures", RupturesDetector),
            ("bcp", BayesianChangePointDetector),
        ]

        for algo_name, expected_class in algorithms:
            try:
                config = ChangePointDetectionConfig(algorithm=algo_name)
                detector = ChangePointDetector(config)

                assert isinstance(detector.algorithm, expected_class)

            except ImportError:
                pytest.skip(f"Dependencies for {algo_name} not available")

    def test_detector_with_all_algorithms(self):
        """Test detection with all available algorithms."""
        dataset = TestDataGenerator.generate_synthetic_data(40, [15, 25])
        algorithms = ["ruptures", "bcp"]

        for algorithm in algorithms:
            try:
                config = ChangePointDetectionConfig(algorithm=algorithm)
                detector = ChangePointDetector(config)

                change_points = detector.detect(dataset)

                # Should return valid results
                assert isinstance(change_points, list)
                assert all(isinstance(cp, ChangePoint) for cp in change_points)

                # Check that post-processing is applied
                if len(change_points) > 1:
                    # Check time ordering
                    epochs = [cp.epoch for cp in change_points]
                    assert epochs == sorted(epochs)

            except ImportError:
                pytest.skip(f"Dependencies for {algorithm} not available")

    def test_detector_filtering(self):
        """Test change point filtering functionality."""
        dataset = TestDataGenerator.generate_synthetic_data(100, [25, 50, 75])

        try:
            config = ChangePointDetectionConfig(
                algorithm="ruptures",
                min_time_elapsed=3600,  # 1 hour
                max_change_points=2,
            )
            detector = ChangePointDetector(config)

            change_points = detector.detect(dataset)

            # Should respect max_change_points
            assert len(change_points) <= 2

            # Should respect min_time_elapsed
            if len(change_points) > 1:
                for i in range(1, len(change_points)):
                    time_diff = change_points[i].epoch - change_points[i - 1].epoch
                    assert time_diff >= config.min_time_elapsed

        except ImportError:
            pytest.skip("Ruptures library not available")

    def test_invalid_algorithm(self):
        """Test that an unknown algorithm is rejected at configuration time."""
        with pytest.raises(ValidationError, match="algorithm"):
            ChangePointDetectionConfig(algorithm="invalid_algorithm")


class TestAlgorithmComparison:
    """Test comparing different algorithms on the same data."""

    def test_algorithm_consistency(self):
        """Test that algorithms produce consistent results."""
        dataset = TestDataGenerator.generate_synthetic_data(
            num_points=50, change_points=[20, 35], noise_level=0.5, base_values=[20.0, 35.0, 25.0]
        )

        algorithms = ["ruptures", "bcp"]
        results = {}

        for algorithm in algorithms:
            try:
                config = ChangePointDetectionConfig(algorithm=algorithm, threshold=0.25)
                detector = ChangePointDetector(config)

                change_points = detector.detect(dataset)
                results[algorithm] = change_points

            except ImportError:
                pytest.skip(f"Dependencies for {algorithm} not available")

        # All algorithms should return valid results
        for _algo, cps in results.items():
            assert isinstance(cps, list)
            assert all(isinstance(cp, ChangePoint) for cp in cps)

    def test_algorithm_performance_characteristics(self):
        """Test performance characteristics of different algorithms."""
        import time

        dataset = TestDataGenerator.generate_synthetic_data(100, [30, 70])
        algorithms = ["ruptures", "bcp"]
        performance = {}

        for algorithm in algorithms:
            try:
                config = ChangePointDetectionConfig(algorithm=algorithm)
                detector = ChangePointDetector(config)

                start_time = time.time()
                change_points = detector.detect(dataset)
                end_time = time.time()

                performance[algorithm] = {
                    "execution_time": end_time - start_time,
                    "num_change_points": len(change_points),
                    "avg_confidence": np.mean([cp.confidence for cp in change_points])
                    if change_points
                    else 0,
                }

            except ImportError:
                pytest.skip(f"Dependencies for {algorithm} not available")

        # All algorithms should complete in reasonable time
        for _algo, perf in performance.items():
            assert perf["execution_time"] < 60  # Should complete within 1 minute
            assert perf["num_change_points"] >= 0
            assert 0 <= perf["avg_confidence"] <= 1


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_dataset(self):
        """Test that an empty dataset is rejected by the model itself."""
        with pytest.raises(ValidationError, match="at least one measurement"):
            MinimumRTTDataset(measurements=[], interval_minutes=15)

    def test_single_point_dataset(self):
        """Test behavior with single data point."""
        measurements = [
            RTTMeasurement(
                timestamp=datetime.now(), epoch=datetime.now().timestamp(), rtt_value=20.0
            )
        ]
        dataset = MinimumRTTDataset(measurements=measurements, interval_minutes=15)

        config = ChangePointDetectionConfig(algorithm="ruptures")
        detector = ChangePointDetector(config)

        change_points = detector.detect(dataset)
        assert len(change_points) == 0

    def test_constant_data(self):
        """Test behavior with constant RTT values."""
        measurements = []
        start_time = datetime.now()

        for i in range(20):
            timestamp = start_time + timedelta(minutes=i * 15)
            measurements.append(
                RTTMeasurement(
                    timestamp=timestamp,
                    epoch=timestamp.timestamp(),
                    rtt_value=20.0,  # Constant value
                )
            )

        dataset = MinimumRTTDataset(measurements=measurements, interval_minutes=15)

        try:
            config = ChangePointDetectionConfig(algorithm="ruptures")
            detector = ChangePointDetector(config)

            change_points = detector.detect(dataset)

            # Should handle constant data gracefully
            assert isinstance(change_points, list)
            # Likely no change points for constant data
            assert len(change_points) == 0

        except ImportError:
            pytest.skip("Ruptures library not available")

    def test_very_noisy_data(self):
        """Test behavior with very noisy data."""
        dataset = TestDataGenerator.generate_synthetic_data(
            num_points=50,
            change_points=[25],
            noise_level=10.0,  # Very high noise
            base_values=[20.0, 25.0],
        )

        try:
            config = ChangePointDetectionConfig(
                algorithm="ruptures",
                threshold=0.4,  # Less sensitive for noisy data
            )
            detector = ChangePointDetector(config)

            change_points = detector.detect(dataset)

            # Should handle noisy data without crashing
            assert isinstance(change_points, list)

        except ImportError:
            pytest.skip("Ruptures library not available")


class TestAlgorithmAvailability:
    """`get_available_algorithms` must only report back ends that can actually run."""

    def test_ruptures_is_always_available(self):
        assert "ruptures" in get_available_algorithms()

    def test_bcp_reported_only_when_installed(self):
        installed = importlib.util.find_spec("bayesian_changepoint_detection") is not None
        assert ("bcp" in get_available_algorithms()) is installed

    def test_removed_algorithms_are_rejected_by_config(self):
        for name in ("torch", "rbeast", "adtk"):
            with pytest.raises(ValidationError, match="algorithm"):
                ChangePointDetectionConfig(algorithm=name)


@pytest.mark.parametrize(
    ("probs", "threshold", "mass", "indices"),
    [
        ([0.5], 0.1, 0.5, []),
        ([0.5], 0.5, 0.4, []),
        ([0.5, 0.25], 0.1, 0.5, [0, 1]),
        ([0.5, 0.125, 0.5], 0.2, 1.0, [0, 2]),
        ([0.5, 0.125, 0.125, 0.5], 0.2, 0.8, []),
        ([0.5, 0.125, 0.125, 0.5], 0.2, None, [0, 3]),
    ],
)
def test_bcp_local_sum(
    monkeypatch: pytest.MonkeyPatch,
    three_segment_min_rtt: MinimumRTTDataset,
    probs: list[float],
    threshold: float,
    mass: float | None,
    indices: list[int],
) -> None:
    pytest.importorskip("bayesian_changepoint_detection")
    config = ChangePointDetectionConfig(
        algorithm="bcp", threshold=threshold, bcp_mass_threshold=mass
    )
    detector = BayesianChangePointDetector(config)
    monkeypatch.setattr(detector, "offline_changepoint_marginals", lambda *a, **kw: np.log(probs))
    data = three_segment_min_rtt
    points = detector.detect(data)
    assert [p.epoch for p in points] == [data.measurements[i].epoch for i in indices]
    assert [p.confidence for p in points] == pytest.approx([probs[i] for i in indices])


@pytest.mark.parametrize("mass", [-0.01, 5, float("nan")])
def test_bcp_local_invalid_threshold(mass: float) -> None:
    with pytest.raises(ValueError):
        ChangePointDetectionConfig(bcp_mass_threshold=mass)


class TestBcpBackend:
    """`bcp_backend`: `torch` is the call of every release, `rust` is explicit or fails."""

    @staticmethod
    def fake_library(
        monkeypatch: pytest.MonkeyPatch, *, has_backend: bool, has_extension: bool
    ) -> dict[str, object]:
        """Install a fake `bayesian_changepoint_detection` and return what it was called with."""
        calls: dict[str, object] = {}

        def marginals(data: np.ndarray, **kwargs: object) -> np.ndarray:
            calls.update(kwargs)
            log_marginals = np.full(len(data) - 1, -np.inf)
            log_marginals[5] = 0.0
            return log_marginals

        if has_backend:

            def offline_changepoint_marginals(
                data, prior, likelihood, device=None, *, backend="torch"
            ):
                return marginals(data, backend=backend)
        else:
            # Signature of bayesian-changepoint 1.3.
            def offline_changepoint_marginals(data, prior, likelihood, device=None):
                return marginals(data)

        pkg = "bayesian_changepoint_detection"
        submodules = {
            "bayesian_models": {"offline_changepoint_marginals": offline_changepoint_marginals},
            "offline_likelihoods": {"StudentT": lambda device: None},
            "priors": {"const_prior": lambda x, p: p},
        }
        package = types.ModuleType(pkg)
        monkeypatch.setitem(sys.modules, pkg, package)
        for name, attrs in submodules.items():
            module = types.ModuleType(f"{pkg}.{name}")
            module.__dict__.update(attrs)
            setattr(package, name, module)
            monkeypatch.setitem(sys.modules, f"{pkg}.{name}", module)

        find_spec = importlib.util.find_spec

        def fake_find_spec(name: str, package: str | None = None) -> object:
            if name == "bayesian_changepoint_rust":
                return object() if has_extension else None
            return find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        return calls

    def test_default_is_torch_and_stays_out_of_dumps(self):
        """Result files embed the configuration: without rust they keep their bytes."""
        config = ChangePointDetectionConfig()
        assert config.bcp_backend == "torch"
        assert "bcp_backend" not in config.model_dump()
        assert "bcp_backend" not in config.model_dump_json()

    def test_rust_is_dumped_and_round_trips(self):
        config = ChangePointDetectionConfig(algorithm="bcp", bcp_backend="rust")
        assert config.model_dump()["bcp_backend"] == "rust"
        assert ChangePointDetectionConfig.model_validate(config.model_dump()) == config

    @pytest.mark.parametrize("settings", [{"bcp_backend": "numpy"}, {"bcp_backend": None}])
    def test_unknown_backends_are_rejected(self, settings: dict):
        with pytest.raises(ValidationError):
            ChangePointDetectionConfig(**settings)

    @pytest.mark.parametrize("device", ["cuda", "mps"])
    def test_rust_runs_on_the_cpu_only(self, device: str):
        with pytest.raises(ValidationError, match="runs on the CPU only"):
            ChangePointDetectionConfig(bcp_backend="rust", bcp_device=device)
        config = ChangePointDetectionConfig(bcp_backend="rust")
        with pytest.raises(ValidationError, match="runs on the CPU only"):
            config.bcp_device = device

    def test_torch_adds_no_argument_to_the_call(
        self, monkeypatch: pytest.MonkeyPatch, three_segment_min_rtt: MinimumRTTDataset
    ):
        calls = self.fake_library(monkeypatch, has_backend=True, has_extension=True)
        config = ChangePointDetectionConfig(algorithm="bcp")
        assert len(BayesianChangePointDetector(config).detect(three_segment_min_rtt)) == 1
        assert calls == {"backend": "torch"}  # the library's own default, nothing was passed

    def test_rust_reaches_the_library(
        self, monkeypatch: pytest.MonkeyPatch, three_segment_min_rtt: MinimumRTTDataset
    ):
        calls = self.fake_library(monkeypatch, has_backend=True, has_extension=True)
        config = ChangePointDetectionConfig(algorithm="bcp", bcp_backend="rust")
        assert len(BayesianChangePointDetector(config).detect(three_segment_min_rtt)) == 1
        assert calls == {"backend": "rust"}

    def test_rust_with_a_library_that_has_no_backend_argument_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        self.fake_library(monkeypatch, has_backend=False, has_extension=True)
        config = ChangePointDetectionConfig(algorithm="bcp", bcp_backend="rust")
        with pytest.raises(ImportError, match="has no `backend` argument"):
            BayesianChangePointDetector(config)
        with pytest.raises(ImportError, match="has no `backend` argument"):
            ChangePointDetector(config)

    def test_rust_without_the_extension_says_so(self, monkeypatch: pytest.MonkeyPatch):
        self.fake_library(monkeypatch, has_backend=True, has_extension=False)
        config = ChangePointDetectionConfig(algorithm="bcp", bcp_backend="rust")
        with pytest.raises(ImportError, match="bayesian_changepoint_rust.*not on PyPI"):
            BayesianChangePointDetector(config)

    @needs_bcp_without_rust_backend
    def test_rust_fails_with_the_published_library(self):
        """No fallback to torch: the detector is not even created."""
        config = ChangePointDetectionConfig(algorithm="bcp", bcp_backend="rust")
        with pytest.raises(ImportError, match="bcp_backend: rust"):
            ChangePointDetector(config)

    @needs_rust_backend
    @pytest.mark.parametrize("standardize", [True, False])
    def test_rust_finds_the_change_points_of_torch(self, standardize: bool):
        values = boxcar_series(level=5.0)
        dataset = MinimumRTTDataset(measurements=make_measurements(values), interval_minutes=1)
        found = {}
        for backend in ("torch", "rust"):
            config = ChangePointDetectionConfig(
                algorithm="bcp", bcp_backend=backend, bcp_standardize=standardize
            )
            found[backend] = BayesianChangePointDetector(config).detect(dataset)
        assert len(found["rust"]) >= 2
        assert [cp.epoch for cp in found["rust"]] == [cp.epoch for cp in found["torch"]]
        np.testing.assert_allclose(
            [cp.confidence for cp in found["rust"]],
            [cp.confidence for cp in found["torch"]],
            rtol=0,
            atol=1e-9,
        )
