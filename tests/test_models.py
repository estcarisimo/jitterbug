"""
Tests for Jitterbug data models.
"""

import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jitterbug.models import (
    ChangePoint,
    ChangePointDetectionConfig,
    CongestionInference,
    JitterAnalysis,
    JitterAnalysisConfig,
    JitterbugConfig,
    LatencyJump,
    LatencyJumpConfig,
    MinimumRTTDataset,
    RTTDataset,
    RTTMeasurement,
)


class TestRTTMeasurement:
    """Test RTT measurement model."""

    def test_valid_measurement(self):
        """Test creating a valid RTT measurement."""
        timestamp = datetime.now()
        measurement = RTTMeasurement(
            timestamp=timestamp,
            epoch=timestamp.timestamp(),
            rtt_value=25.5,
            source="192.168.1.1",
            destination="8.8.8.8",
        )
        assert measurement.rtt_value == 25.5
        assert measurement.source == "192.168.1.1"
        assert measurement.destination == "8.8.8.8"

    def test_invalid_rtt_value(self):
        """Test that invalid RTT values raise validation errors."""
        timestamp = datetime.now()

        with pytest.raises(ValueError, match="greater than 0"):
            RTTMeasurement(timestamp=timestamp, epoch=timestamp.timestamp(), rtt_value=-1.0)

        with pytest.raises(ValueError, match="RTT value seems unreasonably high"):
            RTTMeasurement(
                timestamp=timestamp,
                epoch=timestamp.timestamp(),
                rtt_value=15000.0,  # 15 seconds
            )


class TestRTTDataset:
    """Test RTT dataset model."""

    def create_sample_measurements(self, count=10):
        """Create sample RTT measurements."""
        measurements = []
        base_time = datetime.now()

        for i in range(count):
            timestamp = base_time.replace(second=i)
            measurements.append(
                RTTMeasurement(
                    timestamp=timestamp, epoch=timestamp.timestamp(), rtt_value=20.0 + i * 0.5
                )
            )

        return measurements

    def test_valid_dataset(self):
        """Test creating a valid RTT dataset."""
        measurements = self.create_sample_measurements(5)
        dataset = RTTDataset(measurements=measurements)

        assert len(dataset) == 5
        assert len(dataset.measurements) == 5

    def test_empty_dataset(self):
        """Test that empty datasets raise validation errors."""
        with pytest.raises(ValueError, match="Dataset must contain at least one measurement"):
            RTTDataset(measurements=[])

    def test_to_arrays(self):
        """Test converting dataset to numpy arrays."""
        measurements = self.create_sample_measurements(3)
        dataset = RTTDataset(measurements=measurements)

        epochs, rtt_values = dataset.to_arrays()

        assert len(epochs) == 3
        assert len(rtt_values) == 3
        assert isinstance(epochs, np.ndarray)
        assert isinstance(rtt_values, np.ndarray)

    def test_to_dataframe(self):
        """Test converting dataset to pandas DataFrame."""
        measurements = self.create_sample_measurements(3)
        dataset = RTTDataset(measurements=measurements)

        df = dataset.to_dataframe()

        assert len(df) == 3
        assert "timestamp" in df.columns
        assert "epoch" in df.columns
        assert "rtt_value" in df.columns

    def test_compute_minimum_intervals(self):
        """Test computing minimum RTT intervals."""
        measurements = self.create_sample_measurements(20)
        dataset = RTTDataset(measurements=measurements)

        min_dataset = dataset.compute_minimum_intervals(interval_minutes=15)

        assert isinstance(min_dataset, MinimumRTTDataset)
        assert min_dataset.interval_minutes == 15
        assert len(min_dataset) <= len(dataset)


class TestChangePoint:
    """Test change point model."""

    def test_valid_change_point(self):
        """Test creating a valid change point."""
        timestamp = datetime.now()
        cp = ChangePoint(
            timestamp=timestamp, epoch=timestamp.timestamp(), confidence=0.85, algorithm="ruptures"
        )

        assert cp.confidence == 0.85
        assert cp.algorithm == "ruptures"

    def test_invalid_confidence(self):
        """Test that invalid confidence values raise validation errors."""
        timestamp = datetime.now()

        with pytest.raises(ValueError, match="less than or equal to 1"):
            ChangePoint(
                timestamp=timestamp,
                epoch=timestamp.timestamp(),
                confidence=1.5,
                algorithm="ruptures",
            )


class TestLatencyJump:
    """Test latency jump model."""

    def test_valid_latency_jump(self):
        """Test creating a valid latency jump."""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=15)

        jump = LatencyJump(
            start_timestamp=start_time,
            end_timestamp=end_time,
            start_epoch=start_time.timestamp(),
            end_epoch=end_time.timestamp(),
            has_jump=True,
            magnitude=5.2,
            threshold=0.5,
        )

        assert jump.has_jump is True
        assert jump.magnitude == 5.2
        assert jump.threshold == 0.5

    def test_invalid_time_order(self):
        """Test that invalid time ordering raises validation errors."""
        start_time = datetime.now()
        end_time = start_time - timedelta(minutes=15)  # Earlier than start

        with pytest.raises(ValueError, match="End epoch must be after start epoch"):
            LatencyJump(
                start_timestamp=start_time,
                end_timestamp=end_time,
                start_epoch=start_time.timestamp(),
                end_epoch=end_time.timestamp(),
                has_jump=True,
                magnitude=5.2,
                threshold=0.5,
            )


class TestJitterAnalysis:
    """Test jitter analysis model."""

    def test_valid_jitter_analysis(self):
        """Test creating a valid jitter analysis."""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=15)

        analysis = JitterAnalysis(
            start_timestamp=start_time,
            end_timestamp=end_time,
            start_epoch=start_time.timestamp(),
            end_epoch=end_time.timestamp(),
            has_significant_jitter=True,
            jitter_metric=0.35,
            method="jitter_dispersion",
            threshold=0.25,
        )

        assert analysis.has_significant_jitter is True
        assert analysis.jitter_metric == 0.35
        assert analysis.method == "jitter_dispersion"

    def test_ks_test_with_p_value(self):
        """Test jitter analysis with KS test and p-value."""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=15)

        analysis = JitterAnalysis(
            start_timestamp=start_time,
            end_timestamp=end_time,
            start_epoch=start_time.timestamp(),
            end_epoch=end_time.timestamp(),
            has_significant_jitter=True,
            jitter_metric=0.85,
            method="ks_test",
            threshold=0.05,
            p_value=0.003,
        )

        assert analysis.method == "ks_test"
        assert analysis.p_value == 0.003


class TestCongestionInference:
    """Test congestion inference model."""

    def test_valid_congestion_inference(self):
        """Test creating a valid congestion inference."""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=15)

        inference = CongestionInference(
            start_timestamp=start_time,
            end_timestamp=end_time,
            start_epoch=start_time.timestamp(),
            end_epoch=end_time.timestamp(),
            is_congested=True,
            confidence=0.78,
        )

        assert inference.is_congested is True
        assert inference.confidence == 0.78

    def test_to_dict(self):
        """Test converting congestion inference to dictionary."""
        start_time = datetime.now()
        end_time = start_time + timedelta(minutes=15)

        inference = CongestionInference(
            start_timestamp=start_time,
            end_timestamp=end_time,
            start_epoch=start_time.timestamp(),
            end_epoch=end_time.timestamp(),
            is_congested=True,
            confidence=0.78,
        )

        result_dict = inference.to_dict()

        assert "starts" in result_dict
        assert "ends" in result_dict
        assert "congestion" in result_dict
        assert result_dict["congestion"] is True


class TestJitterbugConfig:
    """Test Jitterbug configuration model."""

    def test_default_config(self):
        """Test creating default configuration."""
        config = JitterbugConfig()

        assert config.change_point_detection.algorithm == "ruptures"
        assert config.jitter_analysis.method == "jitter_dispersion"
        assert config.output_format == "json"
        assert config.verbose is False

    def test_custom_config(self):
        """Test creating custom configuration."""
        config = JitterbugConfig(
            change_point_detection=ChangePointDetectionConfig(algorithm="bcp", threshold=0.3),
            jitter_analysis=JitterAnalysisConfig(method="ks_test", threshold=0.15),
            verbose=True,
        )

        assert config.change_point_detection.algorithm == "bcp"
        assert config.change_point_detection.threshold == 0.3
        assert config.jitter_analysis.method == "ks_test"
        assert config.jitter_analysis.threshold == 0.15
        assert config.verbose is True

    def test_config_validation(self):
        """Test configuration validation."""
        # Test invalid threshold
        with pytest.raises(ValueError, match="less than or equal to 1"):
            ChangePointDetectionConfig(threshold=2.0)

        # Test invalid moving average order
        with pytest.raises(ValueError, match="Moving average order must be even"):
            JitterAnalysisConfig(moving_average_order=5)  # Odd number


class TestLatencyJumpConfig:
    def test_defaults(self):
        config = LatencyJumpConfig()
        assert config.threshold == 0.5
        assert config.long_period_threshold == 2.0
        assert config.long_period_hours == 48.0

    @pytest.mark.parametrize(
        ("hours", "expected"),
        [(1.0, 0.5), (48.0, 0.5), (48.25, 2.0), (500.0, 2.0)],
    )
    def test_threshold_for_switches_after_long_period_hours(self, hours, expected):
        assert LatencyJumpConfig().threshold_for(hours * 3600) == expected

    def test_none_uses_the_base_threshold_for_every_period(self):
        config = LatencyJumpConfig(long_period_threshold=None)
        assert config.threshold_for(500 * 3600) == 0.5

    def test_long_period_threshold_never_lowers_the_base_threshold(self):
        config = LatencyJumpConfig(threshold=5.0)
        assert config.threshold_for(500 * 3600) == 5.0

    @pytest.mark.parametrize(
        "settings", [{"long_period_threshold": 0.0}, {"long_period_hours": 0.0}]
    )
    def test_rejects_non_positive_values(self, settings):
        with pytest.raises(ValueError, match="greater than 0"):
            LatencyJumpConfig(**settings)


class TestInputConfig:
    def test_defaults_are_the_historical_contract(self):
        from jitterbug.models import InputConfig

        config = JitterbugConfig().input
        assert config == InputConfig()
        assert (config.time_column, config.rtt_column) == ("epoch", None)
        assert (config.time_unit, config.rtt_unit) == ("s", "ms")
        assert (config.duplicates, config.out_of_range, config.unsorted) == ("keep", "drop", "sort")
        assert config.delimiter is None

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("time_unit", "minutes"),
            ("rtt_unit", "ks"),
            ("duplicates", "mean"),
            ("out_of_range", "clip"),
            ("unsorted", "ignore"),
            ("delimiter", ";;"),
            ("time_column", ""),
        ],
    )
    def test_invalid_values_are_rejected(self, field, value):
        from pydantic import ValidationError

        from jitterbug.models import InputConfig

        with pytest.raises(ValidationError):
            InputConfig(**{field: value})

    def test_input_section_round_trips_through_a_file(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("input:\n  time_column: ts\n  time_unit: ms\n  duplicates: min\n")
        config = JitterbugConfig.from_file(path)
        assert config.input.time_column == "ts"
        assert config.input.time_unit == "ms"
        assert config.input.duplicates == "min"
        config.to_file(tmp_path / "out.json")
        assert JitterbugConfig.from_file(tmp_path / "out.json").input == config.input


DEPRECATED_SETTINGS = [
    ("min_samples_per_interval", 50),
    ("outlier_detection", False),
    ("outlier_threshold", 1.5),
]


def _deprecation_messages(record: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in record if issubclass(w.category, DeprecationWarning)]


PAPER_CSV = (
    Path(__file__).resolve().parents[1] / "examples" / "network_analysis" / "data" / "raw.csv"
)


class TestDeprecatedDataProcessingOptions:
    """The three never-read `data_processing` options: accepted, warned about, no effect."""

    @pytest.mark.parametrize(("name", "value"), DEPRECATED_SETTINGS)
    def test_setting_an_option_warns_once(self, name, value, caplog):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            config = JitterbugConfig(data_processing={name: value})
        assert getattr(config.data_processing, name) == value
        messages = _deprecation_messages(record)
        assert len(messages) == 1
        assert f"data_processing.{name}" in messages[0]
        assert "3.0" in messages[0]
        logged = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert [r.getMessage() for r in logged] == messages

    def test_default_config_does_not_warn(self, caplog):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            config = JitterbugConfig()
            config.data_processing.minimum_interval_minutes = 10
            JitterbugConfig.model_validate(config.model_dump())
        assert _deprecation_messages(record) == []
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_dumps_leave_unset_options_out_and_keep_set_ones(self):
        assert JitterbugConfig().model_dump()["data_processing"] == {"minimum_interval_minutes": 15}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            config = JitterbugConfig(data_processing={"outlier_detection": False})
        assert config.model_dump()["data_processing"] == {
            "minimum_interval_minutes": 15,
            "outlier_detection": False,
        }

    def test_old_config_file_still_loads(self, tmp_path):
        cfg = tmp_path / "old.yaml"
        cfg.write_text(
            "data_processing:\n  minimum_interval_minutes: 30\n"
            "  min_samples_per_interval: 5\n  outlier_detection: true\n"
            "  outlier_threshold: 3.0\n"
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            config = JitterbugConfig.from_file(cfg)
        assert config.data_processing.minimum_interval_minutes == 30
        assert len(_deprecation_messages(record)) == 3

    @pytest.mark.skipif(not PAPER_CSV.exists(), reason="example dataset not present")
    def test_setting_the_options_does_not_change_the_analysis(self):
        from jitterbug.analyzer import JitterbugAnalyzer

        df = pd.read_csv(PAPER_CSV, nrows=6000)  # first days: congested periods, ~0.1 s
        baseline = JitterbugAnalyzer(JitterbugConfig()).analyze_from_dataframe(df)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            config = JitterbugConfig(data_processing=dict(DEPRECATED_SETTINGS))
        result = JitterbugAnalyzer(config).analyze_from_dataframe(df)
        assert any(i.is_congested for i in baseline.inferences)
        assert [i.model_dump() for i in result.inferences] == [
            i.model_dump() for i in baseline.inferences
        ]
        assert {k: v for k, v in result.metadata.items() if k != "config"} == {
            k: v for k, v in baseline.metadata.items() if k != "config"
        }
