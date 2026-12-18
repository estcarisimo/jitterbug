"""The few settings the page offers, on top of the library's own configuration models."""

from dataclasses import dataclass
from typing import Any, get_args

from jitterbug import JitterbugConfig
from jitterbug.models import ChangePointDetectionConfig, InputConfig, JitterAnalysisConfig

DEFAULTS = JitterbugConfig()
"""The library's defaults; the page starts from them."""


def choices(model: type, field: str) -> tuple[str, ...]:
    """
    Return the values a ``Literal`` field of a configuration model accepts.

    Parameters
    ----------
    model : type
        A Pydantic model of ``jitterbug.models``.
    field : str
        Field name.

    Returns
    -------
    tuple[str, ...]
        Accepted values, in declaration order.
    """
    return get_args(model.model_fields[field].annotation)


DETECTORS = choices(ChangePointDetectionConfig, "algorithm")
METHODS = choices(JitterAnalysisConfig, "method")
TIME_UNITS = choices(InputConfig, "time_unit")
RTT_UNITS = choices(InputConfig, "rtt_unit")

BROWSER_DETECTORS = ("bcp", "ruptures")
"""
Detectors offered, the default first. In the browser ``bcp`` runs on ``bcp_numpy``, a NumPy port
of the part of ``bayesian-changepoint`` it uses, since that package needs PyTorch.
"""
DEFAULT_DETECTOR = BROWSER_DETECTORS[0]
"""The page's default; the library's is ``ruptures``. BCP is the method of the paper."""

INTERVAL_CHOICES = (5, 15, 30, 60, 120, 240)
"""Minimum-RTT intervals offered, in minutes."""

DETECTOR_LABELS = {"ruptures": "ruptures (PELT)", "bcp": "bcp (Bayesian, the paper's method)"}
METHOD_LABELS = {"jitter_dispersion": "Jitter dispersion", "ks_test": "KS test"}


@dataclass(frozen=True)
class Settings:
    """
    What the visitor chose. The fields are the ones of `JitterbugConfig`; all defaults are
    the library's except the detector, `DEFAULT_DETECTOR`.

    Attributes
    ----------
    method : str
        ``jitter_analysis.method``.
    interval_minutes : int
        ``data_processing.minimum_interval_minutes``.
    change_point_threshold : float
        ``change_point_detection.threshold``.
    latency_threshold : float
        ``latency_jump.threshold``, in milliseconds.
    detector : str
        ``change_point_detection.algorithm``.
    """

    method: str = DEFAULTS.jitter_analysis.method
    interval_minutes: int = DEFAULTS.data_processing.minimum_interval_minutes
    change_point_threshold: float = DEFAULTS.change_point_detection.threshold
    latency_threshold: float = DEFAULTS.latency_jump.threshold
    detector: str = DEFAULT_DETECTOR

    @classmethod
    def from_page(cls, values: dict[str, Any]) -> "Settings":
        """
        Read the settings the page sends; missing values keep their default.

        Parameters
        ----------
        values : dict[str, Any]
            Field names and values, as the page's form gives them.

        Returns
        -------
        Settings
            The settings, with numbers converted.
        """
        defaults = cls()
        return cls(
            method=str(values.get("method", defaults.method)),
            interval_minutes=int(values.get("interval_minutes", defaults.interval_minutes)),
            change_point_threshold=float(
                values.get("change_point_threshold", defaults.change_point_threshold)
            ),
            latency_threshold=float(values.get("latency_threshold", defaults.latency_threshold)),
            detector=str(values.get("detector", defaults.detector)),
        )

    def to_config(self, **input_options: Any) -> JitterbugConfig:
        """
        Build the library configuration; everything not chosen keeps its default.

        Parameters
        ----------
        **input_options : Any
            Fields of ``InputConfig`` (column names, units, series filter).

        Returns
        -------
        JitterbugConfig
            A validated configuration.

        Raises
        ------
        pydantic.ValidationError
            If a value is out of the range the library accepts.
        """
        return JitterbugConfig(
            change_point_detection={
                "algorithm": self.detector,
                "threshold": self.change_point_threshold,
            },
            jitter_analysis={"method": self.method},
            latency_jump={"threshold": self.latency_threshold},
            data_processing={"minimum_interval_minutes": self.interval_minutes},
            input=input_options,
        )
