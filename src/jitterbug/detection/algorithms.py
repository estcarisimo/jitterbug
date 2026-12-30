"""
Change point detection algorithm implementations.
"""

import importlib.metadata
import importlib.util
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ..models import ChangePoint, ChangePointDetectionConfig, MinimumRTTDataset

logger = logging.getLogger(__name__)

_MAD_TO_SIGMA = 1.4826
"""Factor that turns a median absolute deviation into the standard deviation of a Gaussian."""

_RUST_EXTENSION = "bayesian_changepoint_rust"
"""Import name of the extension module behind ``backend="rust"`` of ``bayesian-changepoint``."""


def bcp_backend_arguments(backend: str, entry_point: Callable[..., Any]) -> dict[str, str]:
    """
    Keyword arguments that select ``backend`` in a call to ``bayesian-changepoint``.

    ``torch`` adds no argument, so the call is the one every supported release of the
    library accepts. ``rust`` is checked here, when a detector is created, because the
    library only looks for its extension module at the first computation.

    Parameters
    ----------
    backend : str
        ``change_point_detection.bcp_backend``.
    entry_point : Callable
        The library function or class that will receive the arguments.

    Returns
    -------
    dict[str, str]
        Empty for ``torch``, ``{"backend": "rust"}`` for ``rust``.

    Raises
    ------
    ImportError
        If ``backend`` is ``rust`` and the installed library has no ``backend`` argument,
        or the extension module is not installed. There is no fallback to ``torch``.
    """
    if backend == "torch":
        return {}
    if "backend" not in inspect.signature(entry_point).parameters:
        try:
            installed = importlib.metadata.version("bayesian-changepoint")
        except importlib.metadata.PackageNotFoundError:
            installed = "unknown version"
        raise ImportError(
            f"bcp_backend: {backend} is not available: the installed bayesian-changepoint "
            f"({installed}) has no `backend` argument. No PyPI release has it, 1.3.1 "
            "included. Install the library and its Rust extension from a checkout of its "
            "repository, or set bcp_backend: torch."
        )
    if importlib.util.find_spec(_RUST_EXTENSION) is None:
        raise ImportError(
            f"bcp_backend: {backend} needs the extension module {_RUST_EXTENSION}, which is "
            "not installed and not on PyPI. Build it from a checkout of the "
            "bayesian-changepoint repository, with a Rust toolchain: "
            "pip install ./rust/bcp-py. Or set bcp_backend: torch."
        )
    return {"backend": backend}


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    """
    Robust center and noise scale of a minimum-RTT series.

    The center is the median. The scale estimates the standard deviation of the noise
    around the current level, not the spread of the whole series, which congestion
    episodes inflate: it is the median absolute deviation (MAD) of the first differences,
    scaled to a Gaussian standard deviation (``1.4826 * MAD(diff) / sqrt(2)``). A level
    shift changes one difference only, so episodes of any height and length leave it
    almost untouched.

    Degenerate cases fall back in order: when more than half of the differences are equal
    (quantized or mostly constant series) the MAD of the differences is zero and the MAD of
    the series is used; when that is zero too, its standard deviation; a constant series,
    a series of fewer than two points or one with non-finite values gets scale 1, which
    leaves it only centered.

    Parameters
    ----------
    values : np.ndarray
        One-dimensional series.

    Returns
    -------
    tuple[float, float]
        ``(center, scale)``, with ``scale > 0``.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        return 0.0, 1.0
    center = float(np.median(values))
    if values.size < 2:
        return center, 1.0
    differences = np.diff(values)
    candidates = (
        _MAD_TO_SIGMA * _mad(differences) / np.sqrt(2.0),
        _MAD_TO_SIGMA * _mad(values),
        float(np.std(values)),
    )
    for scale in candidates:
        if np.isfinite(scale) and scale > 0:
            return center, float(scale)
    return center, 1.0


def _mad(values: np.ndarray) -> float:
    """Median absolute deviation from the median."""
    return float(np.median(np.abs(values - np.median(values))))


class BaseChangePointDetector(ABC):
    """
    Base class for change point detection algorithms.

    Parameters
    ----------
    config : ChangePointDetectionConfig
        Configuration for change point detection.
    """

    def __init__(self, config: ChangePointDetectionConfig):
        """
        Initialize the change point detector.

        Parameters
        ----------
        config : ChangePointDetectionConfig
            Configuration for change point detection.
        """
        self.config = config

    @abstractmethod
    def detect(self, dataset: MinimumRTTDataset) -> list[ChangePoint]:
        """
        Detect change points in the dataset.

        Parameters
        ----------
        dataset : MinimumRTTDataset
            Dataset to analyze.

        Returns
        -------
        List[ChangePoint]
            List of detected change points.
        """
        pass


class RupturesDetector(BaseChangePointDetector):
    """
    Change point detection using the ruptures library.

    This implementation uses the ruptures library which provides multiple
    algorithms for change point detection including Pelt, BottomUp, and others.
    """

    def __init__(self, config: ChangePointDetectionConfig):
        """
        Initialize the ruptures detector.

        Parameters
        ----------
        config : ChangePointDetectionConfig
            Configuration for change point detection.
        """
        super().__init__(config)

        try:
            import ruptures as rpt

            self.rpt = rpt
        except ImportError as e:
            raise ImportError(
                "ruptures package is required for ruptures change point detection. "
                "Install it with: pip install ruptures"
            ) from e

    def detect(self, dataset: MinimumRTTDataset) -> list[ChangePoint]:
        """
        Detect change points using ruptures library.

        Parameters
        ----------
        dataset : MinimumRTTDataset
            Dataset to analyze.

        Returns
        -------
        List[ChangePoint]
            List of detected change points.
        """
        epochs, rtt_values = dataset.to_arrays()

        # Prepare data for ruptures
        signal = rtt_values.reshape(-1, 1)

        # Choose algorithm based on configuration
        if self.config.ruptures_model == "rbf":
            algo = self.rpt.Pelt(model="rbf").fit(signal)
        elif self.config.ruptures_model == "l1":
            algo = self.rpt.Pelt(model="l1").fit(signal)
        elif self.config.ruptures_model == "l2":
            algo = self.rpt.Pelt(model="l2").fit(signal)
        elif self.config.ruptures_model == "normal":
            algo = self.rpt.Pelt(model="normal").fit(signal)
        else:
            logger.warning(f"Unknown ruptures model {self.config.ruptures_model}, using 'rbf'")
            algo = self.rpt.Pelt(model="rbf").fit(signal)

        # Detect change points with adaptive penalty
        # Scale penalty based on threshold - lower threshold means lower penalty
        adaptive_penalty = self.config.ruptures_penalty * (1.0 - self.config.threshold)
        adaptive_penalty = max(0.1, adaptive_penalty)  # Ensure minimum penalty

        change_point_indices = algo.predict(pen=adaptive_penalty)

        # Convert indices to change points with filtering
        change_points = []
        last_change_time = -float("inf")

        for idx in change_point_indices:
            if idx < len(epochs):  # ruptures sometimes returns len(signal) as last point
                epoch = epochs[idx]

                # Apply minimum time elapsed constraint
                if epoch - last_change_time >= self.config.min_time_elapsed:
                    timestamp = datetime.fromtimestamp(epoch, tz=UTC)

                    # Calculate confidence based on signal variance around the change point
                    confidence = self._calculate_confidence(signal, idx)

                    change_points.append(
                        ChangePoint(
                            timestamp=timestamp,
                            epoch=epoch,
                            confidence=confidence,
                            algorithm=f"ruptures_{self.config.ruptures_model}",
                        )
                    )

                    last_change_time = epoch

        # If we still have too few change points, try with lower penalty
        if len(change_points) < 10:
            logger.info(
                f"Only {len(change_points)} change points found, retrying with lower penalty"
            )
            lower_penalty = adaptive_penalty * 0.3
            change_point_indices = algo.predict(pen=lower_penalty)

            change_points = []
            last_change_time = -float("inf")

            for idx in change_point_indices:
                if idx < len(epochs):
                    epoch = epochs[idx]

                    # Apply minimum time elapsed constraint
                    if epoch - last_change_time >= self.config.min_time_elapsed:
                        timestamp = datetime.fromtimestamp(epoch, tz=UTC)
                        confidence = self._calculate_confidence(signal, idx)

                        change_points.append(
                            ChangePoint(
                                timestamp=timestamp,
                                epoch=epoch,
                                confidence=confidence,
                                algorithm=f"ruptures_{self.config.ruptures_model}_lowpen",
                            )
                        )

                        last_change_time = epoch

        return change_points

    def _calculate_confidence(self, signal: np.ndarray, idx: int) -> float:
        """
        Calculate confidence score for a change point.

        Parameters
        ----------
        signal : np.ndarray
            Signal data.
        idx : int
            Index of the change point.

        Returns
        -------
        float
            Confidence score between 0 and 1.
        """
        # Simple confidence calculation based on variance difference
        # before and after the change point
        window_size = min(10, idx, len(signal) - idx)

        if window_size < 2:
            return 0.5  # Default confidence

        before = signal[max(0, idx - window_size) : idx]
        after = signal[idx : idx + window_size]

        if len(before) == 0 or len(after) == 0:
            return 0.5

        var_before = np.var(before)
        var_after = np.var(after)
        mean_before = np.mean(before)
        mean_after = np.mean(after)

        # Confidence based on mean difference and variance change
        mean_diff = abs(mean_after - mean_before)
        var_change = abs(var_after - var_before)

        # Normalize to [0, 1] range
        confidence = min(1.0, (mean_diff + var_change) / 10.0)

        return float(max(0.0, confidence))


class BayesianChangePointDetector(BaseChangePointDetector):
    """
    Change point detection using Bayesian methods.

    Offline Bayesian change point detection (Fearnhead 2006) with a constant prior on
    segment lengths and a Normal likelihood with a conjugate Normal-Gamma prior on each
    segment's mean and precision (Student's t marginal), from ``bayesian-changepoint``.

    That prior is fixed (``mu0 = 0``, ``kappa0 = alpha0 = beta0 = 1``): it expects segment
    means near 0 and a noise variance near 1. On raw minimum RTT in milliseconds, a segment
    at 50 ms is far from what the prior expects, splitting it in two means paying that cost
    twice, and what the detector sees depends on the baseline level and on the unit instead
    of on the size of a change relative to the noise. So, by default
    (``bcp_standardize``), the detector runs on ``(x - center) / scale`` with the robust
    center and noise scale of :func:`robust_location_scale`. For this model that is exactly
    an empirical-Bayes choice of the prior's location and scale on the original series
    (``mu0 = center``, ``beta0 = scale**2``, the rest unchanged): the two posteriors over
    segmentations are identical. Only the detector's input is transformed; change point
    times and everything computed from them stay in the units of the data.
    """

    def __init__(self, config: ChangePointDetectionConfig):
        """
        Initialize the Bayesian change point detector.

        Parameters
        ----------
        config : ChangePointDetectionConfig
            Configuration for change point detection.
        """
        super().__init__(config)

        try:
            import bayesian_changepoint_detection.bayesian_models as bm
            import bayesian_changepoint_detection.offline_likelihoods as ol
            import bayesian_changepoint_detection.priors as pr

            self.offline_changepoint_marginals = bm.offline_changepoint_marginals
            self.offline_likelihoods = ol
            self.priors = pr

        except ImportError as e:
            raise ImportError(
                "bayesian_changepoint_detection package is required for BCP detection. "
                "Install the bcp extra: pip install 'jitterbug-inference[bcp]' "
                "(or pip install bayesian-changepoint)."
            ) from e
        except AttributeError as e:
            raise ImportError(
                "BCP detection needs bayesian-changepoint >= 1.3.0 "
                "(offline_changepoint_marginals). Upgrade it: "
                "pip install -U 'jitterbug-inference[bcp]'."
            ) from e
        self._backend_arguments = bcp_backend_arguments(
            config.bcp_backend, self.offline_changepoint_marginals
        )

    def detect(self, dataset: MinimumRTTDataset) -> list[ChangePoint]:
        """
        Detect change points using Bayesian change point detection.

        Parameters
        ----------
        dataset : MinimumRTTDataset
            Dataset to analyze.

        Returns
        -------
        List[ChangePoint]
            List of detected change points.
        """
        epochs, rtt_values = dataset.to_arrays()

        # Minimum samples check
        if len(rtt_values) < 2:
            logger.warning("Insufficient samples for Bayesian change point detection")
            return []

        try:
            # Set up prior
            def prior_function(x: int) -> float:
                return float(self.priors.const_prior(x, p=1 / (len(rtt_values) + 1)))

            # Run offline change point detection. The library defaults to a GPU when one
            # is visible (MPS on Apple Silicon), which is an order of magnitude slower than
            # CPU for series of this size, so the device is explicit.
            device = self.config.bcp_device
            signal = rtt_values
            if self.config.bcp_standardize:
                center, scale = robust_location_scale(rtt_values)
                signal = (rtt_values - center) / scale
                logger.debug("BCP input standardized: center=%.6g, scale=%.6g", center, scale)
            # Log probability that a segment ends at each index: the column sums of the
            # table `Pcp` of `offline_changepoint_detection`, without building the table.
            log_marginals = self.offline_changepoint_marginals(
                signal,
                prior_function,
                self.offline_likelihoods.StudentT(device=device),
                device=device,
                **self._backend_arguments,
            )
            if hasattr(log_marginals, "detach"):
                log_marginals = log_marginals.detach().cpu().numpy()
            change_point_probs = np.exp(log_marginals)

            significant = change_point_probs > self.config.threshold
            if self.config.bcp_mass_threshold is not None:
                # The sum is an expected count. Keep the point probability for confidence
                # and for comparisons between candidates that are too close together.
                padded = np.pad(change_point_probs, 2)
                mass = np.convolve(padded, np.ones(5), mode="valid")
                significant &= mass > self.config.bcp_mass_threshold
            significant_indices = np.flatnonzero(significant)

            # Convert to change points
            change_points = []
            for idx in significant_indices:
                if idx < len(epochs):
                    epoch = epochs[idx]
                    timestamp = datetime.fromtimestamp(epoch, tz=UTC)
                    confidence = float(change_point_probs[idx])

                    change_points.append(
                        ChangePoint(
                            timestamp=timestamp,
                            epoch=epoch,
                            confidence=confidence,
                            algorithm="bayesian_cp",
                        )
                    )

            return change_points

        except Exception as e:
            # Do not turn a crash into "no change points found": surface it.
            raise RuntimeError(f"Bayesian change point detection failed: {e}") from e
