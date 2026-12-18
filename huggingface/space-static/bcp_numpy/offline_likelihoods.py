"""``StudentT`` of ``bayesian_changepoint_detection.offline_likelihoods``, without PyTorch."""

import math

import numpy as np
from scipy.special import gammaln

_LOG_2PI = math.log(2.0 * math.pi)


class StudentT:
    """
    Student's t (Normal-Gamma) marginal likelihood of a segment, for offline detection.

    The exact closed-form log marginal likelihood of a Normal likelihood with a conjugate
    Normal-Gamma prior on mean and precision (Murphy 2007, eq. 95-97), from prefix sums of
    the data minus its mean, as in the original.

    Parameters
    ----------
    device : object
        Ignored; accepted for the signature of the original.
    cache_enabled : bool
        Ignored, as in the original.
    alpha0, beta0, kappa0, mu0 : float
        Prior hyperparameters.
    """

    def __init__(
        self,
        device: object = None,
        cache_enabled: bool = True,
        *,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        kappa0: float = 1.0,
        mu0: float = 0.0,
    ) -> None:
        self.device = device
        self.cache_enabled = cache_enabled
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.kappa0 = kappa0
        self.mu0 = mu0
        self._data: np.ndarray | None = None

    def setup(self, data: np.ndarray) -> np.ndarray:
        """
        Compute the prefix sums of the data, once per array.

        Parameters
        ----------
        data : np.ndarray
            Shape ``[T]`` or ``[T, D]``.

        Returns
        -------
        np.ndarray
            The data as float64, shape ``[T, D]``.
        """
        if self._data is not None and data is self._source:
            return self._data
        prepared = np.asarray(data, dtype=np.float64)
        if prepared.ndim == 1:
            prepared = prepared[:, None]
        self._shift = prepared.mean(axis=0)
        centered = prepared - self._shift
        zero = np.zeros((1, prepared.shape[1]))
        self._s1 = np.concatenate([zero, np.cumsum(centered, axis=0)])
        self._s2 = np.concatenate([zero, np.cumsum(centered**2, axis=0)])
        self._source, self._data = data, prepared
        return prepared

    def _segment_moments(self, t: int, s_hi: int) -> tuple[np.ndarray, ...]:
        sum_x = self._s1[t + 1 : s_hi + 1] - self._s1[t]
        sum_x2 = self._s2[t + 1 : s_hi + 1] - self._s2[t]
        lengths = np.arange(1, s_hi - t + 1, dtype=np.float64)
        return lengths, sum_x, sum_x2

    def _log_marginal(
        self, lengths: np.ndarray, sum_x: np.ndarray, sum_x2: np.ndarray
    ) -> np.ndarray:
        n = lengths[:, None]
        mean = sum_x / n
        ss = np.maximum(sum_x2 - sum_x**2 / n, 0.0)
        deviation = mean + (self._shift - self.mu0)
        kappa_n = self.kappa0 + n
        alpha_n = self.alpha0 + n / 2.0
        beta_n = self.beta0 + 0.5 * ss + self.kappa0 * n * deviation**2 / (2.0 * kappa_n)
        log_marginal = (
            gammaln(alpha_n)
            - math.lgamma(self.alpha0)
            + self.alpha0 * math.log(self.beta0)
            - alpha_n * np.log(beta_n)
            + 0.5 * (math.log(self.kappa0) - np.log(kappa_n))
            - (n / 2.0) * _LOG_2PI
        )
        return log_marginal.sum(axis=-1)

    def pdf_rows(self, data: np.ndarray, t: int) -> np.ndarray:
        """
        Log marginal likelihoods of ``data[t:s]`` for every ``s`` in ``t + 1 .. T``.

        Parameters
        ----------
        data : np.ndarray
            The whole series.
        t : int
            Segment start.

        Returns
        -------
        np.ndarray
            Shape ``[T - t]``.
        """
        prepared = self.setup(data)
        return self._log_marginal(*self._segment_moments(t, prepared.shape[0]))

    def pdf(self, data: np.ndarray, t: int, s: int) -> float:
        """
        Log marginal likelihood of ``data[t:s]`` (``s`` exclusive).

        Parameters
        ----------
        data : np.ndarray
            The whole series.
        t, s : int
            Segment start and end.

        Returns
        -------
        float
            The log marginal likelihood; 0 for an empty segment.
        """
        if s <= t:
            return 0.0
        self.setup(data)
        lengths, sum_x, sum_x2 = self._segment_moments(t, s)
        return float(self._log_marginal(lengths[-1:], sum_x[-1:], sum_x2[-1:])[0])
