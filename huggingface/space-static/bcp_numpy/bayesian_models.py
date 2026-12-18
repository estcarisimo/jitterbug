"""
``offline_changepoint_detection`` and ``offline_changepoint_marginals`` of
``bayesian_changepoint_detection``, without PyTorch.
"""

from collections.abc import Callable

import numpy as np

from .offline_likelihoods import StudentT

_NEGLIGIBLE_LOG_MASS = -1000.0
"""As in the original: once a row of the changepoint table has less mass, the rest is 0."""

_MARGINALS_CACHE_BYTES = 2**28
"""
As in the original: ``offline_changepoint_marginals`` keeps the segment likelihoods between
its two passes while they fit in this many bytes (``4 T^2``: up to ``T = 8192``).
"""


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    """``torch.logsumexp``: -inf where every value is -inf, without warnings."""
    top = np.max(values, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        total = np.log(np.sum(np.exp(values - top), axis=axis))
    return total + np.squeeze(top, axis=axis)


def _logcumsumexp(values: np.ndarray) -> np.ndarray:
    """``torch.logcumsumexp`` of a 1-D array."""
    return np.logaddexp.accumulate(values)


def _validate_data(data: np.ndarray) -> np.ndarray:
    """Return the series as float64, or raise what the original raises."""
    data = np.asarray(data, dtype=np.float64)
    if data.ndim not in (1, 2):
        raise ValueError(f"data must have shape [T] or [T, D], got {list(data.shape)}")
    if data.shape[0] == 0:
        raise ValueError("data must contain at least one observation")
    if not np.isfinite(data).all():
        raise ValueError("data contains NaN or Inf; remove or impute them first")
    return data


def _log_length_prior(
    prior_function: Callable[[int], float], n: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Segment-length prior in log space, as ``_log_length_prior`` of the original.

    Returns ``g`` and ``log_one_minus_G``, both of shape ``[n + 1]`` and indexed by length:
    ``g[l]`` is the log prior mass of length ``l`` (``g[0] = -inf``) and
    ``log_one_minus_G[l]`` the log prior probability that a segment is longer than ``l``.
    """
    g = np.full(n + 1, -np.inf)
    for length in range(1, n + 1):
        g[length] = float(prior_function(length))
    G = _logcumsumexp(g)
    if n > 1 and G[n - 1] > 1e-12:
        raise ValueError(
            f"prior_function puts total mass {np.exp(G[n - 1]):.4g} > 1 on segment lengths "
            f"1..{n - 1}; for const_prior use p < 1 / (T - 1), e.g. p = 1 / (T + 1)."
        )
    with np.errstate(divide="ignore"):
        log_one_minus_G = np.log(-np.expm1(np.minimum(G, 0.0)))
    return g, log_one_minus_G


def offline_changepoint_detection(
    data: np.ndarray,
    prior_function: Callable[[int], float],
    likelihood_model: StudentT,
    truncate: float = float("-inf"),
    device: object = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact offline Bayesian changepoint detection (Fearnhead 2006), as in the original.

    Parameters
    ----------
    data : np.ndarray
        Series, shape ``[T]`` or ``[T, D]``, finite.
    prior_function : Callable[[int], float]
        Log prior mass of a segment length, for lengths ``1 .. T``.
    likelihood_model : StudentT
        Segment likelihood.
    truncate : float
        Only the default, ``-inf`` (the exact sum), is supported; Jitterbug never sets it.
    device : object
        Ignored; accepted for the signature of the original.

    Returns
    -------
    Q : np.ndarray
        Log evidence of ``data[t:]``, shape ``[T]``.
    P : np.ndarray
        Log likelihood of the segment ``[t, s]``, shape ``[T, T]``.
    Pcp : np.ndarray
        Log probability of the ``j``-th changepoint at ``t``, shape ``[T - 1, T - 1]``.

    Raises
    ------
    ValueError
        For an empty, non-finite or wrongly shaped series, a finite ``truncate``, or a prior
        with mass above 1 on lengths ``1 .. T - 1``.
    """
    if np.isfinite(truncate):
        raise ValueError("this port supports only the exact sum (truncate=-inf)")
    data = _validate_data(data)
    n = data.shape[0]
    likelihood_model.setup(data)

    Q = np.zeros(n)
    P = np.full((n, n), -np.inf)
    g, log_one_minus_G = _log_length_prior(prior_function, n)

    P[n - 1, n - 1] = likelihood_model.pdf(data, n - 1, n)
    Q[n - 1] = P[n - 1, n - 1]
    for t in reversed(range(n - 1)):
        row = likelihood_model.pdf_rows(data, t)
        P[t, t:] = row
        summand = row[: n - 1 - t] + Q[t + 1 :] + g[1 : n - t]
        Q[t] = np.logaddexp(_logcumsumexp(summand)[-1], P[t, n - 1] + log_one_minus_G[n - 1 - t])

    Pcp = np.full((n - 1, n - 1), -np.inf)
    if n > 1:
        first = P[0, : n - 1] + Q[1:] + g[1:n] - Q[0]
        Pcp[0, :] = np.where(np.isnan(first), -np.inf, first)
    if n > 2:
        index = np.arange(1, n - 1)
        length = np.maximum(index[None, :] - index[:, None] + 1, 0)
        B = P[1 : n - 1, 1 : n - 1] + Q[2:][None, :] + g[length]
        del length
        B[np.tril_indices(n - 2, -1)] = -np.inf
    for j in range(1, n - 1):
        if _logsumexp(Pcp[j - 1], axis=0) < _NEGLIGIBLE_LOG_MASS:
            break
        head = Pcp[j - 1, j - 1 : n - 2] - Q[j : n - 1]
        row = _row(B[j - 1 :, j - 1 :], head)
        Pcp[j, j:] = np.where(np.isnan(row), -np.inf, row)
    return Q, P, Pcp


def offline_changepoint_marginals(
    data: np.ndarray,
    prior_function: Callable[[int], float],
    likelihood_model: StudentT,
    device: object = None,
) -> np.ndarray:
    """
    Log posterior probability of a changepoint at each index, as in the original.

    The same posterior as :func:`offline_changepoint_detection`, for the case where only the
    probability of a changepoint at each index is wanted: ``exp`` of the result equals
    ``exp(Pcp).sum(0)`` up to rounding. One backward pass (``Q``, the recursion of
    Fearnhead 2006) and one forward pass (``F[t]``, the log probability of ``data[:t + 1]``
    with a segment ending at ``t``) replace the ``[T, T]`` tables ``P`` and ``Pcp``, so the
    time does not depend on how many changepoints the data hold and the memory is about
    ``4 T^2`` bytes up to ``T = 8192`` and proportional to ``T`` beyond.

    Parameters
    ----------
    data : np.ndarray
        Series, shape ``[T]`` or ``[T, D]``, finite.
    prior_function : Callable[[int], float]
        Log prior mass of a segment length, for lengths ``1 .. T``.
    likelihood_model : StudentT
        Segment likelihood.
    device : object
        Ignored; accepted for the signature of the original.

    Returns
    -------
    np.ndarray
        Shape ``[T - 1]``, float64. Element ``t`` is the log posterior probability that
        ``data[t]`` is the last observation of a segment: the index convention of the columns
        of ``Pcp``.

    Raises
    ------
    ValueError
        For an empty, non-finite or wrongly shaped series, or a prior with mass above 1 on
        lengths ``1 .. T - 1``.
    """
    data = _validate_data(data)
    n = data.shape[0]
    likelihood_model.setup(data)
    g, log_one_minus_G = _log_length_prior(prior_function, n)
    if n == 1:  # no position for a changepoint
        return np.empty(0)

    def prior_times_likelihood(t: int) -> tuple[np.ndarray, float]:
        # terms[j] = P[t, t + j] + g(j + 1) for j = 0 .. n - 2 - t, and P[t, n - 1].
        row = likelihood_model.pdf_rows(data, t)
        return row[: n - 1 - t] + g[1 : n - t], float(row[n - 1 - t])

    keep = 4 * n * (n - 1) <= _MARGINALS_CACHE_BYTES
    kept: list[np.ndarray | None] = [None] * (n - 1)

    # Backward pass: Q[t] = log p(data[t:] | a segment starts at t).
    Q = np.empty(n)
    Q[n - 1] = likelihood_model.pdf(data, n - 1, n)
    for t in reversed(range(n - 1)):
        terms, whole = prior_times_likelihood(t)
        if keep:
            kept[t] = terms
        Q[t] = np.logaddexp(
            _logsumexp(terms + Q[t + 1 :], axis=0), whole + log_one_minus_G[n - 1 - t]
        )

    # Forward pass: start `a` adds F[a - 1] + P[a, t] + g(t - a + 1) to every t >= a
    # (F[-1] = 0); F[a - 1] has by then received every start below a, so it is final.
    F = np.full(n - 1, -np.inf)
    for a in range(n - 1):
        terms = kept[a] if keep else None
        if terms is None:
            terms = prior_times_likelihood(a)[0]
        kept[a] = None
        if a > 0:
            terms = terms + F[a - 1]
        tail = F[a:]
        np.logaddexp(tail, terms, out=tail)

    log_marginals = F + Q[1:] - Q[0]
    return np.where(np.isnan(log_marginals), -np.inf, log_marginals)


_BLOCK = 128
"""Columns per block of `_row`."""


def _row(corner: np.ndarray, head: np.ndarray) -> np.ndarray:
    """
    ``logsumexp(corner + head[:, None], axis=0)`` for an upper triangular ``corner``.

    The original sums over the whole square, whose part below the diagonal is -inf. Column
    ``t`` only has terms in rows ``0 .. t``, so each block of columns is summed over the rows
    up to its last column: the same terms, about half the work, in place.
    """
    size = corner.shape[1]
    out = np.empty(size)
    for start in range(0, size, _BLOCK):
        stop = min(start + _BLOCK, size)
        block = corner[:stop, start:stop] + head[:stop, None]
        top = block.max(axis=0)
        top = np.where(np.isfinite(top), top, 0.0)
        block -= top
        np.exp(block, out=block)
        with np.errstate(divide="ignore"):
            out[start:stop] = np.log(block.sum(axis=0)) + top
    return out
