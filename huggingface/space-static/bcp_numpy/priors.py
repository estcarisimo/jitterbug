"""``const_prior`` of ``bayesian_changepoint_detection.priors``, without PyTorch."""

import numpy as np


def const_prior(t: int, p: float = 0.25, device: object = None) -> float:
    """
    Constant log prior on segment length: ``log(p)`` for every length.

    Parameters
    ----------
    t : int
        Segment length; the value does not depend on it.
    p : float
        Probability, ``0 < p <= 1``.
    device : object
        Ignored; accepted for the signature of the original.

    Returns
    -------
    float
        ``log(p)``, computed in float32 as the original does
        (``torch.log(torch.tensor(p, dtype=torch.float32))``).

    Raises
    ------
    ValueError
        If ``p`` is not in ``(0, 1]``.
    """
    if not 0 < p <= 1:
        raise ValueError("Probability p must be between 0 and 1")
    return float(np.log(np.float32(p)))
