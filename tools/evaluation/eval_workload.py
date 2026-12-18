"""
Synthetic minimum-RTT series of the profiling script; NumPy only, so the same file runs
natively and in Pyodide (``profile_pyodide.mjs`` copies it into the interpreter).
"""

import numpy as np

BINS_PER_DAY = 96

WORKLOADS = {
    "high-level": 55.0,
    "low-level": 1.0,
}
"""
Baseline of each workload in ms. The series are the same but for that constant: noise of
0.8 ms and a 15 ms rise for four hours of every day. On the 55 ms baseline the Bayesian
detector, as released, reports nothing (the case of most of the dataset); on the 1 ms
baseline it sees every edge, which is what its cost becomes once the changes are visible.
"""


def series(length: int, workload: str, seed: int = 0) -> np.ndarray:
    """
    Return ``length`` 15-minute minimum RTTs in ms: one congestion episode a day.

    Parameters
    ----------
    length : int
        Number of bins.
    workload : str
        Key of ``WORKLOADS``.
    seed : int
        Seed of the noise.
    """
    rng = np.random.default_rng(seed)
    position = np.arange(length) % BINS_PER_DAY
    episode = (position >= 72) & (position < 88)
    return WORKLOADS[workload] + np.abs(rng.normal(0.0, 0.8, length)) + 15.0 * episode
