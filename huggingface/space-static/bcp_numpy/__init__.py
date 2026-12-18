"""
A NumPy port of the offline detector of ``bayesian-changepoint`` 1.2.2, for the browser.

``bayesian-changepoint`` (https://pypi.org/project/bayesian-changepoint/, MIT, see
``LICENSE``) needs PyTorch, which Pyodide does not have. Jitterbug's ``bcp`` detector uses
three of its functions: ``bayesian_models.offline_changepoint_detection``,
``offline_likelihoods.StudentT`` and ``priors.const_prior``. This package reimplements exactly
those, with the same signatures, on NumPy and SciPy. The worker installs it under the
package's import name, ``bayesian_changepoint_detection``, so the released Jitterbug runs
``algorithm: bcp`` unchanged. The tests compare it with the real package.
"""

__version__ = "1.2.2"
"""Version of ``bayesian-changepoint`` this ports."""

PORTED_FROM = "bayesian-changepoint==1.2.2"
