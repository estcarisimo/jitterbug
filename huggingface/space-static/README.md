---
title: Jitterbug
emoji: 📶
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
license: mit
short_description: Infer network congestion from RTT series, in the browser
datasets:
  - estcarisimo/jitterbug-tslp-rtt
tags:
  - time-series
  - network-measurement
  - congestion
  - latency
  - change-point-detection
---

# Jitterbug demo, in the browser

[Jitterbug](https://github.com/estcarisimo/jitterbug) infers network congestion from
round-trip time (RTT) series. It implements the method of
[*Jitterbug: A New Framework for Jitter-Based Congestion Inference*](https://estcarisimo.github.io/assets/pdf/papers/2022-pam-jitterbug.pdf)
(PAM 2022). This page runs the released package, `jitterbug-inference` 2.8.0 from PyPI, on a
series of the
[Jitterbug TSLP RTT dataset](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
or on a file you open.

Everything runs in the visitor's browser: Python 3.13 compiled to WebAssembly by
[Pyodide 0.29.5](https://pyodide.org/), loaded from the jsDelivr CDN, in a Web Worker. No
server receives the file, and the Space needs no hardware of its own.

The daily labels shown next to a dataset series are the output of another inference method,
not ground truth.

## Bayesian change points without PyTorch

The default detector is `bcp`, the Bayesian offline change point detection of the paper,
through the package [`bayesian-changepoint`](https://pypi.org/project/bayesian-changepoint/)
1.3.0. That package needs PyTorch, which Pyodide does not have. So the Space ships
`bcp_numpy/`, a NumPy and SciPy port of the parts of it that Jitterbug uses
(`offline_changepoint_marginals`, which Jitterbug calls since 2.8.0 for the change point
probabilities without the detector's tables, and `offline_changepoint_detection`, which it
called up to 2.7.0; the `StudentT` likelihood and `const_prior`: the same algorithm,
signatures and float32 prior), and installs it in the browser under the package's import
name. The released Jitterbug then runs `algorithm: bcp` unchanged. A note at the top of
the page, always shown, says that the Bayesian step runs on the port, and the footer names it. `bcp_numpy/LICENSE` is the original's MIT
license.

The tests compare the port with the real package (`tests/test_huggingface_space_static.py`, in
CI where PyTorch is installed):

- log evidence, segment likelihoods and change point log-probabilities agree within a
  relative 5e-13 on synthetic series and on the paper dataset's 1,440 minimum-RTT intervals,
  with the same impossible (`-inf`) entries, and the change point probabilities within 4e-13;
- on the paper dataset (`examples/network_analysis/data/raw.csv`), BCP with the KS test and
  BCP with jitter dispersion give exactly the same periods as the real package and as the
  native `jitterbug analyze` (35 periods, 15 congested: the golden values of
  `tests/test_paper_regression.py`), in Pyodide as well;
- the five curated series give the same results with the port and with the real package.

`ruptures` stays available as the alternative.

## What differs from the Gradio demo

`huggingface/space/` is the same demo as a Gradio app, for a Space with a CPU. This one:

- runs `bcp` on the NumPy port above, and makes it the default.
- runs NumPy 2.2.5, pandas 2.3.3, SciPy 1.14.1, pyarrow 22.0.0 and matplotlib 3.8.4, the
  versions of Pyodide 0.29.5, instead of the Gradio Space's pins. On the paper dataset the
  results are identical to native Jitterbug 2.8.0 with both detectors (CI checks it).
- ships its own WebAssembly wheel of `ruptures` 1.1.10 (`wheels/`): PyPI has none and Pyodide
  does not include it. It is built from the unchanged PyPI source by
  `tools/build_ruptures_wasm_wheel.sh`, which reproduces it byte for byte. `typer`, which only
  the CLI uses, is not installed.
- reads one series of `rtt.parquet` with HTTP range requests: the footer, then the three
  columns it needs of the row groups that can hold the series. That is 0.8 MB to 3.5 MB of the
  7.6 MB file (4.2 MB and 6.8 MB for the two series that span row groups); the parts already
  fetched are kept for the next series.
- takes longer to start: the first visit downloads about 60 MB (Pyodide, the scientific
  packages, Jitterbug), and every visit spends 15 to 30 seconds loading and importing them.
- lets the visitor stop an analysis; the worker then restarts.

## Limits

| Limit | Value |
|---|---|
| File | 20 MB, 200,000 rows |
| Minimum-RTT intervals | 3,000 (a month of 15-minute intervals) |
| Run time | 300 seconds, or the Stop button |

`ruptures` needs memory quadratic in the number of minimum-RTT intervals, as `bcp` did up to
Jitterbug 2.7.0, and WebAssembly gives a page at most 4 GB. Since 2.8.0 `bcp` needs time
quadratic in that number and little memory. Measured with Jitterbug 2.8.0, Node 26 and Pyodide 0.29.5 on a
2-core laptop (KS test; each value is the first analysis of a new worker, so the time includes
its imports, reading the series and drawing the figure):

| Series, intervals | bcp | ruptures |
|---|---|---|
| `s106`, 1,440 (15 minutes) | 5 s, 0.24 GB | 5 s, 0.29 GB |
| `s023`, 2,453 (15 minutes) | 6 s, 0.29 GB | 67 s, 0.42 GB |
| `s092`, 1,505 (240 minutes) | 9 s, 0.35 GB | 10 s, 0.42 GB |
| `s092`, 3,000 (120 minutes) | 9 s, 0.35 GB | 15 s, 0.61 GB |
| `s092`, 5,978 (60 minutes), over the limit | 13 s, 0.51 GB | 33 s, 1.13 GB |

Memory is the WebAssembly heap. In headless Chromium the largest renderer process peaked at
1.3 GB with 3,000 intervals (ruptures, with Jitterbug 2.6.0). The run time of `ruptures`
depends on the series more than that of `bcp`. Since 2.8.0 `bcp` no longer builds the
detector's tables: with 2.7.0 its column read 11, 30, 14, 39 and 149 s, with 0.35 to 1.89 GB.
The limit stays for both detectors, because `ruptures` still needs it. Over the limit, the
page names the shortest interval length that fits.

## Preview locally

From a clone of the GitHub repository:

```bash
python -m http.server 8000 --directory huggingface/space-static
```

and open <http://localhost:8000/>. A file server is needed: the worker cannot start from a
`file://` page.

## Files of the Space

Upload these, and nothing else, to the root of a static Space:

```
README.md
index.html
style.css
app.js
worker.js
jitterbug_web/__init__.py
jitterbug_web/dataset.py
jitterbug_web/figure.py
jitterbug_web/page.py
jitterbug_web/runner.py
jitterbug_web/settings.py
jitterbug_web/worker_api.py
bcp_numpy/LICENSE
bcp_numpy/__init__.py
bcp_numpy/bayesian_models.py
bcp_numpy/offline_likelihoods.py
bcp_numpy/priors.py
wheels/ruptures-1.1.10-cp313-cp313-pyemscripten_2025_0_wasm32.whl
```

## Maintenance

The source is
[`huggingface/space-static/`](https://github.com/estcarisimo/jitterbug/tree/main/huggingface/space-static)
in the GitHub repository; change it there. The dataset repository and revision are constants
in `jitterbug_web/dataset.py`, the limits are in `jitterbug_web/runner.py`, and the Pyodide
version, packages and wheels are at the top of `worker.js`. A new Pyodide version with another
Python needs a new `ruptures` wheel: change the versions in
`tools/build_ruptures_wasm_wheel.sh` and run it. `bcp_numpy/` follows `bayesian-changepoint`
1.3.0: if Jitterbug's `bcp` detector or that package change, change the port with them; the
comparison tests fail otherwise.
