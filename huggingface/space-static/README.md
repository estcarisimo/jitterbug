---
title: Jitterbug
emoji: 📶
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
license: mit
short_description: Infer network congestion from RTT time series, in the browser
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
(PAM 2022). This page runs the released package, `jitterbug-inference` 2.6.0 from PyPI, on a
series of the
[Jitterbug TSLP RTT dataset](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
or on a file you open.

Everything runs in the visitor's browser: Python 3.13 compiled to WebAssembly by
[Pyodide 0.29.5](https://pyodide.org/), loaded from the jsDelivr CDN, in a Web Worker. No
server receives the file, and the Space needs no hardware of its own.

The daily labels shown next to a dataset series are the output of another inference method,
not ground truth.

## What differs from the Gradio demo

`huggingface/space/` is the same demo as a Gradio app, for a Space with a CPU. This one:

- offers only the `ruptures` detector. `bcp` needs PyTorch, which Pyodide does not have; the
  page says so and shows the command to install it.
- runs NumPy 2.2.5, pandas 2.3.3, SciPy 1.14.1, pyarrow 22.0.0 and matplotlib 3.8.4, the
  versions of Pyodide 0.29.5, instead of the Gradio Space's pins. On the paper dataset the
  results are identical to native Jitterbug 2.6.0 (`tests/test_huggingface_space_static.py`
  checks it in CI).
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

The detector needs memory quadratic in the number of minimum-RTT intervals, and WebAssembly
gives a page at most 4 GB. Measured on the largest series, `s092` (180,283 samples), with
Node 26 and Pyodide 0.29.5 on a 2-core laptop (KS test):

| Intervals | Time | WebAssembly memory |
|---|---|---|
| 1,505 (240 minutes) | 20 s | 0.45 GB |
| 3,000 (120 minutes) | 24 s | 0.62 GB |
| 5,978 (60 minutes) | 49 s | 1.16 GB |

In headless Chromium the largest renderer process peaked at 1.3 GB with 3,000 intervals.
`s023` (2,453 intervals) takes 78 s: the run time of `ruptures` also depends on the series.
Over the limit, the page names the shortest interval length that fits.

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
wheels/ruptures-1.1.10-cp313-cp313-pyemscripten_2025_0_wasm32.whl
```

## Maintenance

The source is
[`huggingface/space-static/`](https://github.com/estcarisimo/jitterbug/tree/main/huggingface/space-static)
in the GitHub repository; change it there. The dataset repository and revision are constants
in `jitterbug_web/dataset.py`, the limits are in `jitterbug_web/runner.py`, and the Pyodide
version, packages and wheels are at the top of `worker.js`. A new Pyodide version with another
Python needs a new `ruptures` wheel: change the versions in
`tools/build_ruptures_wasm_wheel.sh` and run it.
