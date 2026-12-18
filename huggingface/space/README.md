---
title: Jitterbug
emoji: 📶
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.33.1
python_version: "3.12"
app_file: app.py
license: mit
short_description: Infer network congestion from RTT time series
datasets:
  - estcarisimo/jitterbug-tslp-rtt
tags:
  - time-series
  - network-measurement
  - congestion
  - latency
  - change-point-detection
suggested_hardware: cpu-basic
---

# Jitterbug demo

[Jitterbug](https://github.com/estcarisimo/jitterbug) infers network congestion from
round-trip time (RTT) series. It implements the method of
[*Jitterbug: A New Framework for Jitter-Based Congestion Inference*](https://estcarisimo.github.io/assets/pdf/papers/2022-pam-jitterbug.pdf)
(PAM 2022). This Space runs the released package, `jitterbug-inference` on PyPI, on a
series of the
[Jitterbug TSLP RTT dataset](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
or on a file you upload.

The daily labels shown next to a dataset series are the output of another inference method,
not ground truth.

## Uploads

Any [format Jitterbug reads](https://estcarisimo.github.io/jitterbug/INPUT_FORMATS/). The
simplest is a CSV with the columns `epoch` (Unix seconds) and `values` (milliseconds). The
file is deleted as soon as its analysis ends; one that is never analyzed is deleted within
about 15 minutes. Downloads are part of the page, so the server keeps no copy of them.

## Limits

| Limit | Value |
|---|---|
| Upload | 20 MB, 200,000 rows |
| Minimum-RTT intervals | 3,000 (a month of 15-minute intervals) |
| Run time | 120 seconds |
| Memory of one analysis | 3 GB on top of the libraries |
| Analyses at the same time | 2, with 20 waiting |

Each analysis runs in its own process, which is stopped at the limit. The values come from
the largest series of the dataset, `s092` (284 days, 180,283 samples), measured with the KS
test on a 2-core laptop (Intel i5-5257U); memory is the peak of the whole process.

| Intervals | ruptures | bcp |
|---|---|---|
| 1,505 (240 minutes) | 3 s, 0.5 GB | 5 s, 0.7 GB |
| 3,000 (120 minutes) | 7 s, 0.7 GB | 6 s, 0.7 GB |
| 5,978 (60 minutes) | 26 s, 1.2 GB | 9 s, 0.8 GB |
| 23,770 (15 minutes) | over 5 GB, stopped | 58 s, 0.7 GB |

The number of samples hardly matters; the number of intervals does. `ruptures` needs memory
quadratic in it, as `bcp` did up to Jitterbug 2.7.0. The `bcp` column is measured with 2.8.0,
whose `bcp` needs time quadratic in it and little memory. The limit of 3,000 intervals stays
for both detectors, because `ruptures` still needs it. The run time of `ruptures` also depends
on the series: `s023` took 50 s with 2,453 intervals, and 3,000 intervals of pure noise did not finish in 280 s.
That is why there is a time limit as well.

Only the drawing is thinned for long series (to 50,000 samples), never the analysis.

## Run it locally

From a clone of the GitHub repository, with [uv](https://docs.astral.sh/uv/):

```bash
uv run --no-project --python 3.12 --with-requirements huggingface/space/requirements.txt python huggingface/space/app.py
```

It downloads the pinned revision of the dataset. To use a local folder with `rtt.parquet`,
`series.parquet` and `labels.parquet` instead, set `DATASET_DIR` to it.

## Maintenance

The source is
[`huggingface/space/`](https://github.com/estcarisimo/jitterbug/tree/main/huggingface/space)
in the GitHub repository; change it there. The dataset repository and revision are constants
in `demo/dataset.py`, and the limits are in `demo/runner.py`.
