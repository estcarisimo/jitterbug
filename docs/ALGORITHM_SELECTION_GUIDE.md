# Choosing a change point detector

Jitterbug has two change point detectors: `ruptures`, the default, and `bcp`, the Bayesian
detector of the PAM 2022 paper. This page helps you choose one and tune it. To run them,
see [Detectors and methods](ALGORITHM_USAGE.md). For measurements, see
[Evaluation](EVALUATION.md#baseline) (agreement with labels and planted changes) and
[Runtime across releases](PERFORMANCE.md).

## Which detector

Start with `ruptures`. Use `bcp` to reproduce the paper, for research that needs a
probabilistic result, or on small series.

| | `ruptures` | `bcp` |
|---|---|---|
| Install | Core dependency | `bcp` extra |
| Method | The ruptures library with a choice of kernel | Classical Bayesian approach with a Student-t likelihood and constant priors |
| Strengths | Fast and accurate. Well tested and maintained. Good performance on various data types. Configurable kernel and penalty. | Probabilistic framework with a good theoretical foundation. Handles uncertainty well. Works well with small datasets. |
| Weaknesses | May miss subtle changes | Slower than `ruptures`. Needs more memory. Less configurable. |
| Best for | Network monitoring in production. Large RTT datasets (more than 1000 measurements). Real-time congestion detection. | Network research and academic studies that need interpretability. Probabilistic confidence in congestion detection. Small to medium RTT datasets (fewer than 500 measurements). |
| Time complexity | O(n log n) | O(n²) |
| Space complexity | O(n) | O(n) |
| Minimum RTT points | 10 | 5 |

By dataset size:

- **Small (fewer than 100 measurements).** Use `bcp`.
- **Medium (100 to 1000 measurements).** Use `bcp` if you need interpretability and
  `ruptures` if you need speed.
- **Large (more than 1000 measurements).** Use `ruptures` for production monitoring. Use
  `bcp` to reproduce the paper. It takes under ten seconds for 1 500 points on CPU.

With limited computational resources, use `ruptures`. `bcp` fits when a few seconds of
CPU per series is fine.

## Settings

All settings go in the `change_point_detection` section of the configuration file.

| Setting | Meaning |
|---|---|
| `threshold` | Detection sensitivity (0.01 to 0.5, default 0.25) |
| `min_time_elapsed` | Minimum time between change points, in seconds |
| `ruptures_model` | Kernel of `ruptures`. `rbf` (radial basis function) is the default and good for most cases. `l1` is good for sparse changes, `l2` for gradual changes, and `normal` for Gaussian data. |
| `ruptures_penalty` | Controls the number of change points of `ruptures` (1 to 100, default 10). A higher penalty gives fewer change points. |
| `bcp_standardize` | Standardize the input of `bcp` with its median and a robust noise scale (default `true`). `false` feeds it the raw minimum RTT. See [Input standardization](#input-standardization-of-bcp). |
| `bcp_backend` | Experimental. `rust` runs `bcp` in the Rust extension of `bayesian-changepoint` instead of PyTorch (default `torch`). See [Rust backend](#rust-backend-of-bcp-experimental). |

The defaults:

```yaml
change_point_detection:
  algorithm: "ruptures"    # or "bcp"
  threshold: 0.25
  min_time_elapsed: 1800   # 30 minutes
  ruptures_model: "rbf"
  ruptures_penalty: 10.0
  bcp_standardize: true
```

The same choice from the command line:

```bash
jitterbug analyze data.csv --algorithm ruptures --threshold 0.25
jitterbug analyze data.csv --algorithm bcp --threshold 0.25
```

### Fix a result

| Symptom | Change |
|---|---|
| Too many change points | Increase the penalty or the threshold |
| Too few change points | Decrease the penalty or the threshold |
| Inconsistent results | Check the data quality and the preprocessing |
| Slow | Switch to `ruptures`, or increase `min_time_elapsed` |

### Presets

Start from the defaults, then adjust. Each row lists the settings that the preset sets. An
empty cell keeps the default.

| Scenario | `algorithm` | `ruptures_model` | `ruptures_penalty` | `threshold` | `min_time_elapsed` |
|---|---|---|---:|---:|---:|
| Balanced (the default) | `ruptures` | | 10.0 | 0.25 | 1800 |
| High sensitivity, more change points | `ruptures` | | 5.0 | 0.15 | 900 |
| Low sensitivity, fewer change points | `ruptures` | | 20.0 | 0.35 | 3600 |
| Network monitoring in production | `ruptures` | `rbf` | 10.0 | 0.25 | |
| Production network monitoring, second variant | `ruptures` | `rbf` | 12.0 | 0.25 | 1800 |
| Real-time applications, fewer false positives | `ruptures` | `l2` | 15.0 | | |
| High-frequency RTT analysis | `ruptures` | `l2` | 8.0 | 0.2 | 300 |
| Noisy data, less sensitive | `ruptures` | | 20.0 | 0.3 | |
| Large datasets | `ruptures` | | higher | | |
| Research and analysis, more sensitive | `bcp` or `ruptures` | | | 0.2 | |
| Network research studies | `bcp` | | | 0.15 | 600 |

## Input standardization of `bcp`

`bcp_standardize: true` is the default in releases after 2.6. `bcp_standardize: false`
restores the raw input and reproduces the results of 2.6 and earlier.

**Why.** The detector's model is a Normal likelihood with a fixed Normal-Gamma prior on
each segment (`mu0 = 0`, `kappa0 = alpha0 = beta0 = 1`). The model expects segment means
near 0 and a noise variance near 1. Fed raw minimum RTT, what the detector finds depends
on the baseline level and on the unit, not on the size of a change relative to the noise.
It finds a 5-sigma step on a 5 ms baseline and misses the same step on a 50 ms baseline.
The same series in seconds gives almost no change points.

**What it does.** The detector runs on `(x - median) / scale`. `scale` is a robust
estimate of the noise around the current level: `1.4826 * MAD(first differences) /
sqrt(2)`. Congestion episodes do not inflate this estimate as they inflate the standard
deviation. For quantized and constant series the fallbacks are the MAD of the series, its
standard deviation, then 1. For this model the transformation is exactly an
empirical-Bayes choice of the prior's location and scale (`mu0 = median`,
`beta0 = scale²`) on the original series.

**What stays the same.** Adding a constant to the series or changing its unit leaves the
change points unchanged. Change point times, jump magnitudes, and everything else in the
results stay in the units of the data.

**What it costs.** The standardization itself costs under a millisecond. With the
standardized input the detector finds about three times as many change points. Up to
2.7.0 its run time also depended on the data. On 157 windows of 15 days (about 1,400
bins each) of the
[`estcarisimo/jitterbug-tslp-rtt`](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
dataset, the detection stage took 2.4 times the CPU time of the raw input (median 2.8 s
to 6.8 s, largest 6.8 s to 14.7 s, on a 4-core laptop). Peak memory was the same (about
100 MiB above the rest of the process at 1,440 bins).

Later releases compute the same probabilities without the detector's tables
(`offline_changepoint_marginals` of `bayesian-changepoint` 1.3.0). The run time no longer
depends on the data. On the same windows the stage takes a median of 0.46 s with the
standardized input and 0.44 s with the raw one, in under 20 MiB. See
[Cost of the Bayesian detector](EVALUATION.md#cost-of-the-bayesian-detector).

## Rust backend of `bcp` (experimental)

`bcp_backend: rust` runs the Bayesian detector in the Rust extension of
`bayesian-changepoint` instead of PyTorch. The default is `torch`. The option applies to
the `bcp` detector of `analyze` and `visualize`, and to both back ends of the
[online mode](ONLINE_MODE.md).

```yaml
change_point_detection:
  algorithm: bcp
  bcp_backend: rust
```

```bash
jitterbug analyze data.csv --algorithm bcp --bcp-backend rust
jitterbug stream --bcp-backend rust
```

**Requirements.** No PyPI release of `bayesian-changepoint` has the Rust backend, 1.3.1
included, so the `bcp` extra does not install it. Install the library and its extension
module from a checkout of
[its repository](https://github.com/hildensia/bayesian_changepoint_detection), with a
Rust toolchain:

```bash
pip install /path/to/bayesian_changepoint_detection
pip install /path/to/bayesian_changepoint_detection/rust/bcp-py
```

**No fallback.** With `bcp_backend: rust`, Jitterbug stops with an error when the
installed library has no `backend` argument or when the extension module is missing. It
never runs `torch` instead. The Rust backend runs on the CPU only, so `bcp_device` must
be `cpu`.

**Results.** On the paper dataset both backends report the same change points, the same
periods, and the same online events. The change point probabilities differ by at most
1.3e-12 in `analyze` and 6.9e-6 in the online mode, where PyTorch keeps the posterior in
float32. [Runtime across releases](PERFORMANCE.md#rust-backend-of-the-bayesian-library-experimental)
has the timings.

**Configuration dumps.** `bcp_backend` is left out of dumps while it is `torch`. Result
files and templates of runs that do not ask for `rust` keep the bytes they had.

## Write your own detector

1. Inherit from `BaseChangePointDetector`.
2. Implement the `detect()` method.
3. Return a list of `ChangePoint` objects.
4. Register the class in `ChangePointDetector._create_algorithm()`.

## Benchmark both detectors

`examples/algorithm_benchmark.py` runs both detectors with several configurations on
the bundled dataset and writes an HTML report.
