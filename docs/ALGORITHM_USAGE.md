# Running the detectors and jitter methods

How to select a change point detector and a jitter method from the command line, a
configuration file, and Python. To decide which detector to use, see
[Choosing a detector](ALGORITHM_SELECTION_GUIDE.md).

The examples use the bundled dataset, `examples/network_analysis/data/raw.csv`: a CSV
with epoch timestamps and RTT values, 47,163 RTT measurements.

## What you can select

| Option | Value | What it is | Needs |
|---|---|---|---|
| `--algorithm` | `ruptures` (default) | Fast and accurate detection with several models | Nothing |
| `--algorithm` | `bcp` | The Bayesian detector evaluated in the PAM 2022 paper | The `bcp` extra |
| `--method` | `jitter_dispersion` (default) | Analyzes changes in jitter variability | Nothing |
| `--method` | `ks_test` | Kolmogorov-Smirnov test, a statistical test of a distribution change | Nothing |

Install the extra from a clone (see [Installation](INSTALLATION.md)):

```bash
uv sync                    # ruptures only
uv sync --extra bcp        # + the Bayesian detector (bayesian-changepoint, pulls in torch)
uv sync --extra all        # every optional back end
```

## Command line

```bash
# Defaults: ruptures and jitter_dispersion
jitterbug analyze examples/network_analysis/data/raw.csv

# Any detector with any method
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --method ks_test
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --method jitter_dispersion
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --method ks_test

# Custom threshold
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --threshold 0.15
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --threshold 0.2

# High sensitivity
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --threshold 0.1
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --threshold 0.1

# Low sensitivity
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --threshold 0.5 --method ks_test
```

To try the experimental five-bin threshold of `bcp` with `analyze` or `visualize`, see
[Bayesian profiles](BAYESIAN_PROFILES.md#offline-analysis).

### Save results and control logging

```bash
# Save as JSON
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --output results.json

# Save as CSV
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --output results.csv

# Save as Parquet
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --output results.parquet

# Detailed logging
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm ruptures --verbose

# Quiet output
jitterbug analyze examples/network_analysis/data/raw.csv \
    --algorithm bcp --quiet
```

`jitterbug --help` lists the commands and `jitterbug analyze --help` lists every option.

## Configuration file

`jitterbug config --template --output algorithm_config.yaml` writes a configuration
template. These two files set the detector and the jitter method:

```yaml
# ruptures_config.yaml
change_point_detection:
  algorithm: "ruptures"
  threshold: 0.25
  min_time_elapsed: 1800
  ruptures_model: "rbf"
  ruptures_penalty: 10.0

jitter_analysis:
  method: "jitter_dispersion"
  threshold: 0.25
  moving_average_order: 6
  moving_iqr_order: 4

output_format: "json"
verbose: true
```

```yaml
# bayesian_config.yaml
change_point_detection:
  algorithm: "bcp"
  threshold: 0.2
  min_time_elapsed: 1800

jitter_analysis:
  method: "ks_test"
  threshold: 0.25
  significance_level: 0.05

output_format: "json"
verbose: true
```

```bash
jitterbug analyze examples/network_analysis/data/raw.csv --config ruptures_config.yaml
jitterbug analyze examples/network_analysis/data/raw.csv --config bayesian_config.yaml
```

## Python API

`JitterbugConfig()` alone gives the defaults, `ruptures` and `jitter_dispersion`. Set the
detector in `ChangePointDetectionConfig` and the jitter method in `JitterAnalysisConfig`:

```python
from jitterbug import JitterbugAnalyzer, JitterbugConfig
from jitterbug.models import ChangePointDetectionConfig, JitterAnalysisConfig

# ruptures with jitter dispersion
config = JitterbugConfig(
    change_point_detection=ChangePointDetectionConfig(
        algorithm="ruptures",
        threshold=0.25,
        ruptures_model="rbf",
        ruptures_penalty=10.0
    ),
    jitter_analysis=JitterAnalysisConfig(
        method="jitter_dispersion",
        threshold=0.25
    )
)

analyzer = JitterbugAnalyzer(config)
results = analyzer.analyze_from_file('examples/network_analysis/data/raw.csv')
```

For `bcp` with the KS test, build the configuration this way instead:

```python
config = JitterbugConfig(
    change_point_detection=ChangePointDetectionConfig(
        algorithm="bcp",
        threshold=0.2
    ),
    jitter_analysis=JitterAnalysisConfig(
        method="ks_test",
        significance_level=0.05
    )
)
```

To compare every detector with every method:

```python
from jitterbug import JitterbugAnalyzer, JitterbugConfig
from jitterbug.models import ChangePointDetectionConfig, JitterAnalysisConfig

algorithms = ['ruptures', 'bcp']
methods = ['jitter_dispersion', 'ks_test']

results = {}

for algorithm in algorithms:
    for method in methods:
        print(f"Testing {algorithm} + {method}...")

        config = JitterbugConfig(
            change_point_detection=ChangePointDetectionConfig(
                algorithm=algorithm,
                threshold=0.25
            ),
            jitter_analysis=JitterAnalysisConfig(
                method=method,
                threshold=0.25
            )
        )

        analyzer = JitterbugAnalyzer(config)
        result = analyzer.analyze_from_file('examples/network_analysis/data/raw.csv')

        results[f"{algorithm}_{method}"] = result

        summary = analyzer.get_summary_statistics(result)
        print(f"  Congested periods: {summary['congested_periods']}")
        print(f"  Congestion ratio: {summary['congestion_ratio']:.2%}")
        print()
```

## Which jitter method

| | Jitter dispersion | Kolmogorov-Smirnov test |
|---|---|---|
| Best for | Network congestion detection | General detection of a distribution change |
| Strength | Designed for network measurements | A general, well-established statistical test |
| Weakness | Less general than statistical tests | May be less sensitive to network-specific patterns |
| Use when | You analyze network RTT data | You want general change detection |

## Expected runtime and results on the example dataset

| Detector | Method | Runtime (CLI, median) | Peak memory | Periods / congested |
|----------|--------|----------------------:|------------:|--------------------:|
| ruptures | KS test | 1.32 s | ~255 MiB | 22 / 11 |
| ruptures | Jitter dispersion | 1.21 s | ~255 MiB | 22 / 11 |
| BCP | KS test | 2.95 s | ~470 MiB | 28 / 14 |
| BCP | Jitter dispersion | 2.64 s | ~470 MiB | 28 / 14 |

Jitterbug 2.3.0 on an Apple M1, Python 3.12, whole `jitterbug analyze` command including
start-up, 5 runs. The KS test itself takes about 0.13 s and jitter dispersion 0.03 s.
About 1 s of each run is Python start-up and imports (PyTorch for BCP).

Since `bcp_standardize` (after 2.6) BCP gives 35 periods / 15 congested on this dataset,
at the same cost. 28 / 14 is the raw detector input of the measured release. See
[Input standardization](ALGORITHM_SELECTION_GUIDE.md#input-standardization-of-bcp) for
the option and [Runtime across releases](PERFORMANCE.md) for the method and for earlier
releases.

## Troubleshooting

| Problem | Fix |
|---|---|
| Algorithm not found | Install the extra: `uv sync --extra bcp` (the Bayesian detector, bayesian-changepoint + torch) |
| Memory issues | Reduce the dataset size, or use `--algorithm ruptures` for lower memory usage |
| Slow | Use `--algorithm ruptures` for the fastest results |
