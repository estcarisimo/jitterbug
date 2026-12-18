# Change Point Detection Algorithm Selection Guide

This guide helps users select the most appropriate change point detection algorithm for network measurement time series analysis. All algorithms are specifically designed and tuned for RTT (Round-Trip Time) measurements and network congestion detection.

## 📊 Available Algorithms

### 1. Ruptures (Default - Recommended)
**Algorithm**: `ruptures`

**Description**: State-of-the-art change point detection using the ruptures library with multiple kernel functions.

**Strengths**:
- Fast and accurate
- Multiple kernel options (RBF, L1, L2, Normal)
- Well-tested and maintained
- Good performance on various data types
- Configurable penalty parameters

**Best for**:
- Network monitoring in production environments
- Large RTT datasets (>1000 measurements)
- Real-time congestion detection
- When you need reliable, fast results for network analysis

**Configuration**:
```yaml
change_point_detection:
  algorithm: "ruptures"
  threshold: 0.25
  ruptures_model: "rbf"    # Options: "rbf", "l1", "l2", "normal"
  ruptures_penalty: 10.0   # Higher = fewer change points
```

**CLI Usage**:
```bash
jitterbug analyze data.csv --algorithm ruptures --threshold 0.25
```

### 2. Bayesian Change Point (BCP)
**Algorithm**: `bcp`

**Description**: Classical Bayesian approach using Student-t likelihood and constant priors.

**Strengths**:
- Probabilistic framework
- Good theoretical foundation
- Handles uncertainty well
- Works well with small datasets

**Weaknesses**:
- Slower than ruptures
- Requires external dependency
- Less configurable

**Best for**:
- Network research and analysis
- When you need probabilistic confidence in congestion detection
- Small to medium RTT datasets (<500 measurements)
- Academic studies requiring theoretical interpretability

**Configuration**:
```yaml
change_point_detection:
  algorithm: "bcp"
  threshold: 0.25
  min_time_elapsed: 1800
  bcp_standardize: true   # default; false = raw input, as in 2.6 and earlier
```

**CLI Usage**:
```bash
jitterbug analyze data.csv --algorithm bcp --threshold 0.25
```

**Input standardization (`bcp_standardize`)**: the detector's model is a Normal likelihood
with a fixed Normal-Gamma prior on each segment (`mu0 = 0`, `kappa0 = alpha0 = beta0 = 1`):
it expects segment means near 0 and a noise variance near 1. Fed raw minimum RTT, what it
detects depends on the baseline level and on the unit, not on the size of a change relative
to the noise: a 5-sigma step that it finds on a 5 ms baseline it misses on a 50 ms one, and
the same series in seconds gives almost no change points. Releases after 2.6 therefore run the detector
on `(x - median) / scale`, where `scale` is a robust estimate of the noise around the
current level: `1.4826 * MAD(first differences) / sqrt(2)`, which congestion episodes do not
inflate as they inflate the standard deviation (fallbacks for quantized and constant
series: the MAD of the series, its standard deviation, then 1). For this model the
transformation is exactly an empirical-Bayes choice of the prior's location and scale
(`mu0 = median`, `beta0 = scale²`) on the original series. Adding a constant to the series or
changing its unit leaves the change points unchanged; change point times, jump magnitudes
and everything else in the results stay in the units of the data. `bcp_standardize: false`
restores the raw input; results of 2.6 and earlier are reproduced with it.

The standardization itself costs under a millisecond, but the detector's run time depends
on the data and it now finds about three times as many change points: on 157 windows of 15
days (about 1,400 bins each) of the
[`estcarisimo/jitterbug-tslp-rtt`](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
dataset the detection stage takes 2.4 times the CPU time of the raw input (median 2.8 s to
6.8 s, largest 6.8 s to 14.7 s, on a 4-core laptop). Peak memory is the same (about 100 MiB
above the rest of the process at 1,440 bins).

That is the cost up to 2.7.0. Later releases compute the same probabilities without the
detector's tables (`offline_changepoint_marginals` of `bayesian-changepoint` 1.3.0): the
run time no longer depends on the data, and on the same windows the stage takes a median of
0.46 s with the standardized input and 0.44 s with the raw one, in under 20 MiB. See
[Evaluation](EVALUATION.md#cost-of-the-bayesian-detector).

## 🎯 Algorithm Selection Matrix

| Criteria | Ruptures | BCP |
|----------|----------|-----|
| **Speed** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Accuracy** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Ease of Use** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Interpretability** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Configurability** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Memory Usage** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Dependencies** | ⭐⭐⭐⭐ | ⭐⭐⭐ |

## 🔍 Detailed Algorithm Comparison

### Performance Characteristics

| Algorithm | Time Complexity | Space Complexity | Min RTT Points |
|-----------|----------------|------------------|----------------|
| Ruptures | O(n log n) | O(n) | 10 |
| BCP | O(n²) | O(n) | 5 |

### Parameter Sensitivity

#### Ruptures Parameters
- **ruptures_model**:
  - `"rbf"`: Radial Basis Function (default, good for most cases)
  - `"l1"`: L1 norm (good for sparse changes)
  - `"l2"`: L2 norm (good for gradual changes)
  - `"normal"`: Normal distribution (good for Gaussian data)
- **ruptures_penalty**: Controls number of change points (1-100, default: 10)

#### BCP Parameters
- **threshold**: Detection sensitivity (0.01-0.5, default: 0.25)
- **min_time_elapsed**: Minimum time between change points (seconds)
- **bcp_standardize**: Standardize the detector's input with its median and a robust
  noise scale (default: `true`); `false` feeds it the raw minimum RTT

## 📈 Use Case Recommendations

### Network Monitoring (Production)
**Recommended**: Ruptures with RBF kernel
```yaml
change_point_detection:
  algorithm: "ruptures"
  ruptures_model: "rbf"
  ruptures_penalty: 10.0
  threshold: 0.25
```

### Research & Analysis
**Recommended**: BCP for interpretability, Ruptures for speed
```yaml
change_point_detection:
  algorithm: "bcp"  # or "ruptures"
  threshold: 0.2    # More sensitive for research
```

### Real-time Applications
**Recommended**: Ruptures with L2 kernel
```yaml
change_point_detection:
  algorithm: "ruptures"
  ruptures_model: "l2"
  ruptures_penalty: 15.0  # Fewer false positives
```

### Noisy Data
**Recommended**: Ruptures with a higher penalty
```yaml
change_point_detection:
  algorithm: "ruptures"
  ruptures_penalty: 20.0
  threshold: 0.3      # Less sensitive
```

## 🛠️ Configuration Examples

### High Sensitivity (Detect More Change Points)
```yaml
change_point_detection:
  algorithm: "ruptures"
  threshold: 0.15
  ruptures_penalty: 5.0
  min_time_elapsed: 900  # 15 minutes
```

### Low Sensitivity (Detect Fewer Change Points)
```yaml
change_point_detection:
  algorithm: "ruptures"
  threshold: 0.35
  ruptures_penalty: 20.0
  min_time_elapsed: 3600  # 1 hour
```

### Balanced Configuration (Default)
```yaml
change_point_detection:
  algorithm: "ruptures"
  threshold: 0.25
  ruptures_penalty: 10.0
  min_time_elapsed: 1800  # 30 minutes
```

## 🎮 Interactive Selection

### Quick Selection Questions

1. **What's your primary goal?**
   - Fast, reliable detection → **Ruptures**
   - Research/interpretability, or reproducing the paper → **BCP**

2. **What's your RTT dataset size?**
   - Small (<100 measurements) → **BCP**
   - Medium (100-1000 measurements) → **Ruptures**
   - Large (>1000 measurements) → **Ruptures**

3. **What's your tolerance for false positives?**
   - Low (prefer fewer detections) → Higher penalty/threshold
   - High (prefer more detections) → Lower penalty/threshold

4. **What are your computational resources?**
   - Limited → **Ruptures**
   - A few seconds of CPU per series is fine → **BCP**

### Decision Tree

```
RTT Dataset Size?
├── Small (<100 measurements) → BCP
├── Medium (100-1000 measurements)
│   ├── Need interpretability? → BCP
│   └── Need speed? → Ruptures
└── Large (>1000 measurements)
    ├── Reproducing the paper? → BCP (under ten seconds for 1 500 points on CPU)
    └── Production monitoring? → Ruptures
```

## 💡 Best Practices

### General Guidelines
1. **Start with Ruptures**: It's fast, accurate, and well-tested
2. **Use BCP for research**: When you need theoretical grounding
3. **Adjust sensitivity**: Start with defaults, then fine-tune

### Performance Optimization
1. **Large datasets**: Use Ruptures with higher penalty
2. **Real-time**: Use Ruptures with L2 kernel
3. **Batch processing**: Any algorithm works well
4. **Memory constraints**: Use BCP or Ruptures

### Troubleshooting
1. **Too many change points**: Increase penalty/threshold
2. **Too few change points**: Decrease penalty/threshold
3. **Inconsistent results**: Check data quality and preprocessing
4. **Slow performance**: Switch to Ruptures or increase min_time_elapsed

## 📊 Example Configurations for Network Scenarios

### Production Network Monitoring
```yaml
change_point_detection:
  algorithm: "ruptures"
  ruptures_model: "rbf"
  ruptures_penalty: 12.0
  threshold: 0.25
  min_time_elapsed: 1800  # 30 minutes
```

### High-Frequency RTT Analysis
```yaml
change_point_detection:
  algorithm: "ruptures"
  ruptures_model: "l2"
  ruptures_penalty: 8.0
  threshold: 0.2
  min_time_elapsed: 300  # 5 minutes
```

### Network Research Studies
```yaml
change_point_detection:
  algorithm: "bcp"
  threshold: 0.15
  min_time_elapsed: 600  # 10 minutes
```

## 🔬 Advanced Topics

### Custom Algorithm Development
For advanced users who want to implement custom algorithms:

1. Inherit from `BaseChangePointDetector`
2. Implement the `detect()` method
3. Return list of `ChangePoint` objects
4. Register in `ChangePointDetector._create_algorithm()`

### Algorithm Evaluation
`examples/algorithm_benchmark.py` runs both detectors with several configurations on
the bundled dataset and writes an HTML report.

This guide should help you select the most appropriate algorithm for your specific use case and data characteristics.
