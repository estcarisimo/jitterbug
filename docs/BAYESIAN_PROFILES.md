# Bayesian profiles

For streaming, start with `bocpd-balanced` if you want fewer flags on quiet days.
Try `bocpd-f1` if you care more about detecting congested days. For offline analysis,
`bcp-local` is experimental. All three require `pip install "jitterbug-inference[bcp]"`.
Existing configurations keep their behavior.

## Try a profile

Save a configuration and replay a recording before using it with a live stream.

```bash
jitterbug config --profile bocpd-balanced --output balanced.yaml
jitterbug replay examples/network_analysis/data/raw.csv --config balanced.yaml
```

Use the same `--config balanced.yaml` with [`jitterbug stream`](ONLINE_MODE.md).
The file contains every setting. If you already have a configuration, copy only the
settings you need from the table below to preserve your input mapping and jitter method.

In Python, `JitterbugConfig.from_profile` returns an ordinary configuration you can edit.

```python
from jitterbug.models import JitterbugConfig

config = JitterbugConfig.from_profile("bocpd-balanced")
config.streaming.hazard_lambda = 75
```

## Streaming

Both profiles use Bayesian online change point detection (BOCPD) with the MAP rule
on 15-minute minimum RTTs in milliseconds. A smaller `streaming.prior_kappa` lets
the segment mean vary more. `streaming.hazard_lambda` sets the expected run length
in observed bins. The probability of a change at each step is its reciprocal.

| Profile | `prior_kappa` | `hazard_lambda` | Congested days flagged | Quiet days flagged | F1 |
|---|---:|---:|---:|---:|---:|
| BOCPD default | 1 | 50 | 794 | 112 | 0.870 |
| `bocpd-balanced` | 0.01 | 100 | 805 | 87 | 0.889 |
| `bocpd-f1` | 0.01 | 25 | 825 | 105 | 0.892 |

Compared with `bocpd-balanced`, `bocpd-f1` flagged 20 more congested days and
18 more quiet days. Check both counts on your own recordings before choosing.
Changing bin width or enabling standardization changes the meaning of these settings.

## Offline analysis

By default, offline BCP accepts a candidate when its posterior probability exceeds
0.25. The experimental `bcp-local` profile looks for evidence spread across
nearby bins. It requires both a point probability above 0.01 and a local sum above 0.5.

```bash
jitterbug config --profile bcp-local --output local.yaml
jitterbug analyze examples/network_analysis/data/raw.csv --config local.yaml
```

For a single run, use `--algorithm bcp --threshold 0.01 --bcp-mass-threshold 0.5`
with `analyze` or `visualize`. The sum includes the candidate and up to two observed
bins on each side. Gaps can stretch that time span. The sum is an expected count
and can exceed one. The original point probability still determines confidence and
which of two nearby candidates survives the spacing rule.

| Offline setting | Congested days flagged | Quiet days flagged | F1 | Change points |
|---|---:|---:|---:|---:|
| BCP default | 814 | 58 | 0.909 | 6,224 |
| `bcp-local` | 831 | 61 | 0.918 | 7,986 |
| Local sum with `threshold: 0` | 836 | 63 | 0.920 | 10,566 |

Lowering the point threshold to zero added 2,580 change points for five more
congested days. More boundaries can split a single episode into several periods.
Leave `change_point_detection.bcp_mass_threshold` unset to disable the sum.

## How to read the scores

We compared the final inference with TSLP on 115 series in 157 windows of up to
15 days using jitter dispersion. TSLP labeled 919 series-days congested and 472
quiet. Jitterbug flags a day if any bin falls in a congested period. F1 measures
agreement with another method. It cannot verify episode boundaries or reporting delay.

We explored these settings on the same dataset. [Group validation](EVALUATION.md#holding-out-networks-or-monitors)
measures how profile selection varies across networks and monitors. A new dataset
would give a stronger test of how well the profiles transfer.

Using the three candidates in each table, we chose the highest F1 on all groups
except one and scored only that group. We repeated this for every group with
scored days. One of the 20 monitors had no scored days.

| Held out | Streaming F1 | Offline F1 |
|---|---:|---:|
| Each of 20 neighboring networks | 0.887 | 0.917 |
| Each of 19 monitors | 0.886 | 0.916 |

In both splits, training selected `bocpd-f1` in all but one fold. The remaining
fold selected `bocpd-balanced`. These pooled scores describe the selection rule.
They can be lower than the score for a single profile chosen after seeing all days.

## Why keep the offline model?

In a separate experiment on the same windows, we tested `NormalKnownVariance`
with unit noise variance on standardized RTTs, prior mean zero, prior variance 100
and point threshold 0.25. Final F1 fell to 0.886 from 0.909 with the current
Student's t model. The profiles use the existing `bayesian-changepoint` API.
Jitterbug applies the local sum after the library returns the marginal probabilities.
