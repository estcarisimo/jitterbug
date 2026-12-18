# Evaluation

How well do Jitterbug's change point detection and congestion inference do on real data,
and what does the Bayesian detector cost as series grow? `tools/evaluation/` holds a
harness that measures both, the same way for every configuration, so a change to a detector
can be shown as a before and an after. It is tooling for the repository, not part of the
installed package.

The data is the Hugging Face dataset
[`estcarisimo/jitterbug-tslp-rtt`](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt):
115 series of raw RTT samples with one label per series and UTC day.

!!! warning "The labels are not ground truth"
    The labels are the output of another inference method (TSLP, Dhamdhere et al., SIGCOMM
    2018), one per day. They say whether that method called the day congested and how many
    15-minute intervals it found elevated, not where the changes are. Nothing here measures
    whether a change point is *correct*; the measures compare configurations with each
    other on the same days. [What each measure can show](#what-each-measure-can-and-cannot-show)
    has the details.

## Running it

```bash
uv sync --extra bcp --extra parquet
uv run python tools/evaluation/evaluate.py run             # everything
uv run python tools/evaluation/evaluate.py run --quick     # four series, about two minutes
```

The dataset is not in Git. The first run downloads it into `huggingface/dataset/data/`
with `huggingface/dataset/download.py`, at the revision pinned in
`huggingface/dataset/manifest.json`; every run checks the files against the digests of the
manifest. `--data FOLDER` reads another copy.

A run writes `evaluation-results/<label>.json` (every number, the per-day records, the
change points and congested periods of every window, the planted trials, the
configuration, the Jitterbug version and commit, the library versions) and
`evaluation-results/<label>.md` (the tables below). The label defaults to the commit.

### Configurations

`tools/evaluation/configs.yaml` names the configurations. Each one is a partial Jitterbug
configuration, with the package defaults for everything left out:

```yaml
bcp:
  change_point_detection: {algorithm: bcp}
  jitter_analysis: {method: jitter_dispersion}
ruptures-ks:
  change_point_detection: {algorithm: ruptures}
  jitter_analysis: {method: ks_test}
```

Add an entry, or pass your own file with `--configs`, to evaluate another threshold,
penalty, jitter method or any new option of `ChangePointDetectionConfig` or
`JitterAnalysisConfig`. `--only NAME` (repeatable) runs some of them.

### Another checkout, and before/after tables

The harness uses the public API only (`JitterbugConfig`, `JitterbugAnalyzer`,
`ChangePointDetector`, `DataLoader`), so the copy in one checkout can evaluate the code of
another:

```bash
git worktree add /tmp/jb-main main
uv run python tools/evaluation/evaluate.py run --jitterbug-src /tmp/jb-main/src --label before
uv run python tools/evaluation/evaluate.py run --label after
uv run python tools/evaluation/evaluate.py report \
    evaluation-results/before.json evaluation-results/after.json
```

`--jitterbug-src` puts that `src` folder first on the import path; the dependencies are
those of the environment the harness runs in. `report` prints the tables of several runs
with one row per run and configuration. Options that exist only in the newer checkout go in
a configuration that only the newer run uses (`--only`).

## The measures

Every measure is computed by `tools/evaluation/eval_scoring.py`, which knows nothing about
detectors: it gets change point epochs, congested periods and labels.

### Analysis windows

108 of the 115 series span 15 days (at most 1,440 fifteen-minute bins). Six are longer, up
to 284 days (23,770 bins). The Bayesian detector needs time and memory quadratic in the
number of bins ([Cost of the Bayesian detector](#cost-of-the-bayesian-detector)), so the
harness cuts **every series into consecutive windows of 15 days** from its first sample
(`--window-days`) and runs each configuration on each window independently; windows with
fewer than 192 bins (two days), which are the tails of long series, are dropped
(`--min-window-bins`). That gives 157 windows of 194 to 1,440 bins. Both detectors get the
same windows, so the comparison is fair, but for the six long series the result is not what
`jitterbug analyze` would give on the whole file: a detector's view of the series (the
prior of `bcp`, the penalty of `ruptures`) is that of 15 days, and a period cannot cross a
window boundary.

A window whose analysis raises an exception counts as reporting nothing and is listed in
the results (`failed windows`), so a crash cannot pass for a quiet series.

### (a) Planted changes: can a change of known size be detected?

Real series have no annotated changes, so the harness plants its own. A *host* is three
consecutive `no_congestion` days of one series with at least 95% of their bins: 288 bins of
real minimum RTT, at its real level and with its real noise. Hosts do not overlap; the
first of every series is taken, then the second, up to 40 (`--max-hosts`, at most
`--hosts-per-series` 2 from one series).

In each host one change is planted per run, by adding a constant to some of its values and
nothing else, so **the baseline level is preserved**:

- a *step* (every value from a position in the middle third on) or a *boxcar* (4 or 16
  bins, one or four hours, at least 6 hours from both ends);
- of height 2, 3, 5, 8, 12 or 20 times the host's noise scale σ (1.4826 times the median
  absolute deviation of its 288 values), or 1, 2, 5, 10, 15 or 20 ms;
- twice per height and shape, at positions drawn from a seeded generator that depends only
  on the host, so every configuration sees the same series.

Only the change point stage runs (`ChangePointDetector.detect`, with the package's own
filter). A rise is *detected* when a change point lies within 2 bins of it
(`--tolerance-bins`). Runs where the unchanged host already had a change point there are
left out. The tables give the share of detected rises per height; the JSON also has the
share of boxcars with both edges detected, and each trial with its host's level and σ.

Two configurations that share their change point settings (one detector with each jitter
method) share these runs and have the same numbers.

### (b) Change points on quiet days

Change points per `no_congestion` day (*CP / quiet day*), and the share of those days with
at least one (*CP FPR*). The planted table also gives the change points per day on the
unchanged hosts.

### (c) Day-level agreement with the labels

Positives are the `congestion` days, negatives the `no_congestion` days; `error` and
`insufficient_samples` days are excluded; `uncorrelated` and `near_side_congestion` days,
which have a real latency elevation that TSLP does not attribute to the link, are reported
apart as the share of flagged days. A day is flagged, at each of two stages:

- **final inference** (the primary measure): at least one of the day's minimum-RTT bins is
  inside a period that the whole pipeline inferred as congested;
- **change points**: at least one change point that day.

Precision, recall, F1 and the false positive rate follow. *Final R weighted by intervals*
weights each `congestion` day by its `congested_intervals`.

### (d) How much is detected at all

Change points per series-day (every day with data, labeled or not) and the number of
series without a single change point; the JSON lists them, and those among them that have
`congestion` days.

## What each measure can and cannot show

- **Planted changes** are the only measure with a known answer. They show whether a level
  change of a given size, on a real baseline with real noise, produces a change point, and
  how that depends on the size in ms and in noise units. They cannot show how a detector
  does on real congestion, whose shape is not a clean step, and the hosts are quiet by
  construction: in a series that also holds large events, a detector that scales its input
  by the spread of the whole series sees a planted change as smaller than it is here.
  Forty hosts of three days give 80 trials per cell, so differences of a few points are
  noise.
- **Change points on quiet days** are an upper bound on false alarms, not a count of them:
  a `no_congestion` day can hold a real level shift (a route change, an isolated step) that
  TSLP rightly does not call congestion.
- **Day-level agreement** compares two inference methods. A `congestion` day without any
  change point is a strong sign that something was missed when the label reports many
  elevated intervals; a flagged `no_congestion` day is not necessarily an error. Precision
  mostly reflects the base rate (two thirds of the scored days are `congestion`); recall
  and the false positive rate are the informative columns. The day is a coarse unit: one
  bin inside a congested period flags the whole day, and nothing checks that the period
  is at the right time of the day.
- **The final inference depends on more than the detector.** Jitterbug classifies the
  periods *between* change points, starting with the second one (the first has no previous
  period to compare with), and nothing before the first or after the last change point. A
  window with a single congestion episode therefore yields no congested period however
  well its two edges are detected, and a detector that reports more change points gives the
  inference more periods to classify. The final recall is bounded by the change point
  recall and is expected to be well below it.
- **Detections per series-day** describe behavior, not quality.
- Quick mode (`--quick`: two series with `congestion` days, two with a quiet stretch, a
  small planted grid) checks that the harness runs; its numbers are too few to compare
  anything.

<!-- BASELINE -->

<!-- PROFILE -->
