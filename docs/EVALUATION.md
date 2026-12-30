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

### Holding out networks or monitors

To compare the [Bayesian profiles](BAYESIAN_PROFILES.md), run the detectors once.
Then reuse the saved days to change the grouping.

```bash
uv run python tools/evaluation/evaluate.py run --configs tools/evaluation/bayesian.yaml \
    --skip-planted --label profiles
uv run python tools/evaluation/evaluate.py cross-validate evaluation-results/profiles.json \
    --mode online --group-by neighbor_id
uv run python tools/evaluation/evaluate.py cross-validate evaluation-results/profiles.json \
    --mode online --group-by monitor_id
```

Use `--mode offline` for the offline candidates. The command checks `series.parquet`
against the same pinned dataset revision as the results. Use `--data FOLDER` on both
commands if the files live elsewhere.

Each fold holds out all series of one neighboring network or one monitor. The other
groups choose the configuration with the highest day-level F1 for final inference.
The first tied configuration in the results file wins. The JSON gives each candidate's
training F1, the winner and its held-out scores. The pooled score counts every scored
series-day once across folds. Only `congestion` and `no_congestion` days count.

The comparison requires matching labels and days, no failed windows in the chosen
mode and at least two groups with congestion days. Holding out a network can leave
the same monitor on both sides of the split, and vice versa.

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

### Online back ends

A configuration with a `streaming` section is *online*: instead of analyzing a window in
one call, the harness replays it sample by sample through the back end that section names
(`jitterbug.streaming.replay`) and scores what the replay emitted.

```yaml
online-bocpd:
  streaming: {backend: bocpd}
  jitter_analysis: {method: jitter_dispersion}
online-bocpd-std:
  streaming: {backend: bocpd, standardize: true}
  jitter_analysis: {method: jitter_dispersion}
```

- The change points are the `change_point` events, with revisions applied and without the
  stream start, which every replay reports. The congested periods are the final verdicts
  that are congested. Provisional verdicts are not scored.
- Planted changes go through the back end as one sample per bin, so its minimum-RTT bins
  are the planted values.
- A table gives when events were reported: from a change point to the sample that reported
  it, from the end of a period to its final verdict, and how many final verdicts came more
  than 6 hours late.
- Each window starts a new stream, so the first period of every window is the baseline and
  a warm-up (`streaming.standardize_warmup_bins`) is spent once per window.

Every run also reports the seconds each window took. With `--fresh-processes` each window
and host runs in its own process, and the table adds the peak resident memory of that
process (the interpreter and the libraries included).

`configs.yaml` leaves the `window` back end out, because it reruns the offline pipeline
hundreds of times per window (about 2 CPU minutes per window, and as much per planted
host). Put it in your own file to evaluate it:

```yaml
online-window:
  streaming: {backend: window, rerun_every_bins: 4}
  change_point_detection: {algorithm: bcp}
  jitter_analysis: {method: jitter_dispersion}
```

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

109 of the 115 series span at most 15 days (about 1,440 fifteen-minute bins). Six are longer, up
to 284 days (23,770 bins). The Bayesian detector needs time and memory quadratic in the
number of bins ([Cost of the Bayesian detector](#cost-of-the-bayesian-detector)), so the
harness cuts **every series into consecutive windows of 15 days** from its first sample
(`--window-days`) and runs each configuration on each window independently.

- Windows with fewer than 192 bins (two days), which are the tails of long series, are
  dropped (`--min-window-bins`). That gives 157 windows of 194 to 1,441 bins.
- Both detectors get the same windows, so the comparison is fair.
- For the six long series the result is not what `jitterbug analyze` would give on the
  whole file. A detector's view of the series (the prior of `bcp`, the penalty of
  `ruptures`) is that of 15 days, and a period cannot cross a window boundary.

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
at least one (*CP quiet flagged*). The planted table also gives the change points per day on the
unchanged hosts.

### (c) Day-level agreement with the labels

The scores compare Jitterbug's days with TSLP's on the `congestion` and `no_congestion`
days; `error` and
`insufficient_samples` days are excluded; `uncorrelated` and `near_side_congestion` days,
which have a real latency elevation that TSLP does not attribute to the link, are reported
apart as the share of flagged days. A day is flagged, at each of two stages:

- **final inference** (the primary measure): at least one of the day's minimum-RTT bins is
  inside a period that the whole pipeline inferred as congested;
- **change points**: at least one change point that day.

Every score is agreement with TSLP, not accuracy. The tables keep the usual names with
these meanings: *P* (precision) is the share of the flagged days that TSLP labels
`congestion`; *R* (recall) is the share of the TSLP `congestion` days that are flagged; *F1*
is their harmonic mean; *quiet flagged* is the share of the TSLP `no_congestion` days that
are flagged (`false_positive_rate` in the JSON file). A day on which the two methods
disagree is a disagreement, not an error of either. *Final R weighted by intervals* weights
each `congestion` day by its `congested_intervals`.

### (d) How much is detected at all

Change points per series-day (every day with data, labeled or not) and the number of
series without a single change point; the JSON lists them, and those among them that have
`congestion` days.

### An annotated benchmark for the online detector (TCPD)

The dataset's labels do not say where changes are. The Turing Change Point Dataset (van den
Burg and Williams, 2020) does: real series, not RTT, with the change points five annotators
marked. `tools/evaluation/tcpd_online.py` runs the online configurations on its univariate
series and scores them with TCPDBench's F1 (margin 5) and covering metrics. The loader and
the metrics are those of the benchmark of the `bayesian-changepoint` repository, whose
`benchmarks` folder the script takes as an argument (it is not part of the installed
package):

```bash
git clone https://github.com/estcarisimo/bayesian_changepoint_detection
uv run python tools/evaluation/tcpd_online.py \
    --benchmarks bayesian_changepoint_detection/benchmarks \
    --only online-bocpd --only online-bocpd-std
```

Each series runs twice: as TCPDBench's loader gives it (zero mean, unit variance) and in
its own unit. The table reports the mean scores and the number of series whose reported
locations differ from the first configuration's. The scores say how the detector's settings
behave on annotated changes of other kinds of series, not how Jitterbug infers congestion.

## What each measure can and cannot show

- **Planted changes** are the only measure with a known answer. They show whether a level
  change of a given size, on a real baseline with real noise, produces a change point, and
  how that depends on the size in ms and in noise units. They cannot show how a detector
  does on real congestion, whose shape is not a clean step, and the hosts are quiet by
  construction: in a series that also holds large events, a detector that scales its input
  by the spread of the whole series sees a planted change as smaller than it is here.
  Forty hosts of three days give at most 80 trials per cell (a trial is dropped for a
  configuration that already reports a change point there without the planted change), so
  differences of a few points are noise.
- **Change points on quiet days** are an upper bound on spurious detections, not a count
  of them:
  a `no_congestion` day can hold a real level shift (a route change, an isolated step) that
  TSLP rightly does not call congestion.
- **Day-level agreement** compares two inference methods. A `congestion` day without any
  change point is a strong sign that something was missed when the label reports many
  elevated intervals; a flagged `no_congestion` day is a disagreement with TSLP, not
  necessarily an error. P mostly reflects the base rate (two thirds of the scored days are
  `congestion`); R and *quiet flagged* are the informative columns. The day is a coarse unit: one
  bin inside a congested period flags the whole day, and nothing checks that the period
  is at the right time of the day.
- **The final inference depends on more than the detector.** Jitterbug classifies the
  periods *between* change points, starting with the second one (the first has no previous
  period to compare with), and nothing before the first or after the last change point. A
  window with a single congestion episode therefore yields no congested period however
  well its two edges are detected, and a detector that reports more change points gives the
  inference more periods to classify. The two R columns are not nested: a day inside a long
  congested period is flagged at the final stage without holding a change point.
- **Detections per series-day** describe behavior, not quality.
- Quick mode (`--quick`: two series with `congestion` days, two with a quiet stretch, a
  small planted grid) checks that the harness runs; its numbers are too few to compare
  anything.

## Baseline

Measured at `98378ea`, the change that made the standardized input the default of `bcp`
(`change_point_detection.bcp_standardize`; Jitterbug 2.6.0, `bayesian-changepoint` 1.2.2,
`ruptures` 1.1.10, Python 3.12), dataset `v1.0.0`: 115 series in 157 windows, 919
`congestion` and 472 `no_congestion` days scored (four `congestion` days fall outside the
windows). These are measurements of one commit; regenerate them with the command of
[Running it](#running-it) instead of editing them.

```bash
uv run python tools/evaluation/evaluate.py run --label main
```

### Agreement with the labels

| configuration | final P | final R | final F1 | final quiet flagged | CP R | CP quiet flagged | CP / series-day | CP / quiet day | series with 0 CP |
|---|---|---|---|---|---|---|---|---|---|
| bcp | 0.922 | 0.890 | 0.906 | 0.146 | 0.973 | 0.206 | 2.81 | 0.67 | 0 of 115 |
| bcp-ks | 0.953 | 0.503 | 0.658 | 0.049 | 0.973 | 0.206 | 2.81 | 0.67 | 0 of 115 |
| ruptures | 0.914 | 0.610 | 0.732 | 0.112 | 0.679 | 0.280 | 0.86 | 0.42 | 4 of 115 |
| ruptures-ks | 0.945 | 0.428 | 0.589 | 0.049 | 0.679 | 0.280 | 0.86 | 0.42 | 4 of 115 |

| configuration | uncorrelated: final | uncorrelated: CP | near side: final | near side: CP | final R weighted by intervals |
|---|---|---|---|---|---|
| bcp | 0.765 | 0.922 | 0.526 | 0.947 | 0.941 |
| bcp-ks | 0.239 | 0.922 | 0.368 | 0.947 | 0.558 |
| ruptures | 0.312 | 0.382 | 0.439 | 0.772 | 0.747 |
| ruptures-ks | 0.207 | 0.382 | 0.211 | 0.772 | 0.502 |

- With the default jitter method `bcp` flags 89% of the TSLP `congestion` days and
  `ruptures` 61% (F1 0.906 and 0.732). `bcp` reports a change point on 21% of the quiet
  days and `ruptures` on 28%, and the final inference flags 14.6% and 11.2% of them.
- `bcp` leaves one TSLP `congestion` day in nine unflagged, and 3% of them hold no change
  point; `ruptures` leaves four in ten unflagged, and three in ten hold no change point.
- `bcp` reports a change point in every series; `ruptures` reports nothing in 4 (`s042`,
  `s060`, `s086`, `s093`), one of which has `congestion` days (`s086`).
- `bcp` reports 2.81 change points per series-day, three times as many as `ruptures`, and
  its final inference flags 77% of the `uncorrelated` days (`ruptures`: 31%). Those days
  are left out of the scores because TSLP itself does not decide on them.
- The KS test is the stricter jitter method with both detectors: it loses 39 points of
  final R with `bcp` and 18 with `ruptures`, and flags a third (`bcp`) or less than half
  (`ruptures`) as many quiet days.
- With the raw input (`bcp_standardize: false`, the behavior up to 2.6.0; measured at
  `9691005`) the `bcp` row was 0.943, 0.595, 0.730, 0.070, 0.689, 0.087, 0.97, 0.18, with
  no change point in 8 series, and the `bcp-ks` row 0.973, 0.465, 0.629, 0.025.

### Long periods

The tables above were measured with one latency jump threshold, 0.5 ms, for every period.
With `bcp`, 11 of the 69 flagged `no_congestion` days came from two periods of 171.75 h and
115 h whose mean minimum RTT rose by 0.77 ms and 1.54 ms (issue 110): the jump test looked
at neither the noise nor the length of a period. Since then a period longer than
`latency_jump.long_period_hours` (48) needs a rise of more than
`latency_jump.long_period_threshold` (2 ms). Same data, same windows, with the code of
`71e081d`; the
*before* rows are the rows above, which `long_period_threshold: null` reproduces:

| configuration | | final P | final R | final F1 | final quiet flagged | flagged `congestion` days (of 919) | flagged `no_congestion` days (of 472) | uncorrelated: final | near side: final | final R weighted by intervals |
|---|---|---|---|---|---|---|---|---|---|---|
| bcp | before | 0.922 | 0.890 | 0.906 | 0.146 | 818 | 69 | 0.765 | 0.526 | 0.941 |
| bcp | after | 0.933 | 0.886 | 0.909 | 0.123 | 814 | 58 | 0.759 | 0.526 | 0.934 |
| bcp-ks | before | 0.953 | 0.503 | 0.658 | 0.049 | 462 | 23 | 0.239 | 0.368 | 0.558 |
| bcp-ks | after | 0.953 | 0.503 | 0.658 | 0.049 | 462 | 23 | 0.233 | 0.368 | 0.558 |
| ruptures | before | 0.914 | 0.610 | 0.732 | 0.112 | 561 | 53 | 0.312 | 0.439 | 0.747 |
| ruptures | after | 0.933 | 0.606 | 0.735 | 0.085 | 557 | 40 | 0.274 | 0.439 | 0.747 |
| ruptures-ks | before | 0.945 | 0.428 | 0.589 | 0.049 | 393 | 23 | 0.207 | 0.211 | 0.502 |
| ruptures-ks | after | 0.951 | 0.425 | 0.588 | 0.042 | 391 | 20 | 0.181 | 0.211 | 0.501 |

- The change points are the same in every window, so the change point columns and the
  planted changes do not move: only the jump test of the inference stage changed.
- With `bcp` the rule changes the jump test of 6 of 5,906 periods (69 are longer than
  48 h), and 4 of the 6 were congested. The two periods of issue 110 are no longer
  congested, which takes their 11 `no_congestion` days out, and with them the 4
  `congestion` days that TSLP labels inside the same two periods. A third period (72 h,
  1.86 ms) held 3 `uncorrelated` days; the fourth (132 h, 1.25 ms) changes no day.
- With `ruptures`, whose periods are longer (172 of 1,607 are longer than 48 h), it changes
  14 periods: 13 `no_congestion` days and 4 `congestion` days are no longer flagged.
- With the raw detector input (`bcp_standardize: false`) it costs 5 `congestion` days
  (547 to 542 of 919) and no `no_congestion` day (33).
- A day inside a long period is either all flagged or not at all: the day is too coarse a
  unit to tell which of the two methods is right on the `congestion` days of a flat week.

The rule was chosen among three families by replaying the inference stage on the periods
of every window. Days no longer flagged, `congestion` and `no_congestion`, against the
single 0.5 ms threshold:

| jump test | bcp | ruptures | ruptures-ks | bcp, raw input |
|---|---|---|---|---|
| every period: more than 1 noise scale of the series | 25 and 7 | 13 and 12 | 3 and 4 | 13 and 0 |
| every period: more than 2 noise scales | 63 and 15 | 60 and 30 | 30 and 10 | 26 and 1 |
| every period: more than 2% of the previous period's mean | 9 and 7 | 1 and 12 | 0 and 11 | 7 and 0 |
| every period: more than 1 ms | 9 and 8 | 1 and 17 | 0 and 11 | 9 and 0 |
| periods over 48 h: more than 1.5 noise scales | 4 and 11 | 17 and 10 | 8 and 0 | 6 and 0 |
| periods over 48 h: more than 4% of the previous mean | 4 and 11 | 7 and 9 | 0 and 3 | 5 and 0 |
| **periods over 48 h: more than 2 ms** | 4 and 11 | 4 and 13 | 2 and 3 | 5 and 0 |
| periods over 24 h: more than 2 ms | 10 and 11 | 4 and 17 | 2 and 7 | 9 and 0 |
| periods over 72 h: more than 2 ms | 4 and 11 | 0 and 3 | 0 and 3 | 4 and 0 |

The noise scale is the one `bcp` standardizes with (`robust_location_scale`). A threshold
in noise scales on every period costs the most agreement: short episodes in noisy series
have a jump of one or two scales. On long periods only, the three criteria give the same
result with `bcp`, and the absolute one costs `ruptures` the fewest `congestion` days.
With `bcp` the outcome is the same for any length from 36 h to 72 h and any threshold from
1.6 ms to 4 ms, because it rests on few periods: the defaults are round values inside that
range, not a fit.

### Planted changes

40 hosts, median level 54.8 ms, median noise σ 0.85 ms. Without a planted
change `bcp` reports 0.33 change points per day on these hosts and `ruptures` 0.46. The
jitter method does not affect this measure, so `bcp-ks` and `ruptures-ks` repeat the rows.
Probability of a change point at the rise, within 2 bins:

| shape | configuration | 2σ | 3σ | 5σ | 8σ | 12σ | 20σ |
|---|---|---|---|---|---|---|---|
| step | bcp | 0.91 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| step | ruptures | 0.85 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| boxcar, 4 bins (1 h) | bcp | 0.07 | 0.37 | 0.94 | 0.99 | 1.00 | 1.00 |
| boxcar, 4 bins (1 h) | ruptures | 0.04 | 0.10 | 0.09 | 0.12 | 0.07 | 0.07 |
| boxcar, 16 bins (4 h) | bcp | 0.75 | 0.93 | 0.99 | 1.00 | 1.00 | 1.00 |
| boxcar, 16 bins (4 h) | ruptures | 0.79 | 0.97 | 1.00 | 0.99 | 0.99 | 1.00 |

| shape | configuration | 1 ms | 2 ms | 5 ms | 10 ms | 15 ms | 20 ms |
|---|---|---|---|---|---|---|---|
| step | bcp | 0.45 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
| step | ruptures | 0.58 | 0.88 | 0.99 | 1.00 | 1.00 | 1.00 |
| boxcar, 4 bins (1 h) | bcp | 0.04 | 0.26 | 0.84 | 1.00 | 1.00 | 0.99 |
| boxcar, 4 bins (1 h) | ruptures | 0.04 | 0.07 | 0.18 | 0.11 | 0.11 | 0.15 |
| boxcar, 16 bins (4 h) | bcp | 0.20 | 0.70 | 0.97 | 1.00 | 1.00 | 1.00 |
| boxcar, 16 bins (4 h) | ruptures | 0.40 | 0.81 | 0.95 | 1.00 | 0.99 | 1.00 |

- `bcp` reports steps and 4-hour episodes from 2σ to 3σ up, as `ruptures` does, and it
  alone reports 1-hour episodes: more than nine times in ten from 5σ. It now reports
  change points on these hosts without any planted change too (0.33 per day).
- `ruptures` does not report the rise of a 1-hour episode more than about one time in
  five, whatever its height.
- With the raw input (measured at `9691005`) `bcp` reported no change point on these hosts
  without a planted change, a 5σ step once in three and a 5σ 4-hour episode once in eight,
  and it needed a step of about 12σ (10 ms) to report it four times in five.

## Cost of the Bayesian detector

`tools/evaluation/profile_bcp.py` measures the detection stage alone
(`ChangePointDetector.detect` on minimum-RTT bins), each measurement in a fresh process:

```bash
uv run python tools/evaluation/profile_bcp.py run                    # all back ends
uv run python tools/evaluation/profile_bcp.py run --backend torch --lengths 1440 --profile
npm install --prefix tests/space_static                              # once, for pyodide
```

The back ends are `torch` (`bayesian-changepoint`, PyTorch on CPU, one thread: what
`algorithm: bcp` runs), `numpy` (the NumPy port of `huggingface/space-static/bcp_numpy/`
under CPython), `pyodide` (the same port in Pyodide under Node, the environment of the
static demo) and `ruptures`. Two synthetic workloads (`eval_workload.py`) have the same
noise and the same 15 ms episode of 4 hours every day, at a level of 55 ms (`high-level`:
`bcp` on the raw input reports nothing) and of 1 ms (`low-level`: `bcp` reports every edge).

Up to 2.7.0 the detector built the tables of `offline_changepoint_detection`; later
releases call `offline_changepoint_marginals` and cost much less, see
[Without the tables](#without-the-tables) below. The first table and the list after it
describe the releases up to 2.7.0. The `pyodide` back end runs the release the demo pins,
which was 2.7.0 for these measurements and is 2.8.0 now (`pyodide-src` runs this checkout
instead).

The numbers below are from one laptop-class machine (4 cores, 7.8 GB) that was running
other jobs, at `e6db218`, before `bcp` standardized its input. Read them as orders of
magnitude and regenerate them on a quiet machine before comparing two commits.

- **Standardized input.** With the standardized input (the default since) the level no
  longer matters, `bcp` reports every edge in both workloads, and the `high-level` rows of
  `torch` cost what the `low-level` rows do (6.9 and 5.8 CPU seconds at 1,440 bins at
  `98378ea`).
- **Time.** Wall time was unreliable on that machine, so the table gives CPU seconds of the process.
  Even those are inflated where the machine was swapping (the CPython rows at 5,760 bins).
- **Memory** is what the call adds to the process: growth of the peak address space
  natively, growth of the WebAssembly heap in Pyodide (which grows in steps, so those
  values are upper estimates).

| bins (days at 15 min) | workload | `torch` CPU s | `numpy` CPU s | `pyodide` CPU s | `ruptures` CPU s | `torch` MB | `numpy` MB | `pyodide` MB | `ruptures` MB |
|---|---|---|---|---|---|---|---|---|---|
| 500 (5) | high-level | 0.6 | 0.4 | 0.8 | 0.1 | 9 | 7 | <1 | 4 |
| 500 (5) | low-level | 0.8 | 0.6 | 1.3 | 0.1 | 9 | 7 | <1 | 4 |
| 1,440 (15) | high-level | 3.1 | 2.3 | 3.8 | 1.0 | 93 | 78 | 92 | 46 |
| 1,440 (15) | low-level | 7.8 | 5.4 | 7.7 | 0.9 | 93 | 78 | 92 | 47 |
| 2,880 (30) | high-level | 16.2 | 8.5 | 12.0 | 7.6 | 379 | 316 | 321 | 190 |
| 2,880 (30) | low-level | 54.9 | 25.1 | 26.6 | 7.0 | 379 | 316 | 321 | 189 |
| 3,000 (demo cap) | high-level | | | 13.0 | | | | 445 | |
| 3,000 (demo cap) | low-level | | | 26.3 | | | | 444 | |
| 4,000 (42) | low-level | | | 36.9 | | | | 671 | |
| 5,760 (60) | high-level | 62.1 | 31.7 | 46.1 | 12.1 | 1,518 | 1,265 | 1,459 | 633 |
| 5,760 (60) | low-level | 303.8 | 125.5 | 89.2 | 12.3 | 1,518 | 1,265 | 1,459 | 633 |
| 8,000 (83) | low-level | | | 189.9 | | | | 2,656 | |
| 11,520 (120) | both | not run | not run | not run | 54 | about 6,400 (predicted) | about 5,300 (predicted) | over the 4 GB heap | 2,531 |

What the measurements show:

- **Memory is quadratic and does not depend on the data**: the call adds the equivalent of
  6.0 n × n float64 tables with PyTorch and 5.0 with the port (5 to 6.5 in Pyodide, in
  heap steps), on top of a process of about 365 MB (PyTorch), 190 MB (port) or 210 MB
  (Pyodide heap). `ruptures` (rbf kernel) adds 2.5 to 3 tables.
- **Time is between quadratic and cubic and depends on the data.** The detector fills its
  table row by row until the remaining probability mass is negligible; the number of rows
  it needs was 61 to 71 on the series without detections at every length, and 161, 169, 193
  and 249 at 500, 1,440, 2,880 and 5,760 bins on the series with detections. A series in
  which `bcp` finds changes therefore costs more than one of the same length in which it
  finds none: 1.4 to 4.9 times here, more as the series gets longer.
- **Where the time goes**: with `--profile` at 1,440 bins, 62% to 82% of the time of the
  PyTorch back end is in `torch.logsumexp`, called inside that loop, and 71% to 76% of the port's is in its `_row` function, the same loop. The rest is
  the likelihood table and the copies.
- **Largest series within a budget** (baseline plus tables, from the coefficients above):
  about 3,800 bins in 1 GB and 6,000 in 2 GB with PyTorch; 4,700 and 7,000 with the port
  under CPython; 4,300 and 6,400 in Pyodide. 8,000 bins ran in Pyodide under Node with a
  2.9 GB heap; a WebAssembly heap cannot pass 4 GB, which puts the ceiling near 9,000 bins
  (extrapolated, not run), and a browser tab may get less than Node does.
- **What a demo user sees today with a longer series**: both demos refuse a series of more
  than 3,000 intervals before running a detector (`check_intervals` in each demo's runner),
  with a message that names the shortest interval length that fits, or asks for a shorter
  series when none does. At that cap the browser needs about 0.65 GB of heap and 13 to
  26 CPU seconds for `bcp`, so the cap keeps the tab inside a 1 GB budget. The command line has no cap: `jitterbug analyze` with
  `bcp` on the longest series of the dataset (23,770 bins) would ask for about 27 GB.
- `ruptures` at 11,520 bins reported 22 change points on a series with 240 planted edges,
  against 122 for 120 edges at 5,760 bins. That was not investigated here.

Not measured: 11,520 bins with either Bayesian back end (about 6.4 GB and 5.3 GB predicted,
on a 7.8 GB machine), a real browser tab (Node only), a GPU (`bcp_device`), and wall time
on a quiet machine.

### Without the tables

Jitterbug only thresholds the probability of a change point at each index, which was the
column sums of the table `Pcp`. `offline_changepoint_marginals` (`bayesian-changepoint`
1.3.0, ported to `bcp_numpy/`) returns the logarithm of exactly that from one backward and
one forward pass over the segments: the same posterior, without the `[T, T]` tables. Its
time is quadratic whatever the data, and it keeps `4 n²` bytes between the two passes up to
8,192 bins and nothing quadratic beyond (it then evaluates the segment likelihoods twice).

Same machine, same workloads, standardized input (the default), at the commit that made
the change; the machine was otherwise idle, so these are wall-clock seconds of the
`detect` call, and memory is again what the call adds. The two workloads cost the same
(within 5%), so each cell is their mean. `pyodide` is the release the demo pinned then (2.7.0,
with the tables) for comparison:

| bins (days at 15 min) | `torch` s | `numpy` s | `pyodide-src` s | `pyodide` (2.7.0) s | `torch` MB | `numpy` MB | `pyodide-src` MB | `pyodide` (2.7.0) MB |
|---|---|---|---|---|---|---|---|---|
| 500 (5) | 0.13 | 0.05 | 0.18 | | <1 | <1 | <1 | |
| 1,440 (15) | 0.46 | 0.21 | 0.49 | 5.4 | 6 | <1 | <1 | 88 |
| 2,880 (30) | 1.2 | 0.62 | 1.2 | | 47 | 25 | 0 to 42 | |
| 3,000 (demo cap) | | | 1.2 | 25 | | | 42 | 445 |
| 5,760 (60) | 3.3 | 2.0 | 3.4 | | 206 | 120 | 152 | |
| 11,520 (120) | 16 | 11 | 17 | | <1 | <1 | <1 | |

Every back end reports the same number of change points at each length (10, 30, 60, 120
and 241; 62 at 3,000). On the data of the [Baseline](#baseline), with each window in a
fresh process and two processes at a time, the stage went from the tables to this function
as follows (`torch`, one thread):

| 157 windows of at most 15 days | 2.7.0, `bayesian-changepoint` 1.2.2 | this function, 1.3.0 |
|---|---|---|
| `bcp`: seconds per window, median (largest) | 6.28 (15.0) | 0.46 (0.66) |
| `bcp`: seconds in all | 1,013 | 66 |
| `bcp`: memory added by the call, median (MB) | 104 | 17 |
| `bcp`: peak of the process, median (MB) | 470 | 383 |
| `bcp_standardize: false`: seconds per window, median (largest) | 2.59 (9.0) | 0.44 (0.65) |
| `bcp_standardize: false`: seconds in all | 436 | 64 |

The detections are the same: in each of the 157 windows, with either input, the indices
above the threshold are identical (6,224 change points with the standardized input, 2,153
with the raw one), the probabilities differ by at most 4e-11, and none is closer than 1e-5
to the threshold of 0.25. `evaluate.py` gives identical results files but for the run
times, planted changes included, so every table of the [Baseline](#baseline) stands.

What changes in the list above:

- The time no longer depends on whether `bcp` finds changes.
- The largest series within 1 GB is no longer set by the detector's tables (11,520 bins
  add less memory than 5,760, at 16 s).
- At the demos' cap of 3,000 intervals the browser needs 1.2 s and 42 MB of heap for the
  detector instead of 25 s and 445 MB. The demos keep their cap, which `ruptures` needs as
  before. They pin 2.8.0, the first release with this function.

Not measured: series longer than 11,520 bins, a real browser tab, a GPU.
