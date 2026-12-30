# Online mode

The online mode infers congestion one RTT sample at a time, with the decision rule of the
sequential pipeline. Run it with `jitterbug stream` on live samples, with
`jitterbug replay` on a recording, or from Python with `jitterbug.streaming`. Its default
back end needs the `bcp` extra. The sliding-window back end runs with any detector.

The sequential pipeline cannot do this as it stands, because it is retrospective twice
over. The offline Bayesian detector sees the whole series, and the verdict for a period
needs the *next* change point to close it.

The numbers on this page come from `jitterbug replay` and the tools listed under
[Reproducing](#reproducing). The results on the paper dataset are pinned in
`tests/test_paper_regression.py` (`TestOnlineReplay`, `TestOnlineDispersionReplay`,
`TestSlidingWindowReplay`, `TestStateChangeReplay`, `TestRevisionReplay`).

For alternatives to the default BOCPD settings, see [Bayesian profiles](BAYESIAN_PROFILES.md).
The guide compares congested and quiet days flagged by each profile.

## How it works

Two back ends share the same events and the same decision rule; `streaming.backend`
picks one. The default, `bocpd`, is the incremental detector described here. The other,
`window`, reruns the offline sequential pipeline on a trailing window every few bins and
is described under [Back ends compared](#back-ends-compared).

1. **Causal binning.** A minimum-RTT bin (15 min by default) closes when a sample from a
   later bin arrives.
2. **Online change point detection.** Each closed bin feeds
   `bayesian_changepoint_detection.streaming.OnlineChangepointDetector` (Adams & MacKay
   2007), from the same `bcp` extra the offline detector uses. A change point is
   declared when the most probable run length drops (`decision: map`, the default). Two
   fixed-delay rules are available for comparison: `lag` thresholds the posterior that a
   segment started exactly `lag` bins ago, and `window` thresholds the posterior that it
   started within the last `lag` bins.
3. **Two-stage verdicts.** The stream start opens the baseline period. When a change
   point opens a new period, a *provisional* verdict (latency jump against the previous
   period plus the configured jitter test on the observations so far) is emitted once the
   open period holds `min_period_samples` jitter samples and, with dispersion, 12
   dispersion values (see below). When the next change point closes the period, the
   *final* verdict is emitted with the whole period: with the KS test it is exactly what
   the sequential pipeline computes; with dispersion it uses the causal series described
   below, the offline one delayed by 6 bins. The congestion state carries over between
   final verdicts as in the sequential mode.

Both jitter methods work online, and `jitter_analysis.method` picks one as in the
sequential mode (the config default is `jitter_dispersion`; the results below say which
method each row used). The KS test uses consecutive RTT differences and is causal as it
stands. Jitter dispersion uses the trailing version of the offline filters: the same
moving IQR and moving average, each window ending at the bin it describes instead of
being centered on it. The values are the offline ones delayed by 6 bins (1.5 h at the
default orders), so the threshold keeps its meaning, but a dispersion value reflects the
new period alone only after that delay. A provisional verdict with dispersion therefore
waits until the open period holds 12 dispersion values (the delay plus one averaging
window, 3 h); with 6 values, 11 of 31 provisional verdicts flipped on the paper dataset,
with 12 none.

## Command line

### `jitterbug stream`

`jitterbug stream` reads `epoch,rtt` lines from a file or standard input and prints one
JSON object per event: change points, provisional verdicts and final verdicts, plus
[change point revisions](#change-point-revisions) with `--revise-change-points`.

- `epoch` is in seconds and `rtt` in milliseconds. A header line is skipped, and so is any line
  that does not parse.
- Samples must arrive in time order. An older sample is dropped.
- `--follow` keeps reading a file as it grows. A half-written line is held until its
  newline arrives.
- `--events verdicts` or `--events change-points` (change points and their revisions)
  filters the output.
- When the input ends (or on Ctrl-C with `--follow`), the open bin is closed and a summary
  line goes to standard error, so `stream FILE` and `replay FILE` emit the same events.

```bash
my-probe | jitterbug stream --events verdicts
jitterbug stream rtts.csv --follow --output events.jsonl
```

### ping and fping input

`--format ping` and `--format fping` read the output of `ping -D` and `fping -D` instead of
`epoch,rtt` lines, so a probe needs no wrapper. The line shapes are in
[Input formats](INPUT_FORMATS.md#ping-and-fping-output). The default, `--format csv`, is
the `epoch,rtt` reader described above.

```bash
ping -D -i 5 example.net | jitterbug stream --format ping --events verdicts
fping -D -l -p 5000 example.net | jitterbug stream --format fping
```

- Every reply line with a `[epoch]` timestamp is one sample (its `time=` in milliseconds).
  Headers, timeouts, ICMP errors, duplicate replies and summaries are skipped and counted
  in the summary line.
- A reply without a timestamp is skipped too, with one warning. The stream never
  substitutes the time it read the line, since the timestamps are what place samples in
  bins. Linux `ping` prints them with `-D`. BSD and macOS `ping` have no such option (their
  `-D` sets the don't-fragment bit), so prefix the lines with moreutils' `ts`:
  `ping -i 5 example.net | ts '[%.s]' | jitterbug stream --format ping`.
- A program may buffer its output when it writes to a pipe instead of a terminal. If
  samples arrive in bursts, run the probe under `stdbuf -oL` (GNU coreutils) to make its
  standard output line-buffered.
- Stream one destination per process. Replies from several hosts (`fping host1 host2`)
  would be pooled into one series, and the stream warns once when that happens.

### `jitterbug replay`

`jitterbug replay` runs a recorded dataset (any input format `analyze` accepts) through
the same pipeline in time order, prints a summary and, with `--reference`, scores the
final verdicts against a `starts,ends,congestion` CSV such as the paper's
`expected_results`.

```bash
jitterbug replay examples/network_analysis/data/raw.csv --method ks_test \
  --reference examples/network_analysis/expected_results/kstest_inferences.csv \
  --output events.json
```

### Options of both commands

Both commands take `--config` and the most common settings as flags: `--backend`,
`--method` (`jitter_dispersion` or `ks_test`), `--decision`, `--hazard-lambda`,
`--min-period-samples`, `--min-time-elapsed`, `--revise-change-points`. `--bcp-backend rust`
runs the Bayesian detector in the experimental
[Rust backend](ALGORITHM_SELECTION_GUIDE.md#rust-backend-of-bcp-experimental).

### State changes on the command line

`stream --state-changes` adds [state changes](#state-changes) to the output, each line
after the events of the sample that caused it, with `"kind": "state_change"`.
`--events none --state-changes` prints only those.

`--on-state-change CMD` runs `CMD` once per state change, with the event as one JSON line
on its standard input.

- The command line is split like a shell would split it but run without a shell, so
  nothing in the event is interpreted.
- The command runs in the background, and the stream never waits for it.
- A failure is reported on standard error.
- A command still running after 60 s is killed.

```bash
my-probe | jitterbug stream --events none --state-changes
jitterbug stream rtts.csv --follow --events none --on-state-change "./notify.py --path A"
```

`jitterbug replay` adds the state-change counts and times of `score_state_changes` to its
summary.

## Configuration

The online settings live in the `streaming` section of `JitterbugConfig`
(`StreamingConfig`). The bin width, latency jump threshold, significance level and
device come from the shared sections, so the online and sequential modes make the same
decision on the same data.

```yaml
data_processing:
  minimum_interval_minutes: 15     # bin width, shared with the sequential mode
latency_jump:
  threshold: 0.5                   # ms, shared
jitter_analysis:
  method: jitter_dispersion        # jitter_dispersion | ks_test, shared
  threshold: 0.25                  # dispersion rise, ms, shared
  significance_level: 0.05         # KS test, shared
streaming:
  backend: bocpd                   # bocpd (incremental) | window (offline rerun)
  decision: map                    # map | lag | window   (bocpd)
  hazard_lambda: 50                # expected run length, in bins   (bocpd)
  max_run_length: 1000             # run lengths kept by the detector   (bocpd)
  standardize: false               # detector input in noise units, see below   (bocpd)
  standardize_warmup_bins: 96      # bins the noise scale comes from   (bocpd)
  window_hours: 72                 # trailing window   (window)
  rerun_every_bins: 1              # closed bins between reruns   (window)
  stable_runs: 2                   # identical reruns before emitting   (window)
  min_time_elapsed: 3600           # seconds between change points
  revise_change_points: false      # report MAP refinements as revisions   (bocpd, map)
  min_period_samples: 100          # jitter samples before a provisional verdict
  min_ks_statistic: 0.0            # effect-size guard for the KS test
  state_change_bins: 1             # closed bins of a new period the early rule uses
```

## Python API

```python
from jitterbug.models import JitterbugConfig
from jitterbug.streaming import OnlineJitterbug

online = OnlineJitterbug(JitterbugConfig())
for epoch, rtt in stream:  # seconds, milliseconds
    for event in online.push(epoch, rtt):
        if event.kind == "verdict":
            print(event.stage, event.start_epoch, event.is_congested)
```

`jitterbug.streaming.replay(dataset, config)` and `score(events, reference)` are what
`jitterbug replay` calls; `replay_state_changes` and `score_state_changes` add the state
changes. To follow state changes live, wrap the back end:

```python
from jitterbug.streaming import StateChangeTracker, create_online_analyzer

tracker = StateChangeTracker(create_online_analyzer(config))
for epoch, rtt in stream:
    events, changes = tracker.push(epoch, rtt)  # events are the back end's, unchanged
    for change in changes:
        print(change.id, change.status, change.from_state, "->", change.to_state)
```

## Results on the paper dataset

Replaying `examples/network_analysis/data/raw.csv` in timestamp order with the default
online settings (MAP rule, expected run length 50 bins, at least 1 h between change
points, 100 jitter samples before a provisional verdict) and the KS test, scored with the
metric of `tests/test_paper_regression.py` against the paper's KS reference:

| | Offline pipeline (BCP + KS) | Offline pipeline on growing prefixes | Online mode |
|---|---|---|---|
| Periods / congested | 35 / 15 | same boundaries at every cutoff | 31 / 15 |
| Reference congested periods recovered | 14 of 15 | 14 of 15 | 14 of 15 |
| Spurious congested periods | 1 | 1 | 0 |
| Congestion onset first reported | n/a | 0.5 h median, 3.5 h max | 15 min median, 90 min max |
| Return to baseline first reported | n/a | 1.25 h median, 2.5 h max | 2.25 h median, 4.25 h max |
| Verdict changes | n/a | 2.0 % for periods under 6 h old, 2.9 % at 6-12 h, 0.5 % at 12-24 h, 1.2 % at 1-2 days, 0.1 % older | 0 of 31 provisional verdicts flipped |

The two offline columns use the Bayesian detector's default, standardized input
(`change_point_detection.bcp_standardize`). With the raw input of 2.6 and earlier they were
28 / 14 periods, no spurious period, onsets first reported after 1.0 h at the median (8.5 h
at most) and returns after 2.0 h (13.75 h at most), and 3.9 %, 2.4 % and 0.3 % of verdicts
changing in the first three age classes, none older. The one spurious period is the hour
before the episode of December 3, a congested period of its own next to the reference one.

Delays are measured from the boundary to the moment it is first reported: the sample
that triggers the change point online, or the first hourly cutoff whose prefix run places
a boundary within one bin of it. *Onset* is the change point that opens a congested
period, *return* the one that closes it. `jitterbug replay` and the tools print
these numbers (`onset_delay_min_*` and `return_delay_min_*` in the replay, the "First
appearance" block in the prefix experiment). The provisional verdict arrived 11 h before the final
one on average and never disagreed with it.

Two findings from the parameter sweep:

- The fixed-delay rules recover 5 to 12 (`lag`) or 5 to 15 (`window`) of the 15
  reference periods depending on the setting, but every one of the 45 settings tried
  produces 3 to 6 spurious congested periods, against 0 for every MAP setting, and
  they place 5 to 12 (`lag`) or 5 to 14 (`window`) of the 30 reference boundaries
  within 30 min, against 20 for MAP. The posterior mass of a change spreads over
  several run lengths, so thresholding one run length, or a short window of them,
  either misses boundaries or fires on noise.
- The MAP rule refines a boundary a few bins after first reporting it. With 30 min
  between change points those refinements become duplicate boundaries and tiny periods
  (38 change points instead of 33); 1 h absorbs them, and by default drops them.
  `revise_change_points` reports them as revisions of the boundary instead (see
  [Change point revisions](#change-point-revisions)). Thirty jitter samples make the
  provisional KS p-value noisy (2 flips); 100 samples, about three bins, give none.

Caveats: one path over 15 days, and the metric is agreement with the offline method, not
ground truth. The stream's first period is taken as the baseline.

## The unit of the detector's input

The incremental detector has a fixed prior on the noise variance (`prior_alpha`,
`prior_beta`), so what it reports depends on the unit of its input. Its prior mean follows
the data (`prior_mu: null` is the first minimum RTT), so the level does not matter. The
paper dataset, replayed as it is, with 100 ms added, and in other units (the latency jump
threshold converted to the same unit):

| input | change points, raw input | congested periods | change points, `standardize: true` | congested periods |
|---|---|---|---|---|
| milliseconds | 33 | 15 | 33 | 15 |
| milliseconds + 100 | 33 | 15 | 33 | 15 |
| seconds (× 0.001) | 3 | 0 | 33 | 15 |
| × 0.1 | 33 | 15 | 33 | 15 |
| × 10 | 35 | 17 | 33 | 15 |
| × 7, + 500 | 34 | 16 | 33 | 15 |

Every loader converts RTTs to milliseconds, and the prior suits the noise of most paths in
that unit, so the dependence is latent: it shows when a path's noise is far from 1 ms, or
when `OnlineJitterbug.push` is given another unit.

`streaming.standardize: true` runs the detector on `(x - center) / scale` instead. The
center is the median and the scale the robust noise scale of the first
`standardize_warmup_bins` minimum-RTT bins: 1.4826 times the median absolute deviation of
their first differences, divided by √2, with the fallbacks of
`jitterbug.detection.algorithms.robust_location_scale`, the estimator the offline `bcp`
detector applies to the whole series. An online detector cannot see the whole series, so
the two numbers come from a warm-up and are then fixed: the detector's state is in the
units of its input, and a scale that moved would move every past value with it. Only the
detector's input is transformed; epochs, jump magnitudes and verdicts stay in milliseconds.

What the warm-up costs:

- **Nothing is reported before it ends.** The bins wait in a buffer. When the warm-up
  ends they are fed in order, so a change point inside it is reported then, at its own
  epoch, and a period that closed inside it gets its final verdict without a provisional
  one. With the default of 96 bins that is the first day of a stream. A finite stream that
  ends earlier (`replay`, `stream` without `--follow`) is standardized with the bins it has:
  `flush()` ends the warm-up for good, and samples pushed after it keep that scale.
- **The scale is that of the first day.** A path whose noise changes for good later keeps
  the old scale. Restart the stream to estimate it again.

Measured on the 157 windows of 15 days of the evaluation dataset
([Evaluation](EVALUATION.md); each window is a new stream, so each pays the warm-up once):

| | raw input (default) | `standardize: true` |
|---|---|---|
| Windows whose change points are the same in seconds as in milliseconds | 0 of 157 | 157 of 157 |
| Windows whose change points are the same in microseconds as in milliseconds | 2 of 157 | 157 of 157 |
| Final P / R / F1 against the TSLP labels, dispersion | 0.876 / 0.864 / 0.870 | 0.876 / 0.866 / 0.871 |
| Days TSLP calls quiet that are flagged, dispersion | 23.7 % | 23.9 % |
| Final P / R / F1, KS test | 0.963 / 0.477 / 0.638 | 0.959 / 0.478 / 0.638 |
| Days TSLP calls quiet that are flagged, KS test | 3.6 % | 4.0 % |
| Days TSLP calls quiet with a change point | 65.0 % | 67.8 % |
| Change points reported more than 6 h late | 148 | 581 (436 in the first day) |
| The same, after the first day of each window | 130 | 145 |
| CPU seconds per window, detector only | 1.39 | 1.38 |

The TSLP labels are the output of another method, not ground truth: the rows compare two
methods. A planted step or episode is detected as often with either input (the tables of
`evaluate.py run` with the `online-bocpd` and `online-bocpd-std` configurations). On the
annotated series of the Turing Change Point Dataset
(`tools/evaluation/tcpd_online.py`), the standardized input gives F1 0.562 and cover 0.538 in
every unit; the raw input gives 0.561 and 0.547 in each series' own unit, and 0.596 and
0.576 once the series is scaled to unit variance, the scale its prior suits.

So the option removes the dependence on the unit without changing what the detector finds
on RTT in milliseconds, at the cost of a day of silence at the start of each stream. It is
off by default for that reason and because RTTs always reach the detector in milliseconds;
turn it on for paths whose noise is far from 1 ms, or when the stream is in another unit.

## Change point revisions

The MAP rule refines a boundary after first reporting it: some bins later, the most
probable start of the current segment moves one to three bins later. A refinement is
closer than `min_time_elapsed` to the change point it refines, so by default it is
dropped, which is why the default replay places only 20 of the 30 reference boundaries
within 30 min. With `streaming.revise_change_points: true` (`--revise-change-points`;
`bocpd` back end, `map` rule) it is reported as a `revision` event instead:

```json
{"kind": "revision", "emitted_at": 1512478810.0, "start_epoch": 1512413109.0,
 "revised_from": 1512412210.0, "detector_probability": 0.426, "end_epoch": null, ...}
```

`start_epoch` is the revised epoch and `revised_from` the one it replaces (`revised_from`
is `null` on every other event). From then on the open period starts at the revised
epoch: its provisional verdict is emitted again, judged on the revised period, and its
final verdict and the change point that follows use it. A revision only moves the last
change point, only later in time, and never the stream start; a further refinement
within `min_time_elapsed` of the revised epoch revises it again. The final verdict of the
period before was emitted when the change point was first reported and keeps that
`end_epoch`; follow `revised_from` to the revised end. `score` (and `jitterbug replay`)
applies the revisions before scoring and keeps each boundary's delay from its first
report.

`StateChangeTracker` keeps a change's `id` across revisions: the epoch in the `id` is the
one the change point was first reported at, `change_epoch` follows the revision, and each
change of that period that is not retracted gets one update with its current status and
`revised_from` set to the epoch it had before.

Measured with `tools/boundary_revisions.py` on the paper dataset (defaults otherwise),
each method against its own reference. *Within 5 min* is the same 15-minute bin;
*boundary offset* is the distance from a reference boundary to the nearest change point;
*superseded* counts provisional verdicts judged on a boundary that was revised later, and
in parentheses those the provisional verdict on the revised boundary contradicted:

| Jitter method | Min. separation | Revisions (change points moved) | Change points / periods / congested | Recovered / spurious | Boundaries within 30 min / 5 min | Boundary offset, mean | Provisional flips | Provisional verdicts superseded (changed) | Revision shift, median / max | Revision after first report, median / max | State changes (revised) | Reference congested periods suspected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KS test | 60 min | off | 33 / 31 / 15 | 14 of 15 / 0 | 20 / 8 of 30 | 18.1 min | 0 of 31 | 0 (0) | - / - min | - / - min | 29 (0) | 13 of 15 |
| KS test | 60 min | 8 (7) | 33 / 31 / 15 | 14 of 15 / 0 | 19 / 13 of 30 | 15.2 min | 0 of 31 | 8 (0) | 30 / 45 min | 285 / 960 min | 29 (6) | 13 of 15 |
| dispersion | 60 min | off | 33 / 31 / 15 | 14 of 15 / 0 | 20 / 8 of 30 | 18.1 min | 0 of 31 | 0 (0) | - / - min | - / - min | 29 (0) | 14 of 15 |
| dispersion | 60 min | 8 (7) | 33 / 31 / 15 | 14 of 15 / 0 | 19 / 13 of 30 | 15.2 min | 0 of 31 | 7 (0) | 30 / 45 min | 285 / 960 min | 29 (6) | 14 of 15 |

What the table shows:

- Revisions add no change point, no spurious congested period and no provisional flip, and
  no re-judged provisional verdict disagrees with the one it replaces. Onset and return
  delays (15 and 135 min median) and every state-change count are unchanged.
- Six of the eight revisions put a boundary in the reference's bin: the MAP rule first
  reports these boundaries (five of them returns to baseline) 15 to 30 min early and moves
  them onto the reference later. One of the six is revised again a bin later, to 15 min
  after the reference. The eighth moves a boundary from 15 to 60 min after the reference,
  which is why 19 instead of 20 boundaries are within 30 min.
- The ten boundaries still 30 min off are reported 30 min late, and a revision cannot move
  a boundary earlier.
- Revisions arrive late, 4.75 h after the first report at the median and up to 16 h, so
  they mostly correct the record rather than the live signal. Re-judging the earlier
  period's final verdict on the revised boundary would not have changed any of them
  (checked by hand with the KS test; the jump and the p-value barely move).
- With 30 min between change points, 3 refinements become revisions, but the other 5 still
  become change points of their own (38 change points, 36 periods).

The setting is therefore off by default: it improves placement (mean offset 18.1 to
15.2 min, 8 to 13 boundaries in the right bin) without changing any verdict, at the cost
of one boundary within 30 min, more events and a second provisional verdict per revised
period. Turn it on where the boundary epochs themselves matter, for example when the
congested periods are exported or compared with another source.

## State changes

A provisional verdict waits for 100 jitter samples (KS, about 45 min after the change
point) or 12 dispersion values (3 h). `StateChangeTracker` (`jitterbug.streaming`) reports
an earlier, weaker signal on top of the verdicts, from either back end, without changing
the events they emit.

The path is in one of two states, `baseline` or `congested`; the stream's first period is
the baseline. A *state change* is a transition at a change point, and its status evolves:

- **`suspected`**: once the period a change point opens holds `streaming.state_change_bins`
  closed minimum-RTT bins (one by default), each is compared with the previous period's
  mean minimum RTT. From `baseline`, every bin more than `latency_jump.threshold` above it
  raises a suspected change to `congested`. From `congested`, no bin above it raises a
  suspected return to `baseline`: the two-period rule calls a period without a latency
  jump not congested, so the early rule is the latency-jump half of that rule in both
  directions, and the jitter half is left to the verdicts. Mixed bins raise nothing.
- **`confirmed`**: a provisional or final verdict puts the period in the new state. A
  verdict can confirm a change that was never suspected (for example when the provisional
  verdict arrives with the change point).
- **`retracted`**: the verdict keeps the path where it was, typically a latency jump
  without a jitter change. A final verdict that contradicts the provisional one corrects
  it: `retracted` after `confirmed`, or `confirmed` after `retracted`.

Every update is one event with these fields:

- the change's stable `id` (`<period start>:<from>-><to>`), `from_state`, `to_state` and
  `status`;
- `change_epoch` (the change point), `emitted_at`, and `suspected_at` and `confirmed_at`
  when they happened;
- the `stage` of the evidence (`latency_jump`, `provisional` or `final`);
- the evidence itself: `jump_magnitude`, `jitter_method`, `jitter_metric`, `has_jitter`,
  `p_value`, and `n_prev`/`n_curr` (bins for the early stage, jitter observations for a
  verdict).

The state before a period is the latest evidence on the period before it. If that evidence
changes (the `window` back end can judge a period after the next one has opened), the
changes after it are re-derived and those whose direction no longer holds are retracted.

"State change" is deliberately neutral: a suspected change may turn out to be nothing, and
alerting, if wanted, is something to build on these events (`--on-state-change`).

Measured with `tools/state_change_sweep.py` on the paper dataset (`bocpd` back end,
defaults otherwise), each method scored against its own reference. A reference congested
period counts as suspected when a suspected onset falls between 30 min before its start
and its end. *Delay* runs from the change point to the suspicion, *lead* from the
suspicion to the first verdict on the same period:

| Jitter method | Bins | Suspected (onset / return) | Confirmed | Retracted | Confirmed, never suspected | Corrected by final | Reference congested periods suspected | Delay, median / max | Lead over first verdict, median / max |
|---|---|---|---|---|---|---|---|---|---|
| KS test | 1 | 14 (14 / 0) | 14 | 0 | 15 | 0 | 13 of 15 | 15 / 30 min | 30 / 32 min |
| KS test | 2 | 13 (13 / 0) | 13 | 0 | 16 | 0 | 12 of 15 | 30 / 30 min | 15 / 17 min |
| KS test | 3 | 4 (4 / 0) | 4 | 0 | 25 | 0 | 3 of 15 | 45 / 45 min | 0 / 0 min |
| dispersion | 1 | 24 (15 / 9) | 24 | 0 | 5 | 0 | 14 of 15 | 15 / 150 min | 150 / 150 min |
| dispersion | 2 | 23 (14 / 9) | 23 | 0 | 6 | 0 | 13 of 15 | 30 / 150 min | 135 / 135 min |
| dispersion | 3 | 19 (10 / 9) | 19 | 0 | 10 | 0 | 9 of 15 | 45 / 150 min | 120 / 120 min |

What the table shows:

- With one bin, every suspected change was later confirmed and none retracted. A guard
  (several consecutive bins above the threshold) therefore buys nothing here and costs a
  bin of delay per extra bin, while the provisional verdict catches up: with three bins and
  the KS test, most suspicions would come with the verdict itself. The default is one bin.
- With the KS test the suspicion comes 15 min after the onset, 30 min before the
  provisional verdict. Returns to baseline are never suspected because the online detector
  reports them late (135 min median), by which time the provisional verdict is ready and
  confirms them directly.
- With dispersion, whose provisional verdict waits 3 h, both onsets and returns are
  suspected 2.5 h ahead of it.
- Each method has one suspected onset outside the reference and one reference period not
  suspected: the same episode at the end of the data, a 15-minute reference period whose
  online change point comes 15 min after it ends. The KS test misses one more onset, whose
  change point arrived with the provisional verdict.
- All 29 changes per method end `confirmed`, none corrected by a final verdict, consistent
  with no provisional flips.

The `window` back end emits change points after two stable reruns, an hour or more after
the fact: with the KS test (rerun every 4 bins) its provisional verdict arrives with the
change point and no change is suspected; with dispersion 22 changes are suspected (19
confirmed, 2 retracted, 12 more confirmed without having been suspected), with a 60 min
median lead. Two changes with the KS test and one with dispersion are corrected by a final
verdict. These figures are with the offline detector's default, standardized input; with
the raw one (`bcp_standardize: false`) 11 of 30 changes were suspected with dispersion and
one change was corrected with either method.

Caveats: one path over 15 days. Its congestion onsets are latency jumps of 15 to 58 ms
against a 0.5 ms threshold, so the early rule is easy here; on a path with smaller jumps
or a jump without a jitter change, suspected changes will be retracted (the step series
in `tests/test_cli.py` is one such case with dispersion). Agreement with the verdicts and
with the reference is agreement with the offline method, not ground truth. The goldens are
pinned in `tests/test_paper_regression.py` (`TestStateChangeReplay`).

## Back ends compared

The `window` back end is the obvious alternative to a new detector. Every
`rerun_every_bins` closed bins, it runs the sequential pipeline on the trailing
`window_hours` of samples. It uses the configured detector and jitter method, so it also
works with `ruptures` and with jitter dispersion.

- **Change points.** A change point is emitted once the detector has placed one within two
  bins of the same spot in `stable_runs` consecutive reruns. Change points come out in time
  order and are never retracted.
- **Final verdicts.** They form a contiguous chain whose boundaries are the emitted change
  points. On each rerun, the offline pipeline judges the periods between the emitted change
  points inside the window (the window start stands in for any before it). The period at
  the end of the chain gets its final verdict once it is closed by an emitted change point
  and has had the same verdict in `stable_runs` consecutive reruns.
- **Why the emitted boundaries.** Judging the emitted boundaries, rather than the
  detector's own periods of each rerun, keeps the chain moving when the detector moves a
  boundary, splits one into two change points a bin or two apart, or reports a weak change
  point that comes and goes between reruns.
- **Skipped periods.** A closed period that the pipeline cannot judge (with dispersion, a
  period whose previous period has no dispersion value yet) is skipped after `stable_runs`
  reruns. A period whose start has left the window is skipped with a warning. The chain
  then resumes at the next emitted change point.
- **Baseline.** The window start opens the baseline period, as the stream start does in
  the incremental back end. Once the window has moved past the stream start, anything
  touching its left edge is ignored.
- **Provisional verdicts.** The open period gets a provisional verdict from the same
  two-period rule with the configured jitter method (trailing filters for dispersion;
  `jitter_method` on each event says which).
- **Observation counts.** On every event, `n_prev` and `n_curr` count the observations the
  jitter test used: raw jitter samples for the KS test, dispersion values for dispersion.

The prefix experiment above showed why this works: the offline boundaries never move and
verdicts rarely flip.

BCP on the paper dataset, each row scored against the paper's reference for its jitter
method (`jitterbug replay` on the full series; offline, BCP + KS gives 35 periods / 15
congested, 14 of 15 recovered, 1 spurious, and BCP + dispersion the same counts against
its own reference). The sliding-window rows run the offline detector with its default,
standardized input (`change_point_detection.bcp_standardize`); the incremental detector
has its own prior and is not affected by that option:

| Back end | Jitter method | Periods / congested | Reference periods recovered | Spurious | Boundaries within 30 min | Onset delay, median / max | Return delay, median / max | Provisional flips | Replay wall time |
|---|---|---|---|---|---|---|---|---|---|
| Incremental Bayesian (`bocpd`, MAP rule) | KS test | 31 / 15 | 14 of 15 | 0 | 20 of 30 | 15 min / 90 min | 135 min / 255 min | 0 of 31 | 2 s |
| Sliding window, rerun every bin (`window`) | KS test | 39 / 15 | 14 of 15 | 1 | 29 of 30 | 45 min / 60 min | 60 min / 75 min | 2 of 39 | 160 s |
| Sliding window, rerun every 4 bins | KS test | 37 / 15 | 14 of 15 | 1 | 28 of 30 | 120 min / 135 min | 120 min / 150 min | 3 of 37 | 41 s |
| Incremental Bayesian (`bocpd`, MAP rule) | dispersion (causal) | 31 / 15 | 14 of 15 | 0 | 20 of 30 | 15 min / 90 min | 135 min / 255 min | 0 of 31 | 1 s |
| Sliding window, rerun every 4 bins | dispersion (causal) | 36 / 15 | 14 of 15 | 1 | 28 of 30 | 120 min / 135 min | 120 min / 150 min | 1 of 34 | 34 s |

What the table shows:

- **Recall.** Both back ends recover the same 14 of 15 reference periods, with either
  jitter method.
- **Onset delay.** The incremental detector reports onsets within one bin at the median
  (90 min at worst), sooner than the sliding window, whose delay is bounded below by
  `stable_runs × rerun_every_bins` bins.
- **Boundary placement.** The sliding window places 28 or 29 of the 30 reference
  boundaries within 30 min, because it sees the whole window when it decides.
- **Spurious period.** The spurious period of the sliding window is a short one next to a
  real episode (the hour before the episode of December 3, when the minimum RTT is already
  2 to 3 ms above the baseline, as in the offline run).
- **Cost.** Rerunning every bin costs about 0.1 s per bin on this data (BCP on 72 h),
  cheap for one path and not for thousands. The incremental detector costs a fraction of a
  millisecond per bin.

The table is produced by `tools/compare_online_backends.py`. The 4-bin window row is
pinned in `tests/test_paper_regression.py` (`TestSlidingWindowReplay`).

### Final verdict delay of the `window` back end

With the standardized input the offline detector reports additional, weaker change
points. Some of them come and go between reruns or sit two bins from another one, which the back end
takes for the same boundary. Up to 2.8 the chain of final verdicts looked for a detector
period ending at the emitted change point and waited, in those cases, until the window had
moved past. In the 4-bin KS row, 18 of 36 final verdicts came more than 6 h after their
period ended, up to 58 h.

Judging the emitted boundaries, every final verdict of the two 4-bin rows comes within 4 h
of the end of its period, 3 h at the median. Change points and provisional verdicts are
not delayed.

On the 157 windows of the [evaluation dataset](EVALUATION.md) (dispersion, rerun every 4
bins):

- The verdicts later than 6 h went from 46 % to 7 % of the final verdicts.
- The periods left without a final verdict went from 556 to 64.
- With more periods judged, the agreement with the TSLP labels is that of the offline run
  (final F1 0.907, offline 0.906, 0.884 before).
- More of the days TSLP calls quiet are flagged too: 17.8 %, against 15.3 % before and
  14.6 % offline.

## Reproducing

```bash
uv sync --extra bcp
uv run jitterbug replay examples/network_analysis/data/raw.csv --method ks_test \
  --reference examples/network_analysis/expected_results/kstest_inferences.csv
uv run jitterbug replay examples/network_analysis/data/raw.csv \
  --reference examples/network_analysis/expected_results/jd_inferences.csv   # dispersion
uv run jitterbug replay examples/network_analysis/data/raw.csv --backend window --method ks_test \
  --reference examples/network_analysis/expected_results/kstest_inferences.csv
uv run python tools/compare_online_backends.py   # the back ends table, about 4 min
uv run python tools/replay_online.py --sweep       # decision rule x lag x hazard x threshold
uv run python tools/replay_online.py --min-time-elapsed 1800   # the 38-change-point figure
uv run python tools/replay_online.py --min-period-samples 30   # the 2-flip figure
uv run python tools/state_change_sweep.py   # the state-change table, about 30 s
uv run python tools/boundary_revisions.py   # the revisions table, about 10 s
uv run python tools/state_change_sweep.py --bins 1 --backend window   # window figures
uv run python tools/prefix_experiment.py --step-hours 1 --start-hours 24 --output prefix.json
uv run python tools/prefix_experiment.py --from-json prefix.json   # re-score without rerunning
```

`tools/prefix_experiment.py` runs the offline pipeline on growing prefixes of the dataset
(about 20 min for hourly cutoffs with BCP) and reports how often, and how long after the
fact, its verdicts change, plus the onset and return delays defined above; that is the
"rerun on a sliding window" baseline in the table.
