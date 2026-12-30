# Changelog

All notable changes to Jitterbug are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Experimental `change_point_detection.bcp_backend: rust` (`--bcp-backend rust` on
  `analyze`, `visualize`, `stream` and `replay`) runs the Bayesian detectors in the Rust
  extension of `bayesian-changepoint`. No PyPI release of that library has the extension:
  you install both from a checkout. Without them the option fails with an error and never
  falls back. The default `torch` is unchanged, and so are its result files. See the
  [detector guide](https://estcarisimo.github.io/jitterbug/ALGORITHM_SELECTION_GUIDE/#rust-backend-of-bcp-experimental).
- `tools/benchmark_bcp_backends.py` compares the results and the run time of the two
  backends in a source checkout.

## [2.10.0] - 2026-12-20

### Added

- Generate a streaming configuration with `jitterbug config --profile bocpd-balanced`
  or `--profile bocpd-f1`. On the evaluation dataset, the first flagged fewer quiet
  days and the second detected more congested days. Python users can call
  `JitterbugConfig.from_profile(name)`.
- Try `--profile bcp-local` for offline analysis. The experimental
  `change_point_detection.bcp_mass_threshold` adds a five-bin check to the point
  threshold. Both `analyze` and `visualize` accept `--bcp-mass-threshold`.
- Compare configurations on held-out networks or monitors with
  `tools/evaluation/evaluate.py cross-validate` in a source checkout.

All profiles are optional. See the [Bayesian profiles guide](https://estcarisimo.github.io/jitterbug/BAYESIAN_PROFILES/)
for the measurements and commands.

## [2.9.0] - 2026-12-20

### Fixed

- Final verdicts of the `window` online back end no longer stall (#107). The back end now
  judges the periods between the change points it has emitted, instead of looking for a
  period of the detector's own rerun whose end matches an emitted change point. That match
  failed whenever the detector reported two change points two bins apart, one of which
  the back end treats as the same boundary, or a weak change point that came and went
  between reruns. A closed period that the pipeline cannot judge (its previous period has
  no dispersion value) is skipped after `stable_runs` reruns instead of holding the chain.
  On the paper dataset (`bcp`, KS test, rerun every 4 bins) the final verdicts later than
  6 h go from 18 of 36 (up to 58 h) to 0 of 37 (4 h at most), with the same 14 of 15
  reference periods recovered and 1 spurious. On the 157 windows of the evaluation dataset
  (`bcp`, dispersion, rerun every 4 bins), final verdicts later than 6 h go from 46 % to
  7 %, and the old chain left 556 periods without a final verdict where the new one leaves
  64. Agreement with the TSLP labels rises to that of the offline run (final F1 0.884 to
  0.907; offline 0.906). The share of days TSLP calls quiet that are flagged also rises,
  from 15.3 % to 17.8 %, above the offline run's 14.6 %. No setting restores the
  2.8.0 matching; pin 2.8.0 to reproduce its verdicts.

### Added

- `streaming.standardize` (off by default) and `streaming.standardize_warmup_bins` (96):
  the incremental online detector (`backend: bocpd`) can run on `(x - center) / scale`,
  with the median and the robust noise scale of the first day of the stream, the estimator
  the offline `bcp` detector uses. Its prior on the noise variance is fixed, so with the
  raw input what it reports depends on the unit: the paper dataset gives 33 change points
  in milliseconds and 3 in seconds (#108); standardized, 33 in every unit and offset. On
  the 157 windows of the evaluation dataset the agreement with the TSLP labels does not
  change (final F1 0.870 and 0.871; days TSLP calls quiet that are flagged, 23.7 % and
  23.9 %), and change points inside the warm-up are reported only when it ends, so the
  option stays off. Nothing changes when it is off: the replay of the paper dataset is
  identical to 2.8.0.
- The evaluation harness (`tools/evaluation/`) evaluates the online back ends: a
  configuration with a `streaming` section is replayed sample by sample, and the report
  adds when change points and final verdicts were emitted and the run time of each window
  (`--fresh-processes` adds its peak memory). `tools/evaluation/tcpd_online.py` scores the
  online back ends on the annotated series of the Turing Change Point Dataset with the
  benchmark of the `bayesian-changepoint` repository.

### Changed

- A period longer than 48 hours needs a latency jump of more than 2 ms to be inferred as
  congested, instead of the 0.5 ms of every other period (#110). The jump test looked at
  neither the noise nor the length of a period, so a level shift of under one millisecond
  between two change points could be reported as a week of congestion (171.75 h on a
  0.77 ms rise in one series of the evaluation dataset). Two new settings,
  `latency_jump.long_period_threshold` (2.0 ms) and `latency_jump.long_period_hours`
  (48), control it; `long_period_threshold: null` uses `latency_jump.threshold` for every
  period and reproduces 2.8.0. Each period's `latency_jump.threshold` in the results is
  the threshold that was applied to it, and the confidence of a congested period gets its
  +0.1 when the rise is above twice that threshold: a congested long period with a rise
  of 2 to 4 ms now has confidence 0.8 instead of 0.9. On the evaluation dataset (`docs/EVALUATION.md`)
  the `bcp` detector flags 58 of the 472 days that TSLP labels `no_congestion` instead of
  69 (12.3% instead of 14.6%) and 814 of the 919 `congestion` days instead of 818
  (F1 0.909 instead of 0.906); `ruptures` flags 40 instead of 53 and 557 instead of 561
  (F1 0.735 instead of 0.732). Change point detection is not touched, and the paper
  dataset has no congested period that long, so its results are the same: 22 periods and
  11 congested with `ruptures`, 35 and 15 with `bcp`, 28 and 14 with
  `bcp_standardize: false`. The sequential mode applies the setting, and with it the
  `window` online back end; the clustering mode and the `bocpd` online back end do not.
- The two Hugging Face demos (`huggingface/space/`, `huggingface/space-static/`) run
  Jitterbug 2.8.0, whose `bcp` detector calls `offline_changepoint_marginals`: the same
  results (35 periods, 15 congested on the paper dataset) in less time and memory. The run
  times in the two READMEs are measured again on the same 2-core laptop: at the demos'
  limit of 3,000 intervals a `bcp` analysis takes 9 s and 0.35 GB of heap in the browser
  (39 s and 0.72 GB with 2.7.0) and 6 s natively (35 s). The limits are unchanged, since
  `ruptures` needs them as before. In `tools/evaluation/profile_bcp.py` the `pyodide` back
  end, which runs the release the demo pins, now measures 2.8.0.

## [2.8.0] - 2026-12-18

### Changed

- The `bcp` detector is about ten times faster and needs a fraction of the memory, with
  the same results. It now calls `offline_changepoint_marginals` of `bayesian-changepoint`
  1.3.0, which returns the log probability of a change point at each index (the only thing
  the detector thresholds) from one backward and one forward pass, without the two
  `[T, T]` tables of `offline_changepoint_detection` whose column sums it read before. The
  posterior, prior, likelihood, standardization (`bcp_standardize`), device (`bcp_device`)
  and threshold are unchanged. On the 157 windows of 15 days of the
  `estcarisimo/jitterbug-tslp-rtt` dataset (4-core laptop, one thread), the detection
  stage takes a median of 0.46 s per window instead of 6.28 s (66 s instead of 1,013 s in
  all) and adds 17 MB to the process instead of 104 MB; with `bcp_standardize: false`,
  0.44 s instead of 2.59 s. The run time no longer depends on how many change points the
  series holds, and above 8,192 intervals the memory grows with the length of the series
  instead of its square: 11,520 intervals, which did not fit in 4 GB before, take 16 s.
  Every window gives the same change point indices as before (probabilities within
  4e-11), the harness of `docs/EVALUATION.md` gives the same tables, and the paper dataset
  still gives 35 periods, 15 of them congested (28 and 14 with `bcp_standardize: false`).
  The `bcp` extra therefore requires `bayesian-changepoint` >= 1.3.0 (it was >= 1.2); with
  an older one installed the detector says so. See `docs/EVALUATION.md`.
- The in-browser demo's NumPy port of the Bayesian detector
  (`huggingface/space-static/bcp_numpy/`) follows `bayesian-changepoint` 1.3.0: it adds
  `offline_changepoint_marginals`, tested against the PyTorch function and against the
  column sums of its own table (within 1e-9), and keeps `offline_changepoint_detection`
  for Jitterbug 2.7.0, which both demos still pin. The demos change nothing until they pin
  a release with this change; measured in Pyodide under Node with this checkout, the
  detector then takes 0.5 s instead of 5.4 s at 1,440 intervals and 1.2 s instead of 25 s
  at the limit of 3,000, where it adds 42 MB to the heap instead of 445 MB.
  `tools/evaluation/profile_bcp.py` has a `pyodide-src` back end for that measurement and
  no longer reports the rows of the table.
- The two Hugging Face demos (`huggingface/space/`, `huggingface/space-static/`) run
  Jitterbug 2.7.0. Their `bcp` detector therefore standardizes its input
  (`bcp_standardize`): on the paper dataset it reports 35 periods, 15 of them congested
  (28 and 14 with 2.6.0). `ruptures` is unchanged. The in-browser demo's NumPy port of
  `bayesian-changepoint` needed no change. The run times in the two READMEs are measured
  again: at the demos' limit of 3,000 intervals `bcp` takes about twice as long as with
  2.6.0 (39 s in the browser and 35 s natively on a 2-core laptop), in the same memory.

## [2.7.0] - 2026-12-18

### Added

- Evaluation harness and profiling for change point detection and congestion inference
  (`tools/evaluation/`, not part of the package; no change in behavior).
  `evaluate.py run` measures every named configuration of `configs.yaml` on the Hugging
  Face dataset with the same code: detection probability of changes planted in quiet real
  stretches at their real level, change points on `no_congestion` days, day-level
  agreement with the TSLP labels at the change point stage and at the final congestion
  inference, and how much is detected at all; it writes JSON and a Markdown table, runs
  against another checkout with `--jitterbug-src`, has a `--quick` mode (new `evaluation`
  CI job) and `evaluate.py report` puts several runs side by side. `profile_bcp.py`
  measures runtime and peak memory of the Bayesian detector against the series length,
  with the PyTorch library, with the in-browser demo's NumPy port and inside Pyodide, and
  of `ruptures`. `docs/EVALUATION.md` has the method, its limits, the baseline of this
  release and the profile.
- Database sources: ClickHouse (`clickhouse` extra, SQL), InfluxDB 2 (`influx`
  extra, Flux), InfluxDB 3 (new `influxdb3` extra, SQL or InfluxQL) and DuckDB (new
  `duckdb` extra, SQL over Parquet/CSV globs, attached SQLite/PostgreSQL databases and
  object storage). `analyze`, `validate`, `inspect`, `visualize` and `replay` take a
  source URI in place of the file (`clickhouse://host/db`, `influxdb2://host?org=ORG`,
  `influxdb3://host/db`, `duckdb:`, `duckdb:///path.db`) with `--query` or
  `--query-file`, or a named profile from the new `sources:` section of the
  configuration file with `--source NAME`. Query results go through the same column
  mapping, units, row policies, `--series` and `--group-by` as files; datetime time
  columns load without `--time-unit`, and InfluxDB results default to `_time`/`_value`
  (Flux) or `time` (InfluxDB 3). `inspect` reports the source, the query and the
  columns. Passwords and tokens are read only from environment variables
  (`CLICKHOUSE_PASSWORD`, `INFLUXDB_V2_TOKEN`, `INFLUX_TOKEN`, or the variable named by
  `password_env`/`token_env`); a URI or profile holding one is rejected, client errors
  and log records are redacted, and the dataset metadata records the source kind,
  host/database and query text, never a secret. Python: `SourceConfig`,
  `DataLoader.load_from_source`/`load_series_from_source`,
  `JitterbugAnalyzer.analyze_from_source`/`analyze_series_from_source`,
  `jitterbug.io.sources`. See `docs/DATA_SOURCES.md`.
- `huggingface/dataset/`: card, manifest and scripts (`validate.py`, `publish.py`,
  `download.py`) for the anonymized TSLP RTT dataset that accompanies the PAM 2022 paper,
  hosted on Hugging Face as
  [`estcarisimo/jitterbug-tslp-rtt`](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
  and linked from a README badge. The data is not in this repository.
- `huggingface/space/`: a Gradio demo for a Hugging Face Space. It analyzes a series of
  that dataset or an uploaded file with the released package and shows the change points,
  the congested periods and the dataset's daily labels.
- `huggingface/space-static/`: the same demo as a static page for a free Hugging Face Space.
  It is live at <https://huggingface.co/spaces/estcarisimo/jitterbug>, with a badge in the
  README.
  Jitterbug 2.6.0 runs in the visitor's browser with Pyodide 0.29.5, in a Web Worker, with a
  WebAssembly wheel of `ruptures` built from its PyPI source
  (`tools/build_ruptures_wasm_wheel.sh`, reproducible byte for byte). Its default detector
  is `bcp`, on `bcp_numpy/`, a NumPy port of the offline detector of `bayesian-changepoint`
  1.2.2 (which needs PyTorch, absent from the browser), installed under that package's import
  name; a note at the top of the page says so. The port agrees with the real package within 5e-13 on
  log-probabilities, and on the paper dataset BCP with either jitter method gives the same
  periods as native `jitterbug analyze` (28, 14 congested); `ruptures` stays available. A
  dataset series is read with HTTP range requests. The new `space-static` CI job compares
  the page's results in Pyodide with the native CLI.

### Changed

- **Results of `--algorithm bcp` change.** The Bayesian detector now runs on the minimum RTT
  standardized as `(x - median) / scale`, where `scale` is a robust estimate of the noise around the
  current level (`1.4826 * MAD(first differences) / sqrt(2)`; fallbacks for quantized and constant
  series), instead of on the raw values. The detector's model has a fixed prior that expects segment
  means near 0 and a noise variance near 1 (`StudentT()` of `bayesian-changepoint`: `mu0 = 0`,
  `kappa0 = alpha0 = beta0 = 1`), so on raw milliseconds what it found depended on the baseline RTT
  and on the unit, not on the size of a change relative to the noise: a 5-sigma step found on a 5 ms
  baseline was missed on a 50 ms one, and series with a 55 ms baseline and daily 15 ms congestion
  episodes got no change point at all. The transformation is an empirical-Bayes choice of the
  prior's location and scale on the same model (`mu0 = median`, `beta0 = scale²`); the library is
  unchanged. Adding a constant to a series or changing its unit now leaves the change points
  unchanged, and times, jump magnitudes and everything else in the results stay in the units of the
  data. On the 115 series of
  [`estcarisimo/jitterbug-tslp-rtt`](https://huggingface.co/datasets/estcarisimo/jitterbug-tslp-rtt)
  (157 windows of 15 days), windows without any change point go from 8 to 0 and days that the
  dataset labels `congestion` with at least one change point from 69 % to 97 %; with the default
  jitter method, the days with an inferred congested period go from 60 % to 89 % of the `congestion`
  days and from 7 % to 15 % of the `no_congestion` days (KS test: 47 % to 51 %, and 3 % to 5 %). The
  labels are the output of another method (TSLP), not ground truth: these are rates of agreement and
  disagreement with it. The detector reports about three times as many change points, so results
  have more and shorter periods, and its run time, which depends on the data, goes up with them: on
  those windows (about 1,400 bins) the detection stage takes 2.4 times the CPU time (median 2.8 s to
  6.8 s on a 4-core laptop); its memory is unchanged and the standardization itself takes under a
  millisecond. On the paper dataset BCP gives 35 periods and 15 congested with either jitter method
  (28 and 14 before): 14 of the paper's 15 periods are recovered as before, and the hour before the
  episode of December 3, when the minimum RTT is already 2 to 3 ms above the baseline, becomes a
  congested period of its own. `change_point_detection.bcp_standardize: false` restores the raw
  input and reproduces the earlier results. `ruptures`, the default detector, and the incremental
  online back end (`bocpd`) are not affected. The sliding-window online back end
  (`streaming.backend: window`) with `bcp` is: on the paper dataset it gives 36 periods instead of
  30, and half of its final verdicts now wait for the window to move past weak change points that
  come and go between reruns (see `docs/ONLINE_MODE.md`); its change points and provisional verdicts
  are not delayed.
- `DataLoader.load_from_influxdb` runs through the new database source layer: its
  errors are redacted, `input.series` applies, and an `input.time_column`/`rtt_column`
  mapping is honored instead of being replaced by `_time`/`_value`.
- Configuration validation errors no longer echo the offending input value
  (`hide_input_in_errors`), so that a rejected secret is never printed back.

### Deprecated

- `data_processing.min_samples_per_interval`, `data_processing.outlier_detection` and
  `data_processing.outlier_threshold`. No code has ever read them: they were accepted,
  validated and documented, but no minimum number of samples per interval and no outlier
  filtering was ever applied. They are still accepted through 2.x, with no effect;
  setting one now emits a `DeprecationWarning` and a log warning. They are removed in
  3.0. `jitterbug config --template`, `JitterbugConfig.to_file` and the `metadata.config`
  of result files leave them out unless they were set explicitly, and README and
  `examples/` no longer show them.

## [2.6.0] - 2026-11-26

### Added

- Change point revisions in the online mode (`streaming.revise_change_points`,
  `--revise-change-points` on `stream` and `replay`; off by default, `bocpd` back end
  with the `map` rule). When the MAP rule refines the last change point within
  `min_time_elapsed`, a `revision` event (`start_epoch` the new epoch, `revised_from`
  the old one) replaces the dropped refinement; the open period's provisional verdict is
  emitted again on the revised boundary and its final verdict uses it. State changes
  keep their `id` (the first-reported epoch) and get an update with the new
  `change_epoch` and `revised_from`. `StreamingEvent` and `StateChangeEvent` gain a
  `revised_from` field, `null` elsewhere. On the paper dataset: 8 revisions, 13 instead
  of 8 reference boundaries in the right bin, mean offset 15.2 instead of 18.1 min, 19
  instead of 20 within 30 min, no verdict changed. `score` applies revisions and adds
  `revisions`, `revision_shift_min_*`, `revision_lag_min_*`, `provisional_superseded*`,
  `boundaries_within_5min` and `boundary_offset_min_*`; `score_state_changes` adds
  `state_changes_revised`. `tools/boundary_revisions.py` prints the comparison table of
  `docs/ONLINE_MODE.md`.
- Flexible input. A new `input` configuration section (`InputConfig`) sets the time,
  RTT, source and destination column names; the time unit (`s`, `ms`, `us`, `ns`,
  ISO 8601 strings with `iso`, or `auto` to infer it); the RTT unit (`ms`, `us`, `s`,
  `ns`, converted to milliseconds); and explicit row policies for duplicate
  timestamps (`keep`, `first`, `min`, `error`), out-of-range RTTs (`drop`, `error`)
  and unsorted rows (`sort`, `error`). The defaults are the previous behavior.
  `analyze`, `validate`, `visualize` and `replay` take `--time-column`,
  `--rtt-column`, `--time-unit` and `--rtt-unit`, which override the configuration
  file; `validate` also takes `--config`. See `docs/INPUT_FORMATS.md`.
- TSV input (`.tsv`, `.tab`), and CSV files separated by tabs or semicolons (the
  separator is detected from the header, or set with `input.delimiter`).
- Generic JSON lines input: one flat object per line, mapped like CSV columns.
  `.json`/`.jsonl`/`.ndjson` files are read as scamper output when they contain
  scamper ping or bookkeeping records and as generic JSON lines otherwise;
  `--format scamper` and `--format jsonl` force one reader.
- gzip (`.gz`), bzip2 (`.bz2`) and xz (`.xz`) compressed input and output, like
  `.zst`, with the standard library only.
- Multi-series input. `input.group_by` (`--group-by` on `analyze`) names the columns
  that identify a series (`source`, `destination` or any raw column such as a probe id);
  each series is loaded with the row policies applied on its own and analyzed
  separately, and a series too short to analyze is reported as skipped with its reason.
  Grouped JSON output is one document with a `series` list of `{key, result}` or
  `{key, skipped_reason}` entries; CSV and Parquet gain leading key columns; the console
  prints one row per series. `input.series` (`--series NAME=VALUE` on `analyze`,
  `validate`, `visualize` and `replay`) keeps only matching rows. Python:
  `DataLoader.load_series`, `JitterbugAnalyzer.analyze_series_from_file` /
  `analyze_series_from_dataframe` / `save_series_results`. Single-series output is
  unchanged. A file holding several paths with neither setting is still analyzed as one
  series, now with a warning naming how many there are and the `--group-by` that
  separates them (`metadata["source_destination_pairs"]` counts the (source,
  destination) pairs). Each grouped dataset records its key in
  `metadata["series_key"]`. See `docs/INPUT_FORMATS.md`.
- `jitterbug inspect FILE`: a dry run of loading that reports the format and compression,
  the column mapping and units in effect (including what `time_unit: auto` inferred), how
  many rows each row policy would drop or reorder, and the series in the file with their
  sample counts, time ranges, median sampling interval, largest gap and duplicate
  timestamps; `--json` for machine-readable output.
- State changes in the online mode: `jitterbug.streaming.StateChangeTracker` follows either
  back end and reports transitions of the path between `baseline` and `congested`, first
  `suspected` from the latency jump of the new period's first closed bin
  (`streaming.state_change_bins`), then `confirmed` or `retracted` by the provisional and
  final verdicts, with a stable id, timestamps and the evidence. `jitterbug stream
  --state-changes` prints them as JSON lines (`--events none` for those alone),
  `--on-state-change CMD` runs a command per change with the JSON on stdin, and
  `jitterbug replay` reports their counts and lead times. On the paper dataset every
  suspected change is confirmed, 30 min (KS) or 2.5 h (dispersion) before the provisional
  verdict. Both back ends gain a read-only `open_period_bins()`; their events are
  unchanged. See `docs/ONLINE_MODE.md`.
- `context7.json` at the repository root so Context7 indexes `docs/` and `examples/`.
- More input formats on the reader registry (see `docs/INPUT_FORMATS.md`):
  Parquet (`.parquet`, `.pq`) and Arrow IPC/Feather (`.arrow`, `.feather`, `.ipc`,
  `.arrows`) through the new `parquet` extra (pyarrow; also in `all`), with columns mapped
  by the `input` settings and timestamp-typed time columns read without `--time-unit`
  (the extra also covers the existing `--output-format parquet`, which needed pyarrow
  installed by hand);
  RIPE Atlas ping results (`--format atlas`), as the API's JSON array or one result per
  line, with timeouts and errors counted in the metadata; and `ping -D` / `fping -D` text
  output (`--format ping|fping`), which is an error without the `-D` timestamps. Files with
  several destinations or Atlas probes are one series unless `--group-by` or `--series`
  separates them (`--group-by prb_id,msm_id,destination` for Atlas, `--group-by
  destination` for ping and fping), with a warning that says so. `.json`
  files holding Atlas results, `.txt`/`.log` files holding ping or fping output, and
  Parquet/Arrow files with any name (by their magic bytes) are detected automatically;
  JSON arrays of flat objects now load as generic JSON lines. Compressed Parquet and Arrow
  files (`rtts.parquet.gz`) are rejected, as compressed Parquet output already was.
- `jitterbug stream --format ping|fping` reads `ping -D` / `fping -D` output directly
  (`ping -D host | jitterbug stream --format ping`); reply lines without a timestamp are
  skipped with one warning. The default, `--format csv`, is unchanged.
- The documentation site serves `/llms.txt` and `/llms-full.txt`, generated by the
  `mkdocs-llmstxt` plugin (the `docs` dependency group). `llms.txt` indexes the
  guides and the API reference; `llms-full.txt` is those pages in one file. The
  README links both.
- PyPI project URLs for the PAM 2022 paper (`Paper`), the changelog (`Changelog`),
  and `llms.txt`. Keywords also cover latency, round-trip time, congestion
  inference, change-point detection, and network measurement.

### Changed

- Loading is split into readers (`jitterbug.io.readers`, one per format, registered by
  name and extension) and a single normalizer (`jitterbug.io.normalize`) that applies
  the column mapping, units and row policies; `DataLoader.load_from_dataframe` is a
  thin wrapper around it. `--format` lists the registered formats (`csv`, `tsv`,
  `json`, `scamper`, `jsonl`). Error messages for a missing column now list the
  columns that exist, and an infinite time or one outside the years 1–9999 is a
  `ValueError` naming the column instead of an `OverflowError`. Dataset metadata
  gains `time_column`, `time_unit`, `time_unit_inferred`, `rtt_unit`,
  `duplicate_rows` and `duplicates_removed` (and `delimiter` or `invalid_lines`,
  depending on the reader).
- A `.json`/`.jsonl` file without any scamper record is now read as generic JSON
  lines instead of failing with "No valid RTT measurements".
- `CITATION.cff` has a top-level `repository-code`, an abstract, and keywords. The
  code URL was nested under the author, which Citation File Format does not allow
  on a person. Zenodo copies the abstract and keywords into the software record's
  description and subjects.
- Locked dependency releases that fix the vulnerabilities `pip-audit` and Dependabot
  flag: Pillow 13.0.0, tornado 6.6.1, soupsieve 4.1, filelock 4.2.10, and
  virtualenv 21.14.13. The first four no longer install on Python 3.10 (see
  *Removed*).

### Removed

- **Python 3.11 or newer is required** (was 3.10). Python 3.10 reached end of life in
  October 2026, and the fixed releases of Pillow (13.0.0), tornado (6.6), soupsieve
  (4.0.0) and filelock (4.2.1) no longer install on it, so the Python 3.10 fork of the
  lockfile kept every open Dependabot alert alive (Pillow through the `visualization`
  extra, tornado and soupsieve through `jupyter`, filelock through `bcp` and the `dev`
  group). The lockfile now resolves those packages to fixed releases only. CI tests
  3.11–3.13, and ruff targets `py311` (`datetime.UTC` replaces `timezone.utc`).
  The lockfile covers Python 3.11.5 and newer (`[tool.uv] environments`), because
  soupsieve 4 needs 3.11.5; emscripten is left out of it, since torch has no wheels
  there.

## [2.5.0] - 2026-10-09

### Added

- Jitter dispersion in the online mode. `JitterAnalyzer.compute_causal_jitter_dispersion`
  applies the offline filters (moving IQR, moving average) as trailing windows, so a value
  never depends on later bins; the series is the offline one delayed by 6 bins at the default
  orders and the threshold keeps its meaning. Both online back ends now follow
  `jitter_analysis.method` for provisional and final verdicts (the config default,
  `jitter_dispersion`, included; 2.4.0 always used the KS test online). A provisional verdict
  with dispersion waits until the open period holds 12 dispersion values. `jitterbug stream`
  and `jitterbug replay` take `--method`; `tools/replay_online.py` too. On the paper dataset
  BCP + causal dispersion recovers 14 of the 15 reference periods of the paper's dispersion
  output with none spurious, like the offline pipeline, with no provisional flips; pinned in
  `tests/test_paper_regression.py` (`TestOnlineDispersionReplay`) and in the back ends table
  of `docs/ONLINE_MODE.md`.

### Changed

- The online mode no longer forces the KS test: with the default configuration it uses jitter
  dispersion, like `jitterbug analyze`. Pass `--method ks_test` (or set
  `jitter_analysis.method`) for the 2.4.0 behavior.

## [2.4.0] - 2026-10-09

### Added

- Online (streaming) mode. `jitterbug.streaming.OnlineJitterbug` consumes RTT samples one
  at a time and emits change points and congestion verdicts as events: causal minimum-RTT
  bins feed the Bayesian online change point detector of `bayesian-changepoint` 1.2 (`bcp`
  extra), a change point is declared when the MAP run length drops, and each period gets a
  provisional verdict (latency jump + KS test on the samples so far) and a final one when
  the next change point closes it. Settings are the `streaming` section of `JitterbugConfig`
  (`StreamingConfig`); the bin width, latency jump threshold, significance level and device
  come from the shared sections. `jitterbug stream` infers congestion from `epoch,rtt` lines
  on a file or standard input (`--follow`, `--events`) and prints JSON events; `jitterbug
  replay` runs a recorded dataset through the online pipeline and scores it against a
  reference (`--reference`, `--output`). On the paper dataset it recovers 14 of the 15
  reference congestion periods with none spurious, like the offline pipeline, and reports
  congestion onsets 15 min after they start (median; 90 min max); pinned in
  `tests/test_paper_regression.py` (`TestOnlineReplay`). See `docs/ONLINE_MODE.md`.
  Tools: `tools/replay_online.py` (replay and score, `--sweep`, a flag for every online
  setting) and `tools/prefix_experiment.py` (how retrospective the offline pipeline is).
- A second online back end, `streaming.backend: window` (`jitterbug stream --backend window`):
  the offline sequential pipeline rerun on a trailing window (`window_hours`, default 72)
  every `rerun_every_bins` closed bins, emitting a change point once it has been placed
  within two bins of the same spot in `stable_runs` consecutive reruns, and final verdicts
  as a contiguous chain whose boundaries are the emitted change points. It works with any
  detector and jitter method and needs no new algorithm, at about 0.1 s per bin with BCP on
  the paper dataset. Events carry `jitter_method` and `jitter_metric`.
  `docs/ONLINE_MODE.md` compares the two back ends (table produced by
  `tools/compare_online_backends.py`, the 4-bin-cadence row pinned in
  `tests/test_paper_regression.py`); `jitterbug.streaming.create_online_analyzer` picks the
  back end, and `two_period_verdict` is the decision rule both share.

- Runtime comparison across releases (`docs/PERFORMANCE.md`) and the script that produces
  it (`tools/benchmark_versions.py`). On the paper dataset with BCP + KS, 2.3.0 takes
  2.8 s against 16.6 s for 1.0.0 (the gain comes from `bayesian-changepoint` 1.2); with
  ruptures + KS, 2.1 and later are 1.5× faster than 2.0 thanks to the CSV loader (the
  same holds with jitter dispersion). Raw measurements in
  `examples/network_analysis/benchmarks/`. The runtime table in `docs/ALGORITHM_USAGE.md`
  now shows measured numbers.
- `docs/PERFORMANCE.md` credits the Bayesian change point library work behind the BCP
  numbers (hildensia/bayesian_changepoint_detection #50, #76, #96, #100, #103, #106), with
  Jitterbug's BCP + KS runtime and results for each library version it used. The README
  links the library's upstream repository and documentation instead of the fork.
- `docs/PERFORMANCE.md` correction: Jitterbug 2.0 with BCP 1.0 did not "take more than an
  hour" because of the library alone. On the CPU it takes 118 s (34 periods); the hour was
  on Apple's MPS, which BCP 1.0 picked by default. `tools/benchmark_versions.py run
  --hide-mps` measures the CPU case.

## [2.3.0] - 2026-09-24

### Added

- Zstandard (`.zst`) input and output. A path ending in `.zst` is decompressed on read
  (`jitterbug analyze rtts.csv.zst`; the extension before `.zst` picks the format) and
  compressed on write (`--output results.json.zst`, `results.csv.zst`, and the same in
  `ResultExporter` and `JitterbugAnalyzer.save_results`). New `zstd` extra
  (`zstandard`, only needed before Python 3.14, which has `compression.zstd`), included
  in `all`. `.parquet.zst` is rejected, since Parquet is already compressed. See
  `docs/INPUT_FORMATS.md`.

### Changed

- Text inputs and outputs (CSV, scamper JSON, JSON and CSV results) are read and written
  as UTF-8 instead of the platform's default encoding.

## [2.2.0] - 2026-09-24

### Added

- Non-sequential (clustering) analysis mode: `analysis_mode: clustering` /
  `jitterbug analyze --mode clustering`. Minimum-RTT intervals are clustered by
  (minimum RTT, jitter IQR) with a Gaussian mixture (components chosen by BIC), k-means,
  or k-means with the silhouette-best k (`clustering.algorithm`, `--clustering-algorithm`);
  every cluster is compared with the lowest-latency one by latency jump and a KS test on
  raw jitter, wherever its intervals fall in time; a temporal smoothing
  (`clustering.min_period_intervals`, default 2) merges the per-interval verdicts into
  periods. Output is the usual `CongestionInferenceResult`, with a `clustering` summary
  in the metadata. On the PAM 2022 dataset the GMM recovers 15 of the 15 reference
  congestion periods; its 2 extra periods are at the two ends of the data, where the
  minimum RTT is elevated but the sequential reference cannot give a verdict (sequential
  BCP + KS: 14/15, 0 extra). New
  `clustering` extra (scikit-learn), included in `all`; guide in
  `docs/CLUSTERING_MODE.md`. The sequential mode stays the default and is unchanged.
- Clustering mode: `clustering.min_ks_statistic` (default 0.1) requires the KS statistic,
  not only the p-value, to show a jitter change. Clusters pool thousands of samples, so
  the p-value is significant for negligible differences (p < 1e-49 for every cluster of
  the PAM 2022 dataset, including one at the baseline's latency, whose statistic is
  0.088; the congested clusters are at 0.21–0.32). `clustering.latency_threshold`
  (default: `latency_jump.threshold`) sets a latency threshold for this mode alone.
  Results on the PAM 2022 dataset are unchanged.
- Documentation site built with MkDocs (Material theme): the guides in `docs/`, an API
  reference generated from the docstrings, and the README, changelog, contributing
  guide and citation included from the root files. CI builds it with `--strict` and
  validates `CITATION.cff` on every PR; `.github/workflows/pages.yml` publishes it to
  GitHub Pages from `main`. New `docs` dependency group.
- The documentation is online at <https://estcarisimo.github.io/jitterbug/>: README badge,
  the `Documentation` project URL (shown on PyPI from the next release) and the
  repository website point to it.

### Changed

- American English is now a documented convention (`AGENTS.md`, `CONTRIBUTING.md`,
  the review brief). Existing British spellings in docs, comments, the changelog and
  one test name (`test_unrecognizable_content_is_an_error`) were corrected; no public
  function, method, option or message changed.
- README: the extras table lists `jupyter`.

## [2.1.1] - 2026-09-23

### Added

- `.github/workflows/publish.yml`: publishing a GitHub release uploads the tag's sdist
  and wheel to PyPI with Trusted Publishing (OpenID Connect, no stored token), after
  checking that the version matches the tag and smoke-testing the wheel, then attaches
  both files to the release. A manual run uploads an existing tag to TestPyPI or PyPI.

### Changed

- README links and the figure use absolute GitHub URLs, so they work on the PyPI
  project page.
- First release on PyPI: `pip install jitterbug-inference`. README (with a PyPI badge),
  `docs/INSTALLATION.md`, `AGENTS.md` install instructions updated accordingly.
- `CODE_OF_CONDUCT.md`: incidents are reported privately through GitHub (maintainer
  profile, the repository's private reporting form, GitHub's *Report content*); the
  document no longer lists an email address.

## [2.1.0] - 2026-09-23

Maintenance release: the project is back to a maintainable state, with CI, a
protected `main`, tests, and only the components that work. Jitterbug is now a
library plus a CLI with two change point detectors (`ruptures` and the paper's
Bayesian `bcp`, now installed from PyPI as `bayesian-changepoint`); the REST API,
Docker image, experimental detectors and plotly dashboards described in 2.0.0 are
gone (see *Removed*). Python 3.10 or newer is required. The distribution is renamed
`jitterbug-inference`; installation is from GitHub, there is no PyPI release yet.

### Added

- CLI tests for `validate` (metrics table, `--verbose`, contract violations, missing
  file), `config --template` (YAML/JSON to stdout and round trip through a file) and the
  error paths of `analyze` (bad input, unknown method), completing the CLI coverage item
  of the roadmap.
- `docs/INPUT_FORMATS.md`: the input contract (columns, units, ordering, what is dropped
  and why) for CSV, scamper JSON, DataFrames and InfluxDB, linked from the README.
- Unit tests for `analysis/` (latency jumps, jitter dispersion, KS test, the congestion
  state machine) and `io/` (CSV, DataFrame, scamper JSON, format inference, mocked
  InfluxDB, validation, the JSON/CSV/summary exporters) on small synthetic series.
  Coverage 23 % → 84 %; CI now fails below 75 %.
- `tests/test_paper_regression.py`: golden counts for both detectors on the PAM 2022
  dataset (ruptures + jitter dispersion: 22 periods / 11 congested; BCP + KS test:
  34 / 14) and overlap-based agreement with the paper's reference intervals (11/15 and
  13/15 recovered, no spurious detections). A dedicated CI job runs the Bayesian half
  with the `bcp` extra; Linux resolves torch from the CPU wheel index.
- `tests/test_cli.py::test_visualize_writes_the_standard_plots`: first test of the
  visualization code path (headless, `MPLBACKEND=Agg`).
- `bcp_device` option in `change_point_detection` (default `cpu`). The Bayesian library
  picks a GPU when it sees one, and on Apple Silicon that made the paper's configuration
  take over half an hour; on CPU it takes about two minutes. The value is validated
  (`cpu`, `cuda` or `mps`), and a test with a mocked backend checks that it reaches
  both the likelihood and the detection call.
- `get_available_algorithms()` now reports only the detectors whose packages are
  installed (`importlib.util.find_spec`), with tests.
- Continuous integration on GitHub Actions: ruff lint and format checks, mypy
  (blocking since #19), `pip-audit` over the locked dependency set, tests on Python 3.10–3.13
  (Ubuntu) and 3.12 (macOS) with a CLI smoke test on the bundled PAM 2022 dataset,
  and a build job that installs the wheel in a clean environment. (#4)
- `tests/test_cli.py`: first tests for the command-line interface, run through Typer's
  `CliRunner`. (#5)
- Extras `rbeast` and `adtk` for the corresponding change point back ends, which the
  code already supported but no extra declared. `bayesian` is kept as a deprecated
  alias of `bcp`. (#5)
- Pre-commit configuration (ruff plus file hygiene hooks), Dependabot for GitHub
  Actions and Python dependencies, and a committed `uv.lock`. (#4)
- Community and policy files: `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `AGENTS.md`, `CITATION.cff`, `CODEOWNERS`, issue and pull request templates.

### Changed

- The `bcp` extra now installs the Bayesian library from PyPI as
  **`bayesian-changepoint>=1.2`** (the import name `bayesian_changepoint_detection` is
  unchanged), replacing the unmaintained upstream release and the git dependency used
  during development. `git` is no longer needed to install any extra, and a wheel of
  Jitterbug no longer carries a direct URL dependency. The new release fixes the offline
  segment likelihoods and the detection performance: on the PAM 2022 dataset the
  paper's configuration (`--algorithm bcp --method ks_test`) runs in about four seconds
  end to end (under one second of detection) instead of two minutes, and yields
  28 periods / 14 congested (was 34 / 14), recovering 14 of the paper's 15 congested
  intervals (was 13) with no spurious detections. Golden values, the example plots and
  summaries, and the timing notes in the docs are updated. The detector no longer
  passes `truncate=-40`, deprecated in 1.2; the exact sum is as fast and matches the
  truncated one to 1e-12 on the paper dataset.
- The distribution is now named **`jitterbug-inference`** (`[project] name`); the
  import package and the `jitterbug` command are unchanged. `jitterbug` on PyPI belongs
  to an unrelated project, so this is the name a future PyPI release will use.
  `jitterbug.__version__` reads the metadata of the new distribution name.
- `docs/INSTALLATION.md` rewritten: install from a clone with uv or pip, or directly
  from GitHub with `pip install "jitterbug-inference[...] @ git+..."`; the extras table;
  notes on the `bcp` extra; verification commands; a troubleshooting table of symptoms
  that actually occur. It and `docs/ALGORITHM_USAGE.md` said `pip install jitterbug[...]`,
  which installs the unrelated project.

- README: `jitterbug visualize` is back in *Usage* (it was left out while broken, #7)
  and `docs/VISUALIZATION_USAGE.md` is in the documentation table; coverage figure
  refreshed.
- Build backend requirement raised to `uv_build>=0.12.14,<0.13` (Dependabot). Building
  from source with an older `uv` CLI still works: it fetches the backend from PyPI.
- `examples/README.md` and `examples/network_analysis/README.md` rewritten to match the
  directory: setup with `uv sync --extra ...`, the script and the notebooks as the two
  entry points, the dataset described (dates, sizes, what the paper found and what
  Jitterbug recovers), and the reference CSV layout explained. The example scripts no
  longer patch `sys.path`; `results/` and the benchmark outputs are ignored by git.
- Code review policy: PRs are reviewed by an independent, fresh-context session
  following `.github/REVIEW.md` (today a Claude Sonnet subagent) instead of GitHub
  Copilot; merge requires `APPROVE` on the final commit. `AGENTS.md`, `CONTRIBUTING.md`
  and the PR template updated.
- Input validation happens once, at the edge, in `DataLoader.load_from_dataframe`
  (CSV and InfluxDB go through it too): rows with a missing epoch or RTT, a non-positive
  RTT, or an RTT above `MAX_RTT_MS` (10 s) are dropped with a warning and counted in
  `metadata["dropped_rows"]`; unsorted rows are sorted (stable) with a warning instead of
  being rejected; a non-numeric cell is a `ValueError` naming the column and value. Before,
  the first bad row surfaced as a Pydantic error from inside the loading loop. The loop
  itself is vectorized: the bundled dataset loads in 0.1 s instead of 1 s.
- The scamper JSON reader applies the same RTT bounds per response: a `ping` response
  with an RTT of 0 (a timeout) or above 10 s no longer makes the whole file fail with a
  Pydantic error; it is dropped with a warning and counted in
  `metadata["dropped_responses"]`.

- Dependency floors raised to releases that support Python 3.10 (`numpy>=1.24`,
  `pandas>=2.0`, `scipy>=1.10`, `pydantic>=2.5`, `pydantic-settings>=2.1`,
  `ruptures>=1.1.9`, `typer>=0.12`, `rich>=13`); `click` and `requests` were declared
  but never imported and are no longer dependencies.
- `bandit` runs in the CI lint job (clean at the time of writing).
- mypy passes with `disallow_untyped_defs` on the whole package and is now a blocking CI
  check. Pydantic models use `model_config = ConfigDict(...)` / `SettingsConfigDict`
  and `model_dump()` instead of the deprecated `class Config` / `.dict()`; the two
  remaining test warnings are from third-party libraries.
- README rewritten in the project's canonical layout: features, quick start, usage,
  configuration, architecture, development, example output, citation. The table of
  contents, the duplicated installation sections and the `pip install jitterbug`
  instructions are gone; every command was run before being documented. The REST API,
  Docker and `visualize` command are not documented until they work (#6, #7).
- **Python 3.10 or newer is required** (was 3.8). (#4)
- All temporary ruff ignores are gone except `B008` (Typer's `Option(...)` defaults):
  `pathlib` everywhere (`Path.open`, `/`, `mkdir`, `iterdir`), `raise ... from` inside
  every `except`, collapsed nested conditions, no line over 100 characters. `tools/`
  scripts no longer patch `sys.path` to a directory that does not exist. Behavior
  unchanged (CLI output on the bundled dataset is identical).
- `pyproject.toml` is the single source of packaging metadata; `setup.py`,
  `requirements.txt`, `requirements-new.txt` and `install_dev.sh` are gone. The build
  backend is `uv_build`. Development tools live in the `dev` dependency group, so
  `uv sync` installs them. (#5)
- `jitterbug.__version__` and the API's reported version are read from package
  metadata instead of hard-coded strings. (#5)
- Code style is enforced by ruff (line length 100) instead of black, isort and flake8;
  type annotations use the Python 3.10 syntax (`X | None`, `list[str]`). (#4)
- The Docker image installs from `pyproject.toml`. (#5)

### Fixed

- A file with an unknown extension whose content is not text raises the documented
  `ValueError("Cannot infer format ...")` instead of leaking `UnicodeDecodeError`.
- `load_from_influxdb` computed epochs as `astype(int) / 1e9`, which assumes nanosecond
  timestamps; pandas 3 parses `_time` at microsecond resolution, so every epoch was
  1000× too small. The conversion is now resolution-independent. Found by running the
  mocked InfluxDB tests in CI, where the `influx` extra is absent (a stub module now
  stands in for it).
- `verbose: true` in a configuration file had no effect from the CLI: the command
  installs a logging handler before reading the file, and the analyzer's second
  `basicConfig` was a no-op. The analyzer now sets the `jitterbug` logger level.
- The two analysis notebooks in `examples/` run again: they imported `requests` (no
  longer a dependency), read fields that do not exist on the result models
  (`start_time`, `confidence_score`, `jitter_ratio`, `ks_statistic`), and their "REST
  API" sections exercised the server removed in this release. Executed end to end with
  `nbconvert` before committing.
- Change point timestamps are timezone-aware UTC, like the measurements they come from.
  They used to be naive local time, so `start_timestamp`/`end_timestamp` in results
  files and the CLI table depended on the machine's timezone (the epochs were always
  right). The CLI table columns are now labeled `Start (UTC)` / `End (UTC)`.
- `DataLoader.validate_data()` returns plain Python numbers and booleans (it used to
  return numpy scalars, which `json.dumps` rejects); CSV datasets record `source: csv`
  and the file path in their metadata; `.jsonl` is recognized as scamper JSON.
- `jitterbug analyze` and `jitterbug visualize` no longer overwrite the `algorithm`,
  `method`, `threshold` and `output_format` values of a `--config` file with the CLI's
  own defaults; a flag now overrides the file only when it is given explicitly. A wrong
  `--algorithm` value is rejected with Pydantic's message instead of failing later.
- `jitterbug visualize` works again: it now writes the five matplotlib figures through
  `JitterbugPlotter.save_all_plots` and prints the summary. It used to abort with
  `'CongestionInference' object has no attribute 'timestamp'` (#7). The
  `--static-only`/`--interactive-only` flags are gone; `--prefix` is new. When the
  analysis yields no inferences the confidence heatmap is an empty placeholder instead
  of an `imshow` error, so the command still writes its five files.
- Time axes in every plot use matplotlib's automatic date locator and concise formatter
  instead of one labeled tick per hour, which produced an unreadable axis on multi-day
  series.
- The Bayesian detector no longer swallows exceptions and returns "no change points";
  a failure is raised as `RuntimeError` with the cause attached.
- `JitterbugAnalyzer.analyze()` returns the same `metadata` keys (`total_measurements`,
  `min_intervals`, `change_points`) on its early-return paths as on the full path. (#3)
- Test suite: eight assertions that had drifted from the code, and five tests that
  failed during the last fifteen minutes of every hour. (#3)

### Removed

- `examples/basic_analysis.py` (synthetic two-hour series on which nothing is detected)
  and `examples/output_formats_demo.py` (600 lines, crashed on a PyYAML argument, still
  used Pydantic v1 `.dict()`). `examples/network_analysis/basic_analysis.py` is the
  script example.
- The `influx` *file* format: `--format influx` and `.flux`/`.influx` files were routed to
  a placeholder that raised `NotImplementedError`. Loading from an InfluxDB server through
  `DataLoader.load_from_influxdb()` is unchanged. Format inference now fails with a clear
  message instead of guessing `influx` for anything it does not recognize.
- Dead code in `analysis/`: `LatencyJumpAnalyzer.analyze_detailed`,
  `CongestionInferenceAnalyzer._apply_inference_logic` and `_post_process_inferences`
  implemented alternative rules that nothing called.
- **The plotly dashboard and interactive modules** (`visualization/dashboard.py`,
  `visualization/interactive.py`), the `plotly` dependency, `examples/visualization_demo.py`
  and the generated `interactive_bcp_ks/timeline.html`. They had no tests, the dashboard
  crashed on every real result (#7), and the demo called a method that does not exist.
  `docs/VERSION_COMPARISON.md`, a 1.x-versus-2.x page that described all of the removed
  components as features, is gone too.
- **The experimental `torch`, `rbeast` and `adtk` detectors** and their extras. None of
  them was evaluated in the paper; `torch` was a heuristic rather than a trained model,
  and `rbeast`/`adtk` silently fell back to an internal statistical method when their
  package was missing while still labeling the output with the back end's name. The
  detectors are now `ruptures` (default) and `bcp`. `algorithms.py` shrinks from 1 215
  to 318 lines; `examples/interactive_algorithm_selector.py` and the stale plots for the
  removed detectors are gone, and `examples/network_analysis/plots/` was regenerated
  (BCP 14/15, ruptures 11/15, unchanged).
- **The REST API server and the Docker image.** `jitterbug.api`, the `api` extra, the
  `Dockerfile`, `docker-compose.yml`, the entrypoint script, `docs/DOCKER.md` and the two
  related examples are gone. The server had not been able to start since the 2.0
  rewrite (`create_app()` raised on import and `/analyze` called a method that did not
  exist, #6), had no tests, and the Docker image's only entrypoint was that server.
  Jitterbug is a library and a CLI; wrap it in your own service if you need HTTP.
- The DockerHub push, PyPI publish and Codecov upload jobs from CI; none of them had
  working credentials. (#4)
- The `print`-based smoke scripts `test_algorithms.py` and
  `examples/test_new_implementation.py`, replaced by real tests. (#5)

## [2.0.0] - 2025-07-19

Complete rewrite of the PAM 2022 framework: Pydantic models, five change point
detection back ends (ruptures, BCP, PyTorch, Rbeast, ADTK), CSV/JSON/InfluxDB input,
Typer CLI, optional REST API and visualization modules. See the
[pull request](https://github.com/estcarisimo/jitterbug/pull/2).

## [1.0.0] - 2024-03-18

Original implementation accompanying the paper *Jitterbug: A new framework for
jitter-based congestion inference* (PAM 2022).

[Unreleased]: https://github.com/estcarisimo/jitterbug/compare/v2.10.0...HEAD
[2.10.0]: https://github.com/estcarisimo/jitterbug/compare/v2.9.0...v2.10.0
[2.9.0]: https://github.com/estcarisimo/jitterbug/compare/v2.8.0...v2.9.0
[2.8.0]: https://github.com/estcarisimo/jitterbug/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/estcarisimo/jitterbug/compare/v2.6.0...v2.7.0
[2.6.0]: https://github.com/estcarisimo/jitterbug/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/estcarisimo/jitterbug/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/estcarisimo/jitterbug/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/estcarisimo/jitterbug/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/estcarisimo/jitterbug/compare/v2.1.1...v2.2.0
[2.1.1]: https://github.com/estcarisimo/jitterbug/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/estcarisimo/jitterbug/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/estcarisimo/jitterbug/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/estcarisimo/jitterbug/releases/tag/v1.0.0
