# AGENTS.md — Jitterbug

Instructions for AI coding agents (Claude Code, Codex, Cursor, ...) working in
this repository. `CLAUDE.md` includes this file. Humans: see `CONTRIBUTING.md`.

## What this project is

Jitterbug is a Python package (`jitterbug`, `src/jitterbug/`) that infers network
congestion from Round-Trip Time (RTT) time series: it computes minimum-RTT intervals,
detects change points, and classifies each period as congested or not using latency
jumps and either jitter dispersion or a Kolmogorov–Smirnov test. It implements the
method from *Jitterbug: A New Framework for Jitter-Based Congestion Inference*
(PAM 2022). Version 2.x is a rewrite of the original 1.x scripts.

The distribution is named `jitterbug-inference` (`jitterbug` on PyPI belongs to an
unrelated project); the import package and the CLI are still `jitterbug`. It is
on PyPI as `jitterbug-inference` since 2.1.1 (`pip install jitterbug-inference`). Never
write `pip install jitterbug`: that is the unrelated project.

## Layout

```
src/jitterbug/
  analyzer.py            JitterbugAnalyzer: load → min-RTT intervals → change points →
                         latency jumps + jitter analysis → CongestionInferenceResult
  models/                Pydantic v2: rtt_data.py (RTTMeasurement, RTTDataset,
                         MinimumRTTDataset), analysis.py (ChangePoint, LatencyJump,
                         JitterAnalysis, CongestionInference*), config.py (JitterbugConfig
                         and per-stage configs)
  detection/             change_point_detector.py (dispatch by config.algorithm),
                         algorithms.py (RupturesDetector, BayesianChangePointDetector)
  analysis/              jitter_analyzer.py (dispersion, KS test), latency_jump_analyzer.py,
                         clustering_analyzer.py (non-sequential mode, `analysis_mode: clustering`),
                         congestion_inference_analyzer.py
  streaming/             online_analyzer.py (OnlineJitterbug, `backend: bocpd`: causal bins →
                         Bayesian online change point detection → provisional/final verdicts;
                         `bcp` extra), window_backend.py (SlidingWindowJitterbug, `backend:
                         window`: offline pipeline rerun on a trailing window), verdict.py
                         (the two-period rule both share), state_changes.py (StateChangeTracker:
                         baseline <-> congested changes, suspected → confirmed | retracted;
                         CommandHook), replay.py (replay, score, score_state_changes)
  io/                    data_loader.py (DataLoader: file/database/DataFrame entry points),
                         readers/ (one reader per format → raw DataFrame, registered by name,
                         extension, first-line sniffer or magic bytes: delimited.py, jsonl.py
                         + atlas.py + json_records.py, columnar.py (Parquet/Arrow, `parquet`
                         extra), ping.py (ping/fping text, line parsers shared with
                         `stream --format`)), sources/ (database queries → raw DataFrame,
                         registered by kind: clickhouse.py, influxdb.py (v2 Flux, v3 SQL),
                         duckdb.py; uri.py parses `clickhouse://`, `influxdb2://`,
                         `influxdb3://`, `duckdb:`; credentials.py reads secrets from the
                         environment and redacts them), series.py (`series` filters and `group_by` keys
                         on raw rows), normalize.py (the only place for column mapping,
                         units and row policies of `InputConfig`), inspection.py (`inspect`
                         dry run), compression.py, exporters.py
  cli/main.py            Typer CLI: `jitterbug analyze|inspect|validate|config|visualize|stream|replay|
                         version`
  visualization/         plotter.py (JitterbugPlotter, matplotlib)
tests/                   pytest; test_cli.py runs the CLI on the bundled dataset;
                         test_paper_regression.py pins the paper-dataset results
examples/network_analysis/data/raw.csv         PAM 2022 dataset (47 163 RTT samples)
examples/network_analysis/expected_results/    reference output of the paper (BCP + KS)
huggingface/dataset/     card, manifest and validate/publish/download scripts of the Hugging Face
                         dataset estcarisimo/jitterbug-tslp-rtt (the data is not in Git)
huggingface/space/       Gradio demo for a Hugging Face Space: app.py (entry point), demo/
                         (dataset, settings, runner with the limits, figure, page, ui)
huggingface/space-static/ the demo as a static page (free Space): index.html, app.js (page),
                         worker.js (Pyodide in a Web Worker), jitterbug_web/ (Python side),
                         bcp_numpy/ (NumPy port of the bcp detector's library), wheels/
                         (WebAssembly wheel of ruptures, from tools/build_ruptures_wasm_wheel.sh)
tools/                   maintainer scripts (benchmarks, tables of the docs); tools/evaluation/ is
                         the evaluation harness: evaluate.py (CLI: run, report), eval_scoring.py
                         (pure scoring functions), eval_data.py (dataset, windows, hosts),
                         eval_runner.py (the only module that imports jitterbug), eval_report.py,
                         configs.yaml (named configurations), profile_bcp.py + profile_pyodide.mjs
                         + eval_workload.py (runtime and memory of the Bayesian detector)
docs/                    Markdown guides + API stubs, built into the MkDocs site (mkdocs.yml)
```

## Commands

```bash
uv sync --extra visualization              # environment (Python 3.11–3.13 supported)
uv sync --extra bcp                        # + Bayesian back end (bayesian-changepoint)
uv run pre-commit install                  # once per clone
uv run ruff check src/ tests/ examples/ tools/ huggingface/
uv run ruff format src/ tests/ examples/ tools/ huggingface/   # CI checks with --check
uv run mypy src/jitterbug                  # blocking in CI (disallow_untyped_defs)
uv run pytest -m "not slow"                # seconds
uv run pytest                              # + Bayesian regression (~2 s more, needs --extra bcp)
uv run jitterbug analyze examples/network_analysis/data/raw.csv --output /tmp/r.json
uv build                                   # sdist + wheel via uv_build
uv run --group docs mkdocs build --strict  # docs site (mkdocs.yml); `mkdocs serve` to preview
```

## Conventions

- Python 3.11+: `X | None`, `list[str]`, no `typing.Optional/List`. Ruff target `py311`.
- Line length 100. Ruff is the only linter/formatter (no black/isort/flake8).
  `[tool.ruff.lint] ignore` lists temporary exceptions with counts; remove entries as
  you fix them, never add new ones.
- `pathlib.Path` for paths; `logging` with a module-level logger, never `print`, in
  `src/` outside `cli/`.
- NumPy-style docstrings on public API. Type hints on every function.
- American English everywhere: identifiers (functions, methods, parameters, options),
  docstrings, comments, log and error messages, docs, CHANGELOG, commit messages and PR
  text. `analyze`, `visualize`, `behavior`, `color`, `labeled`, `serialize`, not
  `analyse`, `visualise`, `behaviour`, `colour`, `labelled`, `serialise`. `analyses` is
  the plural of *analysis* and is fine. Quoted titles, names and URLs stay as they are.
- All settings live in Pydantic models in `models/config.py`; new options go there,
  then the CLI, then docs.
- Tests: plain functions, fixtures, `parametrize`; small synthetic series; floats via
  `numpy.testing.assert_allclose`. `tests/test_<module>.py` mirrors `src/`.
- Keep `CHANGELOG.md` current: a bullet under `[Unreleased]` for every user-visible
  change. Version lives only in `pyproject.toml` (and `CITATION.cff` at release time).
- Do not edit `uv.lock` by hand; run `uv lock` / `uv add`. CI uses `uv sync --locked`.
- Do not commit generated outputs (`*.png`, `*.html`, results JSON) outside
  `examples/network_analysis/`.

## Things that are easy to get wrong

- Only two detectors exist: `ruptures` (core dependency) and `bcp` (extra). The
  experimental `torch`, `rbeast` and `adtk` detectors were removed in 2.1; do not
  reintroduce silent fallbacks. `get_available_algorithms()` checks with
  `importlib.util.find_spec`, so it only lists what can run.
- The `bcp` detector runs on the standardized minimum RTT by default
  (`change_point_detection.bcp_standardize`; `robust_location_scale` in
  `detection/algorithms.py`: median, and the MAD of the first differences as noise scale),
  because the library's `StudentT()` prior is fixed at `mu0 = 0` and unit scale and misses
  changes on raw milliseconds at high baselines. It is an empirical prior on the same model:
  do not change the library, and keep the transformation on the detector's input only
  (epochs, magnitudes and results stay in the data's units). Changing the estimator moves
  the BCP goldens (35 periods / 15 congested offline, `TestSlidingWindowReplay`; 28 / 14 is
  pinned for `bcp_standardize: false`), the invariance tests in
  `tests/test_change_point_algorithms.py` and the numbers quoted in `CHANGELOG.md`,
  `docs/ONLINE_MODE.md` and the example READMEs. The Hugging Face demos pin a released
  package: they show the new results only after their pins move to a release that has the
  option (their tests name the goldens of both).
- Two analysis modes: `sequential` (default, the paper's method; its results are pinned)
  and `clustering` (`clustering` extra, scikit-learn imported lazily). Changing the
  default mode or the clustering defaults changes golden values in
  `tests/test_paper_regression.py`; update them and the table in
  `docs/CLUSTERING_MODE.md` together.
- The online mode (`jitterbug.streaming`, `stream`/`replay`) has two back ends. `bocpd`
  (default) uses the MAP run-length rule of `bayesian_changepoint_detection.streaming`
  (`bcp` extra); the fixed-delay rules (`decision: lag|window`) always produce spurious
  congested periods on the paper dataset, see `docs/ONLINE_MODE.md`. Both jitter methods
  work online: KS on raw jitter, dispersion through the trailing filters of
  `JitterAnalyzer.compute_causal_jitter_dispersion` (offline series delayed by 6 bins;
  provisional verdicts wait for 12 dispersion values). `window` reruns the offline pipeline
  on a trailing window (any detector; the window start stands in for the index-0 change
  point).
  Both are pinned on the paper dataset in `tests/test_paper_regression.py`
  (`TestOnlineReplay`, `TestOnlineDispersionReplay`, `TestSlidingWindowReplay`); changing
  defaults changes those goldens
  and the table in `docs/ONLINE_MODE.md` (regenerate it with
  `tools/compare_online_backends.py`).
- `streaming.revise_change_points` (off by default; `bocpd` + `map` only) turns MAP
  refinements within `min_time_elapsed` into `revision` events (`revised_from` = old
  epoch) instead of dropping them; the open period then uses the revised start, and
  state changes keep the id of the first-reported epoch. Its goldens are
  `TestRevisionReplay`, its table in `docs/ONLINE_MODE.md` comes from
  `tools/boundary_revisions.py`. `score` applies revisions before scoring.
- The state-change layer (`streaming/state_changes.py`) only reads back-end events and
  `open_period_bins()`; it must never alter the events. Its vocabulary is *state change*
  with status `suspected`/`confirmed`/`retracted`; do not call it an alarm in identifiers,
  options, events or docs. Its goldens are `TestStateChangeReplay`, its table in
  `docs/ONLINE_MODE.md` comes from `tools/state_change_sweep.py`.
- The latency jump test has two thresholds: `latency_jump.threshold` (0.5 ms) and, for
  periods longer than `latency_jump.long_period_hours` (48), `long_period_threshold`
  (2 ms; `null` = the behavior up to 2.8). `LatencyJumpConfig.threshold_for` is the only
  place that picks one. The sequential mode and the `window` online back end (which calls
  `LatencyJumpAnalyzer`) apply it; the clustering mode and `streaming/verdict.py` (`bocpd`)
  read `threshold` alone, and so does `streaming/state_changes.py`, whose state changes are
  not periods; leave them so. The confidence bonus of `CongestionInferenceAnalyzer`
  compares with the applied threshold (`LatencyJump.threshold`). The paper dataset has no congested period that long, so its
  goldens do not depend on it; the tables of "Long periods" in `docs/EVALUATION.md` do.
- `data_processing.min_samples_per_interval`, `outlier_detection` and `outlier_threshold`
  are deprecated no-ops (never read by any code): they warn when set and stay out of
  dumps. Do not implement them in 2.x (it would move the paper goldens). Things to
  remove in 3.0 carry a `remove in 3.0` comment (`git grep "remove in 3.0"`).
- Readers' first-line sniffers run in registration order, which is the import order in
  `io/readers/__init__.py`: ping and fping come before CSV because fping lines contain
  commas. pyarrow is optional (`parquet` extra) and imported lazily; only the `test-bcp`
  CI job installs it, so the Parquet/Arrow tests skip in the other test jobs.
- Database sources (`io/sources/`, `SourceConfig`, `sources:` profiles) never hold a
  secret: passwords and tokens come only from environment variables
  (`CLICKHOUSE_PASSWORD`, `INFLUXDB_V2_TOKEN`, `INFLUX_TOKEN`, or the variable named by
  `password_env`/`token_env`); secret-like settings and URI user information are
  rejected. Client errors go through `run_redacted` (redacted, not chained) and the CLI
  installs `RedactingFilter` on its log handlers; `JitterbugConfig` and `SourceConfig`
  set `hide_input_in_errors` so validation errors do not echo a rejected secret. Client
  libraries are imported lazily inside each back end's `create_client`/`connect` seam,
  which the tests replace with fakes; only DuckDB is tested for real, and only the
  `test-bcp` CI job installs the `duckdb` extra. `sources` is left out of config dumps
  while empty, so result files of file-based runs are unchanged.
- `huggingface/dataset/` holds no data: its Parquet files live only on Hugging Face and
  `manifest.json` pins their digests, so changing the data means a new manifest entry and
  `revision`. Never commit the files, and never run `publish.py --upload` without the
  maintainer's explicit go-ahead in the session. The networks behind the series must stay
  unidentifiable: do not name any, in code, docs, commits or PRs. The scripts declare
  their dependencies inline (PEP 723), so `huggingface_hub` is not a project dependency;
  their tests need `pyarrow` and run in the `test-bcp` CI job.
- `huggingface/space/` runs the released package pinned in its `requirements.txt`, not
  `src/`, through the public API only. Gradio is not a project dependency: its tests skip
  everywhere but in the `space` CI job, which installs that file. `sdk_version` in its
  README header and `gradio==` in `requirements.txt` must match. `ruptures` needs memory
  quadratic in the number of minimum-RTT intervals (`bcp` did up to 2.7.0 and still needs
  quadratic time), so keep the caps of `demo/runner.py` when changing it. Nobody deploys
  from CI; do not create or push to a Space without the maintainer's explicit go-ahead.
- `huggingface/space-static/` runs Jitterbug 2.8.0 in the browser (Pyodide 0.29.5, Python
  3.13) with the library versions of Pyodide's lock file, not the Gradio Space's pins. PyPI
  has no WebAssembly wheel of `ruptures`, so `wheels/` holds one built from the unchanged
  PyPI sdist by `tools/build_ruptures_wasm_wheel.sh`; never edit the wheel or vendor a
  rewritten `ruptures`, rebuild it (the `space-static-wheel` CI job checks the bytes).
  `bcp`, the page's default detector, runs on `bcp_numpy/`: a NumPy port of exactly what
  `BayesianChangePointDetector` calls in `bayesian-changepoint` 1.3.0
  (`offline_changepoint_marginals`, and `offline_changepoint_detection`, which Jitterbug
  called up to 2.7.0; offline `StudentT`, `const_prior` with its float32 log),
  which the worker installs as `bayesian_changepoint_detection` because PyTorch does not run
  in Pyodide. It is not a silent substitute: the page names it, and its tests compare it with
  the real package (tight tolerance; identical periods and paper goldens). Change it only
  with those tests, and never ship it outside this folder. The Pyodide version appears in
  `worker.js`, the build script, `tests/space_static/package.json` and the README, and the
  README lists every file of the folder; tests check all of it. `space-static` (CI) runs the
  page's Python side in Pyodide under Node and compares it with the native CLI on the paper
  dataset, with both detectors; it needs the network. The page shows what the worker
  returns with `textContent` only. Same rule as the Gradio Space: nobody deploys from CI.
- `tools/evaluation/` measures; it never changes behavior. It reads the Hugging Face dataset
  from a folder outside Git (downloaded at the revision of `manifest.json`) and uses the
  public API only, so `evaluate.py run --jitterbug-src <checkout>/src` evaluates any
  checkout. Every configuration is scored by the same functions (`eval_scoring.py`, tested
  on hand-made cases in `tests/test_evaluation.py`); do not special-case a detector there.
  The labels are another method's output, not ground truth: `docs/EVALUATION.md` says what
  each measure can show, and its baseline table and profile are measurements of one commit
  on one machine, so regenerate them (commands in that page) instead of editing numbers. A
  PR that changes detection or inference quotes `evaluate.py report before.json after.json`.
- Plotting is matplotlib only (`JitterbugPlotter`). The plotly dashboard and
  interactive modules were removed in 2.1; do not add plotly back without an explicit
  request for interactivity.
- The ruptures detector retries with a lower penalty and tags those results
  `ruptures_<model>_lowpen`.
- The `bcp` extra is the PyPI distribution `bayesian-changepoint` (>= 1.3.0), imported as
  `bayesian_changepoint_detection`. The older PyPI names `bayescd` and
  `bayesian-changepoint-detection` are Kulick's unmaintained releases; never depend on
  them. The detector calls `offline_changepoint_marginals` (1.3.0): the log probability of a
  change point at each index, which is all it thresholds, without the `[T, T]` tables of
  `offline_changepoint_detection` (same posterior, `exp(Pcp).sum(0)` within 1e-9; a tenth of
  the time and memory at 1,440 intervals). Do not go back to the table, and do not pass
  `truncate=` to `offline_changepoint_detection` (deprecated in 1.2).
- `change_point_detection.bcp_backend` (`torch` by default, `rust` experimental) passes
  `backend="rust"` to `offline_changepoint_marginals` and `OnlineChangepointDetector`. No
  PyPI release of `bayesian-changepoint` has that argument or the extension module
  `bayesian_changepoint_rust`: never add either as a dependency, and never fall back to
  `torch` (`bcp_backend_arguments` raises `ImportError`). `torch` passes no `backend`
  argument and the field stays out of dumps while `torch`, so default result files keep
  their bytes. The tests that need the extension skip in CI (`needs_rust_backend`). The
  table in `docs/PERFORMANCE.md` comes from `tools/benchmark_bcp_backends.py`.
- Ruff 0.16 formats fenced Python blocks inside Markdown files in the paths it is
  given; `README.md` is deliberately not in the CI paths yet.
- The `examples/` scripts and notebooks are not run in CI; `tests/test_cli.py` is the
  only thing that exercises the bundled dataset end to end.

## Pull request workflow (required)

`main` is protected by the `protect-main` ruleset: no direct pushes, PR required, the
`lint`, `test (...)` and `build` checks required, review threads must be resolved.

**Repository policy: every PR gets an independent code review from a fresh session, and
no PR is merged until CI is green and that review returns `APPROVE` on the final
commit.** "Fresh" means a reviewer with no context from the session that wrote the
change: a new AI agent session started for the review alone (a Claude Sonnet subagent
today), or a human. The brief the reviewer follows is `.github/REVIEW.md`; give it the
PR number and nothing else. This replaced GitHub Copilot review in
September 2026 (cost); the Copilot-specific steps are gone.

The loop:

1. Branch from `main` (`feat/…`, `fix/…`, `docs/…`, `chore/…`), commit, push, open the
   PR with `gh pr create`. Fill the PR template checklist honestly.
2. Wait for CI: `gh pr checks <n> --watch`. If anything is red, read the log
   (`gh run view <run-id> --log-failed`, or the raw job log via
   `gh api repos/estcarisimo/jitterbug/actions/jobs/<job-id>/logs`), fix locally,
   push, wait again.
3. Start a fresh reviewer session with `.github/REVIEW.md` and the PR number. Wait for
   its verdict, then **post the verdict in full as a PR comment**
   (`gh pr comment <n> --body-file <verdict.md>`, prefixed with the round number and
   the commit reviewed). The verdict lives on the PR, not in a session transcript.
4. For each finding either **fix it** (commit + push) or **rebut it with evidence** (a
   passing CI log, a `ruff rule` lookup, a reproduction on `main`) in a PR comment.
   Reviewers do produce false positives. Pre-existing bugs outside the PR's scope go
   to a GitHub issue, linked from the PR.
5. After any push, start **another** fresh reviewer (never reuse the previous session).
   It reads the earlier rounds (`gh pr view <n> --comments`) and reports any finding
   that was neither fixed nor validly rebutted. Repeat 2–5 until CI is green **and** the
   latest push has `VERDICT: APPROVE`.
6. Only then merge: `gh pr merge <n> --squash`. Never merge red, never merge without an
   `APPROVE` on the final commit.
7. Stacked PRs: merge the bottom one **without** `--delete-branch`; GitHub retargets
   the next PR to `main` automatically. If the next PR shows `DIRTY` because the squash
   touched files it deletes, first check that `git rev-parse origin/main^{tree}` equals
   the tree of the previous branch's tip (i.e. `main` now contains exactly what the
   branch was built on); only then update the branch with
   `git merge -s ours origin/main`, push, and let CI run.
8. Do not use the admin bypass. If a human explicitly asks for it in an emergency,
   note it in the PR description.

Never push directly to `main`, never force-push a shared branch, never disable or
weaken a CI check to get green.

Releases: follow `CONTRIBUTING.md` → Releasing. Publishing a GitHub release uploads to
PyPI (`publish.yml`, Trusted Publishing); uploads are irreversible, so never create a
release or run that workflow with target `pypi` without the maintainer's explicit
go-ahead in the session.

## Session continuity

The maintainer keeps a roadmap and a session log in a private Notion page. At the
start of a session, read the latest entry there (or ask for it); at the end, record
what was done, what was verified, what is pending, and the next concrete action, with
branch/commit/PR references.
