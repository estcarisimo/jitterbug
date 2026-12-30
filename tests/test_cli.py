"""Smoke tests for the Typer CLI on the bundled PAM 2022 example dataset."""

import importlib.metadata
import importlib.util
import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

import jitterbug
from jitterbug.cli.main import _apply_overrides, _apply_streaming_overrides, app
from jitterbug.models import JitterbugConfig

from .conftest import needs_bcp_without_rust_backend

EXAMPLE_CSV = (
    Path(__file__).resolve().parents[1] / "examples" / "network_analysis" / "data" / "raw.csv"
)

REFERENCE_CSV = EXAMPLE_CSV.parents[1] / "expected_results" / "kstest_inferences.csv"
BCP_MISSING = importlib.util.find_spec("bayesian_changepoint_detection") is None

runner = CliRunner()


def test_version_is_derived_from_package_metadata():
    assert jitterbug.__version__ == importlib.metadata.version("jitterbug-inference")


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0, result.output
    assert jitterbug.__version__ in result.output


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
def test_analyze_example_dataset(tmp_path: Path):
    out = tmp_path / "results.json"
    result = runner.invoke(app, ["analyze", str(EXAMPLE_CSV), "--output", str(out)])
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text())
    assert "inferences" in payload and "metadata" in payload
    assert payload["metadata"]["total_measurements"] > 0
    assert len(payload["inferences"]) > 0


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
def test_visualize_writes_the_standard_plots(tmp_path: Path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "plots"
    result = runner.invoke(app, ["visualize", str(EXAMPLE_CSV), "--output-dir", str(out)])
    assert result.exit_code == 0, result.output
    pngs = sorted(p.name for p in out.glob("*.png"))
    assert pngs == [
        "jitterbug_change_points.png",
        "jitterbug_confidence_heatmap.png",
        "jitterbug_congestion_analysis.png",
        "jitterbug_rtt_timeseries.png",
        "jitterbug_summary_stats.png",
    ]
    assert all((out / p).stat().st_size > 10_000 for p in pngs)


def test_config_file_values_survive_when_flags_are_omitted(tmp_path: Path):
    """Regression: the CLI used to overwrite --config values with its own defaults."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "change_point_detection:\n  algorithm: bcp\n  threshold: 0.4\n"
        "jitter_analysis:\n  method: ks_test\noutput_format: csv\n"
    )
    from jitterbug.cli.main import _apply_overrides

    loaded = JitterbugConfig.from_file(cfg)
    untouched = _apply_overrides(loaded)
    assert untouched.change_point_detection.algorithm == "bcp"
    assert untouched.change_point_detection.threshold == 0.4
    assert untouched.jitter_analysis.method == "ks_test"
    assert untouched.output_format == "csv"

    overridden = _apply_overrides(loaded, algorithm="ruptures", threshold=0.1)
    assert overridden.change_point_detection.algorithm == "ruptures"
    assert overridden.change_point_detection.threshold == 0.1
    assert overridden.jitter_analysis.method == "ks_test"  # not touched


def test_invalid_algorithm_flag_is_rejected():
    result = runner.invoke(app, ["analyze", str(EXAMPLE_CSV), "--algorithm", "nope"])
    assert result.exit_code != 0
    assert "algorithm" in result.output


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
def test_analyze_honors_a_config_file_end_to_end(tmp_path: Path):
    """The file's `output_format` and `threshold` must reach the analyzer through the CLI."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "change_point_detection:\n  algorithm: ruptures\n  threshold: 0.9\n"
        "jitter_analysis:\n  method: jitter_dispersion\noutput_format: csv\n"
    )
    out = tmp_path / "results.csv"
    result = runner.invoke(
        app, ["analyze", str(EXAMPLE_CSV), "--config", str(cfg), "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    header = out.read_text().splitlines()[0]
    assert header == "starts,ends,congestion", header  # the v1 CSV layout, not JSON


def test_verbose_from_a_config_file_takes_effect(tmp_path: Path):
    """Regression: the CLI installs a logging handler before reading the file, and a
    second `basicConfig` is a no-op, so `verbose: true` never enabled debug output."""
    import logging

    from jitterbug.analyzer import JitterbugAnalyzer
    from jitterbug.cli.main import _apply_overrides

    cfg = tmp_path / "config.yaml"
    cfg.write_text("verbose: true\n")
    package_logger = logging.getLogger("jitterbug")
    try:
        logging.basicConfig(level=logging.INFO)  # what the CLI does before loading the file
        config = _apply_overrides(JitterbugConfig.from_file(cfg))  # the CLI's own wiring
        JitterbugAnalyzer(config)
        assert package_logger.isEnabledFor(logging.DEBUG)
    finally:
        package_logger.setLevel(logging.NOTSET)  # do not leak into other tests


def test_analyzer_does_not_downgrade_an_explicit_logger_level():
    import logging

    from jitterbug.analyzer import JitterbugAnalyzer

    package_logger = logging.getLogger("jitterbug")
    try:
        package_logger.setLevel(logging.DEBUG)
        JitterbugAnalyzer(JitterbugConfig())  # verbose=False must leave it alone
        assert package_logger.level == logging.DEBUG
    finally:
        package_logger.setLevel(logging.NOTSET)


# --- validate


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
def test_validate_reports_quality_metrics():
    result = runner.invoke(app, ["validate", str(EXAMPLE_CSV)])
    assert result.exit_code == 0, result.output
    assert "Data validation passed" in result.output
    assert "47163" in result.output  # total measurements
    assert "RTT Statistics" not in result.output  # only with --verbose


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
def test_validate_verbose_adds_rtt_statistics():
    result = runner.invoke(app, ["validate", str(EXAMPLE_CSV), "--verbose"])
    assert result.exit_code == 0, result.output
    assert "RTT Statistics" in result.output
    assert "Outliers" in result.output


@pytest.mark.parametrize(
    ("rows", "expected"),
    [("1.0,10.0\n2.0,11.0\n2.0,12.0\n", "✓"), ("1.0,10.0\n2.0,11.0\n3.0,12.0\n", "✗")],
)
def test_validate_reports_duplicates(tmp_path: Path, rows: str, expected: str):
    csv = tmp_path / "rtts.csv"
    csv.write_text("epoch,values\n" + rows)
    result = runner.invoke(app, ["validate", str(csv)])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "Has Duplicates" in line)
    assert expected in row and ("✓" if expected == "✗" else "✗") not in row


def test_validate_rejects_a_file_that_does_not_follow_the_contract(tmp_path: Path):
    csv = tmp_path / "rtts.csv"
    csv.write_text("time,ms\n1.0,10.0\n")
    result = runner.invoke(app, ["validate", str(csv)])
    assert result.exit_code == 1
    assert "Validation failed" in result.output and "'epoch' column" in result.output


def test_validate_missing_file_is_a_usage_error(tmp_path: Path):
    result = runner.invoke(app, ["validate", str(tmp_path / "nope.csv")])
    assert result.exit_code == 2  # Typer's `exists=True` check, before our code runs
    assert "nope.csv" in result.output  # a token Click's wrapping cannot split


# --- config


def test_config_template_to_stdout_is_valid_yaml():
    import yaml

    result = runner.invoke(app, ["config", "--template"])
    assert result.exit_code == 0, result.output
    data = yaml.safe_load(result.output)
    assert data == JitterbugConfig().model_dump()


def test_config_template_json_to_stdout():
    result = runner.invoke(app, ["config", "--template", "--format", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == JitterbugConfig().model_dump()


@pytest.mark.parametrize("name", ["config.yaml", "config.yml", "config.json"])
def test_config_template_round_trips_through_a_file(tmp_path: Path, name: str):
    out = tmp_path / name
    result = runner.invoke(app, ["config", "--template", "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert "saved to" in result.output and name in result.output  # Rich wraps the path
    assert JitterbugConfig.from_file(out) == JitterbugConfig()


def test_config_without_template_prints_a_hint():
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "--template" in result.output


# --- analyze error paths


def test_analyze_bad_input_exits_non_zero(tmp_path: Path):
    csv = tmp_path / "rtts.csv"
    csv.write_text("epoch,values\n1.0,ten\n")
    result = runner.invoke(app, ["analyze", str(csv)])
    assert result.exit_code == 1
    assert "Error" in result.output and "'ten'" in result.output


def test_analyze_rejects_unknown_method(tmp_path: Path):
    csv = tmp_path / "rtts.csv"
    csv.write_text("epoch,values\n1.0,10.0\n")
    result = runner.invoke(app, ["analyze", str(csv), "--method", "magic"])
    assert result.exit_code == 1
    assert "jitter_dispersion" in result.output  # Pydantic lists the allowed values


def test_analyze_reads_and_writes_zstandard(tmp_path: Path):
    pytest.importorskip("zstandard")
    from jitterbug.io.compression import open_text

    packed_input = tmp_path / "raw.csv.zst"
    with open_text(packed_input, "w", newline="") as f:
        f.write(EXAMPLE_CSV.read_text())
    out = tmp_path / "results.json.zst"
    result = runner.invoke(app, ["analyze", str(packed_input), "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert packed_input.stat().st_size < EXAMPLE_CSV.stat().st_size / 2
    with open_text(out) as f:
        assert json.load(f)["inferences"]


def test_config_template_has_a_streaming_section():
    result = runner.invoke(app, ["config", "--template"])
    assert result.exit_code == 0
    assert "streaming:" in result.stdout
    assert "hazard_lambda" in result.stdout


def test_streaming_overrides_only_touch_the_flags_given(tmp_path: Path):
    from jitterbug.cli.main import _apply_streaming_overrides

    cfg = tmp_path / "config.yaml"
    cfg.write_text("streaming:\n  decision: window\n  lag: 2\n")
    base = JitterbugConfig.from_file(cfg)
    out = _apply_streaming_overrides(base, min_period_samples=40, min_time_elapsed=1800)
    assert out.streaming.revise_change_points is False
    revised = _apply_streaming_overrides(base, revise_change_points=True)
    assert revised.streaming.revise_change_points is True
    assert out.streaming.decision == "window"
    assert out.streaming.lag == 2
    assert out.streaming.min_period_samples == 40
    assert out.streaming.min_time_elapsed == 1800
    assert out.streaming.hazard_lambda == 50.0


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_reads_stdin_and_emits_json_lines():
    # 400 samples 30 s apart: 3.3 h, so several 15-minute bins close.
    lines = ["epoch,values"] + [f"{1_700_000_000 + 30 * i},{10 + i % 3}" for i in range(400)]
    result = runner.invoke(
        app, ["stream", "--events", "change-points"], input="\n".join(lines) + "\n"
    )
    assert result.exit_code == 0, result.output
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert events and events[0]["kind"] == "change_point"
    assert events[0]["start_epoch"] == 1_700_000_000.0  # the stream start opens the baseline
    assert all(e["kind"] == "change_point" for e in events)


def test_stream_rejects_an_unknown_event_filter():
    result = runner.invoke(app, ["stream", "--events", "everything"], input="")
    assert result.exit_code == 2


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_missing_file_is_an_error(tmp_path: Path):
    result = runner.invoke(app, ["stream", str(tmp_path / "nope.csv")])
    assert result.exit_code == 1
    assert "not found" in result.output


@pytest.mark.slow
@pytest.mark.skipif(
    BCP_MISSING or not EXAMPLE_CSV.exists(), reason="bcp extra or example dataset missing"
)
def test_replay_example_dataset_against_the_reference(tmp_path: Path):
    out = tmp_path / "events.json"
    result = runner.invoke(
        app,
        ["replay", str(EXAMPLE_CSV), "--output", str(out), "--reference", str(REFERENCE_CSV)],
    )
    assert result.exit_code == 0, result.output
    events = json.loads(out.read_text())
    assert any(e["kind"] == "verdict" and e["stage"] == "final" for e in events)
    assert "Reference congested periods recovered" in result.stdout
    assert "Suspected state changes" in result.stdout
    assert "Reference congested periods suspected" in result.stdout
    assert "Events saved to" in result.stdout
    assert all(e["kind"] != "state_change" for e in events)  # --output keeps the events


def test_iter_lines_holds_a_half_written_line_until_its_newline(tmp_path: Path):
    import threading
    import time

    from jitterbug.cli.main import _iter_lines

    path = tmp_path / "rtts.csv"
    path.write_text("1700000000,10.5\n1700000030,12")

    def finish_line() -> None:
        time.sleep(0.8)
        with path.open("a") as f:
            f.write(".75\n1700000060,11\n")

    threading.Thread(target=finish_line, daemon=True).start()
    lines = _iter_lines(path, follow=True)
    assert next(lines) == "1700000000,10.5\n"
    assert next(lines) == "1700000030,12.75\n"  # not "12" and then ".75"
    assert next(lines) == "1700000060,11\n"


def test_iter_lines_without_follow_yields_a_trailing_unterminated_line(tmp_path: Path):
    from jitterbug.cli.main import _iter_lines

    path = tmp_path / "rtts.csv"
    path.write_text("1700000000,10.5\n1700000030,12")
    assert list(_iter_lines(path, follow=False)) == ["1700000000,10.5\n", "1700000030,12"]


@pytest.mark.parametrize("line", ["nan,5", "inf,5", "1700000000,nan", "epoch,values", "x", ""])
def test_parse_sample_rejects_non_finite_and_junk_lines(line: str):
    from jitterbug.cli.main import _parse_sample

    assert _parse_sample(line) is None
    assert _parse_sample("1700000000,10.5,extra") == (1700000000.0, 10.5)


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_skips_bad_lines_instead_of_aborting():
    lines = ["epoch,values", "1700000000,10", "nan,5", "inf,5", "junk", "1700000930,11"]
    result = runner.invoke(app, ["stream"], input="\n".join(lines) + "\n")
    assert result.exit_code == 0, result.output
    assert "2 samples read, 4 lines skipped" in result.output


@pytest.mark.skipif(BCP_MISSING or not EXAMPLE_CSV.exists(), reason="bcp extra or dataset")
def test_stream_matches_replay_on_a_prefix(tmp_path: Path):
    """Without --follow the open bin is closed at EOF, as replay does.

    On the first 22000 lines of the dataset the last bin carries a change point and a
    verdict: without the flush, ``stream`` emits 42 events and ``replay`` 44.
    """
    prefix = tmp_path / "prefix.csv"
    with EXAMPLE_CSV.open() as src:
        prefix.write_text("".join(next(src) for _ in range(22000)))
    streamed = tmp_path / "stream.jsonl"
    replayed = tmp_path / "replay.json"
    r1 = runner.invoke(app, ["stream", str(prefix), "--output", str(streamed)])
    r2 = runner.invoke(app, ["replay", str(prefix), "--output", str(replayed)])
    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0, r2.output
    from_stream = [json.loads(line) for line in streamed.read_text().splitlines()]
    from_replay = json.loads(replayed.read_text())
    assert from_stream == from_replay
    assert len(from_stream) == 44


@pytest.mark.skipif(BCP_MISSING or not EXAMPLE_CSV.exists(), reason="bcp extra or dataset")
def test_stream_and_replay_report_change_point_revisions(tmp_path: Path):
    """On the first 22000 lines the MAP rule refines three change points."""
    prefix = tmp_path / "prefix.csv"
    with EXAMPLE_CSV.open() as src:
        prefix.write_text("".join(next(src) for _ in range(22000)))
    streamed = tmp_path / "stream.jsonl"
    r1 = runner.invoke(
        app,
        [
            "stream",
            str(prefix),
            "--revise-change-points",
            "--events",
            "change-points",
            "--output",
            str(streamed),
        ],
    )
    assert r1.exit_code == 0, r1.output
    events = [json.loads(line) for line in streamed.read_text().splitlines()]
    assert {e["kind"] for e in events} == {"change_point", "revision"}
    revisions = [e for e in events if e["kind"] == "revision"]
    assert len(revisions) == 3
    assert all(e["start_epoch"] > e["revised_from"] for e in revisions)
    r2 = runner.invoke(app, ["replay", str(prefix), "--revise-change-points"])
    assert r2.exit_code == 0, r2.output
    assert "Change point revisions" in r2.stdout
    plain = tmp_path / "plain.jsonl"
    r3 = runner.invoke(app, ["stream", str(prefix), "--output", str(plain)])
    assert r3.exit_code == 0, r3.output
    assert all(json.loads(line)["kind"] != "revision" for line in plain.read_text().splitlines())


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_verdicts_filter_and_stdout_stays_json(tmp_path: Path):
    # Two 10 h segments, 30 s apart, with a jump and wider jitter in the second.
    lines = ["epoch,values"]
    for i in range(2400):
        base, spread = (10.0, 0.2) if i < 1200 else (30.0, 6.0)
        lines.append(f"{1_700_000_000 + 30 * i},{base + spread * ((i * 7919) % 97) / 97:.3f}")
    result = runner.invoke(app, ["stream", "--events", "verdicts"], input="\n".join(lines) + "\n")
    assert result.exit_code == 0, result.output
    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    events = [json.loads(line) for line in stdout_lines]  # every stdout line is JSON
    assert events and all(e["kind"] == "verdict" for e in events)
    assert "samples read" not in result.stdout  # the summary goes to stderr


def _step_lines() -> list[str]:
    """Two 10 h segments, 30 s apart, with a jump and wider jitter in the second."""
    lines = ["epoch,values"]
    for i in range(2400):
        base, spread = (10.0, 0.2) if i < 1200 else (30.0, 6.0)
        lines.append(f"{1_700_000_000 + 30 * i},{base + spread * ((i * 7919) % 97) / 97:.3f}")
    return lines


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
@pytest.mark.parametrize(
    ("method", "outcome"),
    # The bin minima of the second segment do not spread, so dispersion sees no jitter
    # change and retracts the suspected change; the KS test on raw jitter confirms it.
    [("ks_test", "confirmed"), ("jitter_dispersion", "retracted")],
)
def test_stream_state_changes_alone(method: str, outcome: str):
    result = runner.invoke(
        app,
        ["stream", "--events", "none", "--state-changes", "--method", method],
        input="\n".join(_step_lines()),
    )
    assert result.exit_code == 0, result.output
    changes = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert len(changes) == 2 and all(c["kind"] == "state_change" for c in changes)
    assert changes[0]["status"] == "suspected"
    assert (changes[0]["from_state"], changes[0]["to_state"]) == ("baseline", "congested")
    assert changes[1]["id"] == changes[0]["id"]
    assert changes[1]["status"] == outcome
    assert changes[1]["stage"] == "provisional"


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_state_changes_come_after_the_events_that_caused_them():
    result = runner.invoke(app, ["stream", "--state-changes"], input="\n".join(_step_lines()))
    assert result.exit_code == 0, result.output
    kinds = [json.loads(line)["kind"] for line in result.stdout.splitlines() if line.strip()]
    first = kinds.index("state_change")
    assert kinds[first - 1] == "change_point"  # suspected on the change point's sample
    assert {"change_point", "verdict"} <= set(kinds)


@pytest.mark.skipif(BCP_MISSING, reason="bcp extra not installed")
def test_stream_on_state_change_runs_the_command_and_survives_failures(tmp_path: Path):
    import sys

    log = tmp_path / "hook.jsonl"
    code = f"import sys; open({str(log)!r}, 'a').write(sys.stdin.read())"
    hook = f"{sys.executable} -c {json.dumps(code)}"
    result = runner.invoke(
        app,
        ["stream", "--events", "none", "-m", "ks_test", "--on-state-change", hook],
        input="\n".join(_step_lines()),
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == ""  # the hook alone does not print state changes
    # The stream never waits for a hook command, so two commands can append to the log in
    # either order; the events themselves carry the order.
    received = sorted(
        (json.loads(line) for line in log.read_text().splitlines()),
        key=lambda change: change["emitted_at"],
    )
    assert [c["status"] for c in received][:2] == ["suspected", "confirmed"]

    failing = runner.invoke(
        app,
        ["stream", "--state-changes", "--on-state-change", "/nonexistent/hook"],
        input="\n".join(_step_lines()),
    )
    assert failing.exit_code == 0, failing.output
    assert any('"state_change"' in line for line in failing.stdout.splitlines())


def test_stream_errors_do_not_go_to_stdout():
    result = runner.invoke(app, ["stream", "--events", "everything"], input="")
    assert result.exit_code == 2
    assert result.stdout == ""


def test_stream_window_backend_needs_no_bcp_extra(tmp_path: Path):
    """The window back end reruns the offline pipeline (ruptures by default)."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text("streaming:\n  rerun_every_bins: 4\n")
    lines = ["epoch,values"]
    for i in range(1200):  # 10 h at 30 s: a jump with wider jitter after 5 h
        base, spread = (10.0, 0.2) if i < 600 else (30.0, 6.0)
        lines.append(f"{1_700_000_000 + 30 * i},{base + spread * ((i * 7919) % 97) / 97:.3f}")
    result = runner.invoke(
        app,
        ["stream", "--backend", "window", "--config", str(cfg), "--events", "change-points"],
        input="\n".join(lines) + "\n",
    )
    assert result.exit_code == 0, result.output
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(events) >= 2  # the stream start and the jump
    assert any(abs(e["start_epoch"] - (1_700_000_000 + 5 * 3600)) <= 3 * 900 for e in events[1:])


@pytest.mark.skipif(BCP_MISSING or not EXAMPLE_CSV.exists(), reason="bcp extra or dataset")
def test_replay_method_flag_selects_the_jitter_test(tmp_path: Path):
    prefix = tmp_path / "prefix.csv"
    with EXAMPLE_CSV.open() as src:
        prefix.write_text("".join(next(src) for _ in range(12000)))
    by_method = {}
    for method in ("ks_test", "jitter_dispersion"):
        out = tmp_path / f"{method}.json"
        result = runner.invoke(
            app, ["replay", str(prefix), "--method", method, "--output", str(out)]
        )
        assert result.exit_code == 0, result.output
        verdicts = [e for e in json.loads(out.read_text()) if e["kind"] == "verdict"]
        assert verdicts and all(e["jitter_method"] == method for e in verdicts)
        by_method[method] = verdicts
    assert all(e["ks_statistic"] is not None for e in by_method["ks_test"])
    assert all(e["ks_statistic"] is None for e in by_method["jitter_dispersion"])
    default = tmp_path / "default.json"
    result = runner.invoke(app, ["replay", str(prefix), "--output", str(default)])
    assert result.exit_code == 0, result.output
    verdicts = [e for e in json.loads(default.read_text()) if e["kind"] == "verdict"]
    assert all(e["jitter_method"] == "jitter_dispersion" for e in verdicts)  # config default


def test_input_overrides_only_touch_the_flags_given(tmp_path: Path):
    from jitterbug.cli.main import _apply_input_overrides

    cfg = tmp_path / "config.yaml"
    cfg.write_text("input:\n  time_column: ts\n  time_unit: ms\n  duplicates: min\n")
    loaded = JitterbugConfig.from_file(cfg)
    assert _apply_input_overrides(loaded).input == loaded.input
    overridden = _apply_input_overrides(loaded, time_unit="iso", rtt_column="delay")
    assert overridden.input.time_column == "ts"
    assert overridden.input.time_unit == "iso"
    assert overridden.input.rtt_column == "delay"
    assert overridden.input.duplicates == "min"


def test_validate_with_input_flags(tmp_path: Path):
    data = tmp_path / "rtts.tsv"
    data.write_text("ts\tdelay\n1700000000000\t20500\n1700000060000\t21000\n1700000120000\t19500\n")
    result = runner.invoke(app, ["validate", str(data)])
    assert result.exit_code == 1  # default mapping: no 'epoch' column
    assert "no 'epoch' column" in result.output
    flags = ["--time-column", "ts", "--time-unit", "ms", "--rtt-column", "delay"]
    result = runner.invoke(app, ["validate", str(data), *flags, "--rtt-unit", "us", "--verbose"])
    assert result.exit_code == 0, result.output
    assert "2023-11-14" in result.output  # 1700000000 s, not 1700000000000 s
    assert "20.5" in result.output


def test_validate_reads_the_input_section_of_a_config_file(tmp_path: Path):
    data = tmp_path / "rtts.csv"
    data.write_text("ts,values\n2024-01-01T00:00:00Z,1\n2024-01-01T00:01:00Z,2\n")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("input:\n  time_column: ts\n  time_unit: iso\n")
    result = runner.invoke(app, ["validate", str(data), "--config", str(cfg)])
    assert result.exit_code == 0, result.output


def test_invalid_time_unit_flag_is_rejected(tmp_path: Path):
    data = tmp_path / "rtts.csv"
    data.write_text("epoch,values\n1,2\n")
    result = runner.invoke(app, ["validate", str(data), "--time-unit", "minutes"])
    assert result.exit_code == 1
    assert "time_unit" in result.output


@pytest.mark.skipif(not EXAMPLE_CSV.exists(), reason="example dataset not present")
@pytest.mark.parametrize(
    "command",
    [
        "analyze",
        pytest.param(
            "replay",
            marks=[
                pytest.mark.slow,
                pytest.mark.skipif(BCP_MISSING, reason="replay needs the bcp extra"),
            ],
        ),
    ],
)
def test_remapped_dataset_gives_the_same_result(tmp_path: Path, command: str):
    """The paper dataset with ms timestamps, us RTTs and other column names, read through
    the input flags, gives exactly the result of the original file."""
    import pandas as pd

    df = pd.read_csv(EXAMPLE_CSV)
    remapped = pd.DataFrame(
        {"time_ms": (df["epoch"] * 1000).round().astype("int64"), "rtt_us": df["values"] * 1000}
    )
    path = tmp_path / "remapped.tsv.gz"
    remapped.to_csv(path, sep="\t", index=False)

    flags = ["--time-column", "time_ms", "--time-unit", "ms", "--rtt-column", "rtt_us"]
    flags += ["--rtt-unit", "us"]
    outputs = []
    for args in ([str(EXAMPLE_CSV)], [str(path), *flags]):
        out = tmp_path / f"{len(outputs)}.json"
        result = runner.invoke(app, [command, *args, "--output", str(out)])
        assert result.exit_code == 0, result.output
        outputs.append(json.loads(out.read_text()))
    if command == "analyze":
        assert outputs[1]["inferences"] == outputs[0]["inferences"]
    else:
        assert outputs[1] == outputs[0]


def test_format_help_lists_the_registered_formats():
    result = runner.invoke(app, ["analyze", "--help"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    expected = "parquet, arrow, ping, fping, csv, tsv, atlas, json, scamper, jsonl"
    assert expected in " ".join(result.output.split())


def test_config_template_omits_the_deprecated_options():
    result = runner.invoke(app, ["config", "--template"])
    assert result.exit_code == 0, result.output
    for name in ("min_samples_per_interval", "outlier_detection", "outlier_threshold"):
        assert name not in result.output


def test_cli_overrides_do_not_repeat_or_invent_deprecation_warnings(tmp_path: Path):
    """The override helpers re-validate a dump: no warning for options the user never
    set, and a set option keeps its value without warning a second time."""
    import warnings

    from jitterbug.cli.main import _apply_input_overrides, _apply_overrides

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _apply_input_overrides(_apply_overrides(JitterbugConfig(), threshold=0.3))
    assert not [w for w in record if issubclass(w.category, DeprecationWarning)]

    cfg = tmp_path / "old.yaml"
    cfg.write_text("data_processing:\n  outlier_threshold: 2.0\n")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        overridden = _apply_overrides(JitterbugConfig.from_file(cfg), threshold=0.3)
    assert len([w for w in record if issubclass(w.category, DeprecationWarning)]) == 1
    assert overridden.data_processing.outlier_threshold == 2.0


def test_override_helpers_keep_sources_and_deprecated_options_without_new_warnings(
    tmp_path: Path,
):
    """A configuration with a `sources:` profile and a deprecated option goes through
    every override helper: the option warns once at load, never again, and both the
    option and the profile survive."""
    import warnings

    from jitterbug.cli.main import (
        _apply_input_overrides,
        _apply_overrides,
        _apply_streaming_overrides,
    )

    cfg = tmp_path / "with_sources.yaml"
    cfg.write_text(
        "sources:\n  lab:\n    kind: duckdb\n    query: SELECT 1 AS epoch, 2.0 AS rtt\n"
        "data_processing:\n  outlier_detection: false\n"
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        loaded = JitterbugConfig.from_file(cfg)
        final = _apply_streaming_overrides(
            _apply_input_overrides(_apply_overrides(loaded, threshold=0.3), time_unit="s"),
            backend="window",
        )
    assert len([w for w in record if issubclass(w.category, DeprecationWarning)]) == 1
    assert final.data_processing.outlier_detection is False
    assert list(final.sources) == ["lab"]
    assert final.sources["lab"].query == "SELECT 1 AS epoch, 2.0 AS rtt"


@pytest.mark.parametrize(("name", "hazard"), [("bocpd-balanced", 100), ("bocpd-f1", 25)])
def test_streaming_profile(tmp_path: Path, name: str, hazard: int) -> None:
    path = tmp_path / "profile.yaml"
    result = runner.invoke(app, ["config", "--profile", name, "-o", str(path)])
    assert result.exit_code == 0, result.output
    config = JitterbugConfig.from_file(path)
    expected = JitterbugConfig()
    expected.streaming.hazard_lambda = hazard
    expected.streaming.prior_kappa = 0.01
    assert config == expected


def test_offline_profile_and_overrides() -> None:
    from jitterbug.cli.main import _apply_overrides

    result = runner.invoke(app, ["config", "--profile", "bcp-local", "--format", "json"])
    assert result.exit_code == 0, result.output
    config = JitterbugConfig.model_validate_json(result.output)
    assert config == _apply_overrides(
        JitterbugConfig(), algorithm="bcp", threshold=0.01, bcp_mass_threshold=0.5
    )
    assert _apply_overrides(config, threshold=0).change_point_detection.bcp_mass_threshold == 0.5
    assert JitterbugConfig().change_point_detection.bcp_mass_threshold is None
    assert runner.invoke(app, ["config", "--profile", "bogus"]).exit_code == 2


@pytest.mark.parametrize("command", ["analyze", "visualize"])
def test_mass_option_requires_bcp(command: str) -> None:
    if command == "visualize":
        pytest.importorskip("matplotlib")
    result = runner.invoke(app, [command, str(EXAMPLE_CSV), "--bcp-mass-threshold", "0.5"])
    assert result.exit_code != 0
    assert "requires" in result.output, result.output


def test_bcp_backend_override() -> None:
    base = JitterbugConfig()
    assert "bcp_backend" not in base.model_dump()["change_point_detection"]
    config = _apply_overrides(base, algorithm="bcp", bcp_backend="rust")
    assert config.change_point_detection.bcp_backend == "rust"
    assert _apply_overrides(config, threshold=0.5).change_point_detection.bcp_backend == "rust"
    assert (
        _apply_streaming_overrides(base, bcp_backend="rust").change_point_detection.bcp_backend
        == "rust"
    )
    # The flag is refused where no Bayesian detector would run.
    with pytest.raises(typer.BadParameter, match="requires --algorithm bcp"):
        _apply_overrides(base, bcp_backend="rust")
    with pytest.raises(typer.BadParameter, match="algorithm: bcp"):
        _apply_streaming_overrides(base, backend="window", bcp_backend="rust")
    with pytest.raises(ValueError):
        _apply_overrides(base, algorithm="bcp", bcp_backend="numpy")


@needs_bcp_without_rust_backend
@pytest.mark.parametrize(
    "command, output_option",
    [
        (["analyze", "-a", "bcp"], "--output"),
        (["visualize", "-a", "bcp"], "--output-dir"),
        (["replay"], "--output"),
        (["stream"], "--output"),
    ],
)
def test_bcp_backend_rust_fails_with_the_published_library(
    command: list[str], output_option: str, tmp_path: Path
):
    """Every command passes the flag on, and there is no silent fallback to torch."""
    output = tmp_path / "out"
    args = [command[0], str(EXAMPLE_CSV), *command[1:], "--bcp-backend", "rust"]
    result = runner.invoke(app, [*args, output_option, str(output)])
    assert result.exit_code == 1, result.output
    assert "bcp_backend: rust" in result.output
    assert not output.is_file()
