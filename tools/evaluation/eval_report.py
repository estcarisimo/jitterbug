"""Markdown tables of the evaluation harness, from one or more results files."""

from __future__ import annotations

from typing import Any


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _rows(results: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(row name, configuration results)``, prefixed by the run label if several."""
    several = len(results) > 1
    return [
        (f"{result['label']}: {name}" if several else name, config)
        for result in results
        for name, config in result["configs"].items()
    ]


def _power(config: dict[str, Any], unit: str, shape: str, duration: int | None) -> dict[float, Any]:
    return {
        row["height"]: row
        for row in (config.get("planted") or {}).get("power", [])
        if row["unit"] == unit and row["shape"] == shape and row["duration"] == duration
    }


def summary_table(results: list[dict[str, Any]]) -> str:
    """Return the main table: one row per configuration, final inference first."""
    header = [
        "configuration",
        "final P",
        "final R",
        "final F1",
        "final quiet flagged",
        "CP R",
        "CP quiet flagged",
        "CP / series-day",
        "CP / quiet day",
        "series with 0 CP",
        "failed windows",
    ]
    rows = []
    for name, config in _rows(results):
        final = config["agreement"]["inference"]
        points = config["agreement"]["change_points"]
        detections = config["detections"]
        rows.append(
            [
                name,
                _share(final["precision"]),
                _share(final["recall"]),
                _share(final["f1"]),
                _share(final["false_positive_rate"]),
                _share(points["recall"]),
                _share(points["false_positive_rate"]),
                _rate(detections["per_series_day"]),
                _rate(config["false_alarms"]["per_day"]),
                f"{len(detections['series_without_detection'])} of {detections['series']}",
                str(config["failed_windows"]),
            ]
        )
    return _table(header, rows)


def other_days_table(results: list[dict[str, Any]]) -> str:
    """Return the share of flagged days in the classes that are reported apart."""
    header = [
        "configuration",
        "uncorrelated: final",
        "uncorrelated: CP",
        "near side: final",
        "near side: CP",
        "final R weighted by intervals",
    ]
    rows = []
    for name, config in _rows(results):
        final = config["agreement"]["inference"]
        points = config["agreement"]["change_points"]
        rows.append(
            [
                name,
                _share(final["other"]["uncorrelated"]["rate"]),
                _share(points["other"]["uncorrelated"]["rate"]),
                _share(final["other"]["near_side_congestion"]["rate"]),
                _share(points["other"]["near_side_congestion"]["rate"]),
                _share(final["weighted_recall"]),
            ]
        )
    return _table(header, rows)


def power_tables(results: list[dict[str, Any]], key: str = "onset") -> str:
    """Return one planted-change table per unit and shape: detection probability by height."""
    kinds: list[tuple[str, str, int | None]] = []
    for _, config in _rows(results):
        for row in (config.get("planted") or {}).get("power", []):
            kind = (row["unit"], row["shape"], row["duration"])
            if kind not in kinds:
                kinds.append(kind)
    kinds.sort(key=lambda kind: (kind[0] != "sigma", kind[1] != "step", kind[2] or 0))
    parts = []
    for unit, shape, duration in kinds:
        heights = sorted(
            {h for _, config in _rows(results) for h in _power(config, unit, shape, duration)}
        )
        what = "step" if shape == "step" else f"boxcar of {duration} bins"
        suffix = "σ" if unit == "sigma" else " ms"
        rows = []
        for name, config in _rows(results):
            cells = _power(config, unit, shape, duration)
            rows.append(
                [name]
                + [_rate(cells[h][key]) if h in cells else "-" for h in heights]
                + [str(max((cells[h]["trials"] for h in cells), default=0))]
            )
        header = ["configuration", *[f"{h:g}{suffix}" for h in heights], "trials per height"]
        parts.append(f"**{what}, height in {'noise units' if unit == 'sigma' else 'ms'}**\n")
        parts.append(_table(header, rows) + "\n")
    return "\n".join(parts)


def render(results: list[dict[str, Any]]) -> str:
    """Return the whole Markdown report of one or more results files."""
    lines = ["# Jitterbug evaluation", ""]
    for result in results:
        code = result["jitterbug"]
        data = result["data"]
        days = data["days"]
        lines.append(
            f"- `{result['label']}`: Jitterbug {code['version']} at `{code['commit']}`"
            f"{' (modified)' if code['dirty'] else ''}, dataset "
            f"`{result['dataset']['repo_id']}` {result['dataset']['revision']}"
            f"{', quick mode' if result['settings']['quick'] else ''}: "
            f"{data['series']} series in {data['windows']} windows of at most "
            f"{result['settings']['window_days']} days; {days.get('congestion', 0)} "
            f"`congestion` and {days.get('no_congestion', 0)} `no_congestion` days scored."
        )
    lines += [
        "",
        "## Day-level agreement with the TSLP labels",
        "",
        "The labels are the output of another method (TSLP), not ground truth: every score is "
        "agreement with TSLP, and a disagreement is not necessarily an error of Jitterbug. "
        "*final*: the day has a bin inside a period Jitterbug inferred as congested (the "
        "primary measure). *CP*: the day has a change point. *quiet day*: a day TSLP labels "
        "`no_congestion`. *P*: share of the flagged days that TSLP labels `congestion`. *R*: "
        "share of the TSLP `congestion` days that are flagged. *F1*: their harmonic mean. "
        "*quiet flagged*: share of the quiet days that are flagged.",
        "",
        summary_table(results),
        "",
        "Share of flagged days in the classes left out of the scores, and the final R "
        "with each `congestion` day weighted by its `congested_intervals`:",
        "",
        other_days_table(results),
        "",
    ]
    tables = power_tables(results)
    if tables:
        settings = results[0]["settings"]
        lines += [
            "## Planted changes",
            "",
            "Probability that a change point is reported at the rise of a change planted in "
            f"a quiet real stretch ({settings['host_days']} `no_congestion` days, real level "
            f"and noise), within {settings['tolerance_bins']} bins.",
            "",
        ]
        rows = []
        for name, config in _rows(results):
            planted = config.get("planted") or {}
            if planted:
                rows.append(
                    [
                        name,
                        str(planted["hosts"]),
                        f"{planted['median_level_ms']:.1f}",
                        f"{planted['median_sigma_ms']:.2f}",
                        _rate(planted["clean_detections_per_day"]),
                        str(planted["failed_hosts"]),
                    ]
                )
        lines += [
            _table(
                [
                    "configuration",
                    "hosts",
                    "median level (ms)",
                    "median noise σ (ms)",
                    "CP / day without a planted change",
                    "failed hosts",
                ],
                rows,
            ),
            "",
            tables,
        ]
    return "\n".join(lines).rstrip() + "\n"
