"""
Scoring functions of the evaluation harness (``tools/evaluation/evaluate.py``).

Everything here is plain arithmetic on epochs, bins and day labels: no Jitterbug import, no
detector, no file access, so the same code scores every configuration and can be tested on
hand-made cases (``tests/test_evaluation.py``). ``docs/EVALUATION.md`` says what each measure
can and cannot show.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

DAY_SECONDS = 86_400

POSITIVE = "congestion"
NEGATIVE = "no_congestion"
#: Days with a real latency elevation that the labels do not attribute to the link: reported
#: on their own, never counted as positives or negatives.
REPORTED_APART = ("uncorrelated", "near_side_congestion")
#: Days the labeling pipeline could not classify: left out of every score.
EXCLUDED = ("error", "insufficient_samples")

SHAPES = ("step", "boxcar")


# --------------------------------------------------------------------------- days and bins
def day_index(epoch: float) -> int:
    """Return the UTC day of ``epoch`` as days since 1970-01-01."""
    return int(epoch // DAY_SECONDS)


def day_string(day: int) -> str:
    """Return a day index as ``YYYY-MM-DD``, the format of ``labels.parquet``."""
    return datetime.fromtimestamp(day * DAY_SECONDS, tz=UTC).strftime("%Y-%m-%d")


def day_from_string(day: str) -> int:
    """Return the day index of a ``YYYY-MM-DD`` string."""
    return day_index(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())


def count_by_day(epochs: Iterable[float]) -> Counter[int]:
    """Count epochs (change points, bins) per UTC day."""
    return Counter(day_index(epoch) for epoch in epochs)


def congested_bins_by_day(
    bin_epochs: Iterable[float], periods: Sequence[tuple[float, float]]
) -> Counter[int]:
    """
    Count, per UTC day, the minimum-RTT bins that fall inside a congested period.

    Parameters
    ----------
    bin_epochs : Iterable[float]
        Epoch of every minimum-RTT bin that has data.
    periods : Sequence[tuple[float, float]]
        ``(start_epoch, end_epoch)`` of the periods inferred as congested. A bin belongs to
        a period when ``start_epoch <= epoch < end_epoch``.

    Returns
    -------
    Counter[int]
        Congested bins per day index; days with none are absent.
    """
    counts: Counter[int] = Counter()
    for epoch in bin_epochs:
        if any(start <= epoch < end for start, end in periods):
            counts[day_index(epoch)] += 1
    return counts


def window_starts(first_epoch: float, last_epoch: float, window_days: int) -> list[float]:
    """
    Return the start epochs of the consecutive analysis windows of one series.

    Windows are ``window_days`` long, back to back, and the first one starts at the first
    sample, so a series that is not longer than one window is analyzed whole, as Jitterbug
    would.
    """
    length = window_days * DAY_SECONDS
    count = int((last_epoch - first_epoch) // length) + 1
    return [first_epoch + index * length for index in range(count)]


# --------------------------------------------------------------------------- agreement
@dataclass(frozen=True)
class DayRecord:
    """
    What one configuration reported on one labeled day of one series.

    Attributes
    ----------
    series_id : str
        Series of the day.
    day : str
        UTC day, ``YYYY-MM-DD``.
    assertion : str
        The label of the day (``congestion``, ``no_congestion``, ...).
    congested_intervals : int
        The label's count of elevated 15-minute intervals, out of 96.
    bins : int
        Minimum-RTT bins with data that day.
    change_points : int
        Change points reported that day.
    congested_bins : int
        Bins of the day inside a period inferred as congested.
    """

    series_id: str
    day: str
    assertion: str
    congested_intervals: int
    bins: int
    change_points: int
    congested_bins: int

    def flagged(self, stage: str) -> bool:
        """Return whether the day is positive at ``stage`` (``change_points`` or ``inference``)."""
        if stage == "change_points":
            return self.change_points > 0
        if stage == "inference":
            return self.congested_bins > 0
        raise ValueError(f"unknown stage: {stage}")

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dictionary."""
        return asdict(self)


def _ratio(numerator: float, denominator: float) -> float | None:
    """Return ``numerator / denominator``, or ``None`` when it is undefined."""
    return None if denominator == 0 else numerator / denominator


def confusion(predicted: Sequence[bool], truth: Sequence[bool]) -> dict[str, Any]:
    """
    Score binary predictions against binary labels.

    Returns
    -------
    dict[str, Any]
        ``tp``, ``fp``, ``fn``, ``tn``, and ``precision``, ``recall``, ``f1`` and
        ``false_positive_rate``, each ``None`` when its denominator is zero (``f1`` is 0
        when there are positives but no true positive).
    """
    if len(predicted) != len(truth):
        raise ValueError("predicted and truth must have the same length")
    tp = sum(1 for p, t in zip(predicted, truth, strict=True) if p and t)
    fp = sum(1 for p, t in zip(predicted, truth, strict=True) if p and not t)
    fn = sum(1 for p, t in zip(predicted, truth, strict=True) if not p and t)
    tn = len(truth) - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
    }


def day_agreement(days: Sequence[DayRecord], stage: str) -> dict[str, Any]:
    """
    Day-level agreement of one stage with the labels.

    ``congestion`` days are the positives and ``no_congestion`` days the negatives. A day is
    predicted positive when it has at least one change point (``stage="change_points"``) or
    at least one bin inside a period inferred as congested (``stage="inference"``).

    Parameters
    ----------
    days : Sequence[DayRecord]
        Every labeled day that was analyzed.
    stage : str
        ``change_points`` or ``inference``.

    Returns
    -------
    dict[str, Any]
        The :func:`confusion` scores; ``weighted_recall``, the recall with every
        ``congestion`` day weighted by its ``congested_intervals``; ``other``, the share of
        flagged days for each class of ``REPORTED_APART``; ``excluded``, the number of days
        of each class of ``EXCLUDED``.
    """
    scored = [day for day in days if day.assertion in (POSITIVE, NEGATIVE)]
    scores = confusion(
        [day.flagged(stage) for day in scored], [day.assertion == POSITIVE for day in scored]
    )
    positives = [day for day in scored if day.assertion == POSITIVE]
    scores["weighted_recall"] = _ratio(
        sum(day.congested_intervals for day in positives if day.flagged(stage)),
        sum(day.congested_intervals for day in positives),
    )
    scores["other"] = {}
    for assertion in REPORTED_APART:
        group = [day for day in days if day.assertion == assertion]
        flagged = sum(1 for day in group if day.flagged(stage))
        scores["other"][assertion] = {
            "days": len(group),
            "flagged": flagged,
            "rate": _ratio(flagged, len(group)),
        }
    scores["excluded"] = {
        assertion: sum(1 for day in days if day.assertion == assertion) for assertion in EXCLUDED
    }
    return scores


def false_alarms(days: Sequence[DayRecord]) -> dict[str, Any]:
    """
    Change points on ``no_congestion`` days.

    Returns
    -------
    dict[str, Any]
        ``days``, ``change_points``, ``per_day`` and ``days_with_change_point`` (a share).
    """
    quiet = [day for day in days if day.assertion == NEGATIVE]
    total = sum(day.change_points for day in quiet)
    return {
        "days": len(quiet),
        "change_points": total,
        "per_day": _ratio(total, len(quiet)),
        "days_with_change_point": _ratio(sum(1 for d in quiet if d.change_points), len(quiet)),
    }


def detection_counts(
    change_points_by_series: Mapping[str, int],
    days_by_series: Mapping[str, int],
    days: Sequence[DayRecord],
) -> dict[str, Any]:
    """
    How much a configuration detects at all.

    Parameters
    ----------
    change_points_by_series : Mapping[str, int]
        Change points per series, summed over its windows; every analyzed series is a key.
    days_by_series : Mapping[str, int]
        UTC days with data per series, labeled or not.
    days : Sequence[DayRecord]
        The labeled days, to find the series that have ``congestion`` days.

    Returns
    -------
    dict[str, Any]
        ``change_points``, ``series_days``, ``per_series_day``, ``series``,
        ``series_without_detection`` (ids) and
        ``series_with_congestion_days_without_detection`` (ids).
    """
    total = sum(change_points_by_series.values())
    series_days = sum(days_by_series.values())
    silent = sorted(sid for sid, count in change_points_by_series.items() if count == 0)
    with_congestion = {day.series_id for day in days if day.assertion == POSITIVE}
    return {
        "change_points": total,
        "series_days": series_days,
        "per_series_day": _ratio(total, series_days),
        "series": len(change_points_by_series),
        "series_without_detection": silent,
        "series_with_congestion_days_without_detection": [
            sid for sid in silent if sid in with_congestion
        ],
    }


# --------------------------------------------------------------------------- planted changes
def _distribution(values: Sequence[float]) -> dict[str, Any]:
    """Count, median, 90th percentile and maximum of ``values`` (``None`` when empty)."""
    if not len(values):
        return {"count": 0, "median": None, "p90": None, "max": None}
    return {
        "count": len(values),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


LATE_SECONDS = 6 * 3600
"""A final verdict emitted this long after its period ended counts as late."""


def online_summary(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """
    Summarize the reporting delays of an online configuration over every window.

    Parameters
    ----------
    windows : Sequence[Mapping[str, Any]]
        Window records; those of an online configuration hold ``change_point_delays`` and
        ``final_delays`` in seconds.

    Returns
    -------
    dict[str, Any] or None
        ``change_point_delay_s`` and ``final_delay_s`` (count, median, p90, max),
        ``late_finals`` (final verdicts more than ``LATE_SECONDS`` after the end of their
        period) and ``late_final_rate``; ``None`` for an offline configuration.
    """
    if not any("final_delays" in window for window in windows):
        return None
    points = [d for window in windows for d in window.get("change_point_delays", [])]
    finals = [d for window in windows for d in window.get("final_delays", [])]
    late = sum(delay > LATE_SECONDS for delay in finals)
    return {
        "change_point_delay_s": _distribution(points),
        "final_delay_s": _distribution(finals),
        "late_finals": late,
        "late_final_rate": _ratio(late, len(finals)),
    }


def window_cost(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Run time and peak memory per window (median, p90, max) of one configuration.

    ``peak_rss_mb`` is the peak of the worker process, so it describes a window only when
    every window ran in its own process (``evaluate.py run --fresh-processes``).
    """
    good = [window for window in windows if not window.get("error")]
    return {
        "seconds": _distribution([window["seconds"] for window in good]),
        "peak_rss_mb": _distribution(
            [window["peak_rss_mb"] for window in good if "peak_rss_mb" in window]
        ),
    }


def robust_sigma(values: np.ndarray) -> float:
    """Return the noise scale of a quiet stretch: 1.4826 times its median absolute deviation."""
    values = np.asarray(values, dtype=float)
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def plant(
    values: np.ndarray, shape: str, start: int, height: float, duration: int | None = None
) -> np.ndarray:
    """
    Add a change of known height to a copy of ``values``, leaving its level untouched.

    Parameters
    ----------
    values : np.ndarray
        Minimum RTT of a quiet stretch, in ms.
    shape : str
        ``step``: every value from ``start`` on is raised. ``boxcar``: ``duration`` values
        from ``start`` on are raised.
    start : int
        Index of the first raised value.
    height : float
        Rise in ms.
    duration : int or None
        Length of a boxcar in bins.

    Returns
    -------
    np.ndarray
        The series with the change.
    """
    planted = np.array(values, dtype=float)
    if not 0 < start < len(planted):
        raise ValueError("start must leave at least one value before the change")
    if shape == "step":
        planted[start:] += height
    elif shape == "boxcar":
        if duration is None or duration <= 0 or start + duration >= len(planted):
            raise ValueError("a boxcar needs a positive duration that ends inside the series")
        planted[start : start + duration] += height
    else:
        raise ValueError(f"unknown shape: {shape}")
    return planted


def edge_detected(detections: Iterable[int], edge: int, tolerance: int) -> bool:
    """
    Return whether a detection lies at a planted edge.

    ``edge`` is the index of the first value after the level change, so the change sits
    between ``edge - 1`` and ``edge``. Detectors differ in which of the two they report;
    a detection counts when it is within ``tolerance`` bins of either:
    ``edge - 1 - tolerance <= index <= edge + tolerance``.
    """
    return any(edge - 1 - tolerance <= index <= edge + tolerance for index in detections)


def planted_outcome(
    planted_detections: Sequence[int],
    clean_detections: Sequence[int],
    start: int,
    duration: int | None,
    tolerance: int,
) -> dict[str, Any]:
    """
    Score one planted change.

    Parameters
    ----------
    planted_detections : Sequence[int]
        Indices of the change points on the stretch with the change.
    clean_detections : Sequence[int]
        Indices of the change points on the same stretch without it.
    start : int
        Index of the first raised value.
    duration : int or None
        Boxcar length; ``None`` for a step.
    tolerance : int
        Tolerance of :func:`edge_detected`.

    Returns
    -------
    dict[str, Any]
        ``contaminated``: the unchanged stretch already had a detection at one of the
        edges, so the trial says nothing and is left out of the power. ``onset``: the rise
        was detected. ``end``: the fall was detected (``None`` for a step). ``both``:
        every edge was detected.
    """
    edges = [start] if duration is None else [start, start + duration]
    contaminated = any(edge_detected(clean_detections, edge, tolerance) for edge in edges)
    onset = edge_detected(planted_detections, start, tolerance)
    end = None if duration is None else edge_detected(planted_detections, edges[1], tolerance)
    return {
        "contaminated": contaminated,
        "onset": onset,
        "end": end,
        "both": onset if end is None else onset and end,
    }


def power_table(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Detection probability per kind of planted change.

    Parameters
    ----------
    trials : Sequence[Mapping[str, Any]]
        One mapping per planted change with ``unit`` (``sigma`` or ``ms``), ``height``,
        ``shape``, ``duration`` (``None`` for steps) and the keys of :func:`planted_outcome`.

    Returns
    -------
    list[dict[str, Any]]
        One row per ``(unit, shape, duration, height)``, sorted: ``trials`` (contaminated
        ones left out), ``contaminated``, and ``onset`` and ``both``, the shares of trials
        whose rise, or every edge, was detected (``None`` without trials).
    """
    groups: dict[tuple[str, str, int, float], list[Mapping[str, Any]]] = {}
    for trial in trials:
        key = (trial["unit"], trial["shape"], trial["duration"] or 0, float(trial["height"]))
        groups.setdefault(key, []).append(trial)
    rows = []
    for (unit, shape, duration, height), group in sorted(groups.items()):
        valid = [trial for trial in group if not trial["contaminated"]]
        rows.append(
            {
                "unit": unit,
                "shape": shape,
                "duration": duration or None,
                "height": height,
                "trials": len(valid),
                "contaminated": len(group) - len(valid),
                "onset": _ratio(sum(1 for trial in valid if trial["onset"]), len(valid)),
                "both": _ratio(sum(1 for trial in valid if trial["both"]), len(valid)),
            }
        )
    return rows


def quiet_blocks(
    assertions: Mapping[int, str],
    bins: Mapping[int, int],
    host_days: int,
    min_bins_per_day: int,
) -> list[int]:
    """
    Find the stretches of a series that can host planted changes.

    A host is ``host_days`` consecutive UTC days that are all labeled ``no_congestion`` and
    each have at least ``min_bins_per_day`` minimum-RTT bins. Hosts do not overlap: every
    run of such days is cut into consecutive blocks from its first day.

    Parameters
    ----------
    assertions : Mapping[int, str]
        Label per day index.
    bins : Mapping[int, int]
        Bins with data per day index.
    host_days : int
        Length of a host in days.
    min_bins_per_day : int
        Fewest bins a day of a host may have.

    Returns
    -------
    list[int]
        Day index of the first day of every host, in time order.
    """
    quiet = sorted(
        day
        for day, assertion in assertions.items()
        if assertion == NEGATIVE and bins.get(day, 0) >= min_bins_per_day
    )
    hosts: list[int] = []
    run: list[int] = []
    for day in quiet:
        if run and day != run[-1] + 1:
            run = []
        run.append(day)
        if len(run) == host_days:
            hosts.append(run[0])
            run = []
    return hosts


def trial_plan(
    length: int,
    sigma: float,
    heights_sigma: Sequence[float],
    heights_ms: Sequence[float],
    boxcar_bins: Sequence[int],
    repeats: int,
    rng: np.random.Generator,
    margin: int = 24,
) -> list[dict[str, Any]]:
    """
    Lay out the planted changes of one host.

    Every height (``heights_sigma`` times the host's noise scale, and ``heights_ms`` as
    they are) is planted ``repeats`` times as a step and as a boxcar of each length of
    ``boxcar_bins``, one change per run, at a position drawn from ``rng``: steps in the
    middle third of the host, boxcars anywhere at least ``margin`` bins from both ends.

    Returns
    -------
    list[dict[str, Any]]
        One mapping per run: ``unit``, ``height`` (in its unit), ``height_ms``, ``shape``,
        ``duration`` (``None`` for steps) and ``start``.
    """
    heights = [("sigma", float(h), float(h) * sigma) for h in heights_sigma]
    heights += [("ms", float(h), float(h)) for h in heights_ms]
    plan: list[dict[str, Any]] = []
    for unit, height, height_ms in heights:
        if height_ms <= 0:
            continue
        for _ in range(repeats):
            plan.append(
                {
                    "unit": unit,
                    "height": height,
                    "height_ms": height_ms,
                    "shape": "step",
                    "duration": None,
                    "start": int(rng.integers(length // 3, 2 * length // 3)),
                }
            )
            for duration in boxcar_bins:
                if length - 2 * margin - duration <= 0:
                    raise ValueError("the host is too short for this boxcar")
                plan.append(
                    {
                        "unit": unit,
                        "height": height,
                        "height_ms": height_ms,
                        "shape": "boxcar",
                        "duration": int(duration),
                        "start": int(rng.integers(margin, length - margin - duration)),
                    }
                )
    return plan


def assemble_days(
    windows: Sequence[Mapping[str, Any]],
    labels: Mapping[tuple[str, str], tuple[str, int]],
) -> list[DayRecord]:
    """
    Turn the output of one configuration on every window into labeled day records.

    Parameters
    ----------
    windows : Sequence[Mapping[str, Any]]
        One mapping per analyzed window: ``series_id``, ``day_bins`` (bins with data per
        day index, from the data, the same for every configuration), ``bin_epochs`` (epochs
        of the minimum-RTT bins as the pipeline saw them), ``change_points`` (epochs) and
        ``congested`` (``(start_epoch, end_epoch)`` pairs). A window whose analysis failed
        has the last three empty: it counts as reporting nothing.
    labels : Mapping[tuple[str, str], tuple[str, int]]
        ``(series_id, day) -> (assertion, congested_intervals)``.

    Returns
    -------
    list[DayRecord]
        One record per labeled day that has data in an analyzed window, sorted.
    """
    bins: Counter[tuple[str, int]] = Counter()
    change_points: Counter[tuple[str, int]] = Counter()
    congested: Counter[tuple[str, int]] = Counter()
    for window in windows:
        series_id = window["series_id"]
        for day, count in window["day_bins"].items():
            bins[series_id, int(day)] += count
        for day, count in count_by_day(window["change_points"]).items():
            change_points[series_id, day] += count
        periods = [(start, end) for start, end in window["congested"]]
        for day, count in congested_bins_by_day(window["bin_epochs"], periods).items():
            congested[series_id, day] += count
    records = []
    for (series_id, day), count in sorted(bins.items()):
        label = labels.get((series_id, day_string(day)))
        if label is None:
            continue
        records.append(
            DayRecord(
                series_id=series_id,
                day=day_string(day),
                assertion=label[0],
                congested_intervals=label[1],
                bins=count,
                change_points=change_points[series_id, day],
                congested_bins=congested[series_id, day],
            )
        )
    return records


def grouped_validation(
    candidates: Mapping[str, Sequence[DayRecord]], groups: Mapping[str, str]
) -> dict[str, Any]:
    """Choose by inference F1 outside each group and pool the held-out predictions.

    All candidates must cover the same labeled days. In a tie, the first candidate wins.
    """
    if not candidates:
        raise ValueError("No candidates to compare")
    reference = None
    by_group: dict[str, dict[str, list[DayRecord]]] = {}
    for name, days in candidates.items():
        labels = {(d.series_id, d.day): d.assertion for d in days}
        if len(labels) != len(days) or (reference is not None and labels != reference):
            raise ValueError(f"{name} must cover the same labeled days exactly once")
        reference = labels
        by_group[name] = {}
        for day in days:
            if day.assertion not in (POSITIVE, NEGATIVE):
                continue
            if day.series_id not in groups:
                raise ValueError(f"Missing group for {day.series_id}")
            by_group[name].setdefault(groups[day.series_id], []).append(day)

    group_ids = sorted(next(iter(by_group.values())))
    if len(group_ids) < 2:
        raise ValueError("Need at least two groups with scored days")

    def score(days: list[DayRecord]) -> dict[str, Any]:
        return confusion(
            [day.flagged("inference") for day in days],
            [day.assertion == POSITIVE for day in days],
        )

    folds = []
    held_out = []
    for held in group_ids:
        scores = {}
        for name, partitions in by_group.items():
            train = [day for group in group_ids if group != held for day in partitions[group]]
            if not any(day.assertion == POSITIVE for day in train):
                raise ValueError(f"No congestion days outside {held}")
            scores[name] = score(train)["f1"]
        winner = max(scores, key=scores.__getitem__)
        test = by_group[winner][held]
        held_out.extend(test)
        folds.append({"group": held, "selected": winner, "train_f1": scores, "test": score(test)})
    return {"folds": folds, "pooled": score(held_out)}
