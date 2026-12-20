"""
The part of the evaluation harness that runs Jitterbug.

It uses the public API only (``JitterbugConfig``, ``JitterbugAnalyzer``,
``ChangePointDetector``, ``DataLoader``, and ``jitterbug.streaming`` for the online back
ends), so it runs unchanged against any checkout of Jitterbug that is first on ``sys.path``
(``evaluate.py run --jitterbug-src``). Import this module only after ``sys.path`` is final.

A configuration with a ``streaming`` section is *online*: its windows are replayed sample by
sample through the back end that section names, and what is scored is what the replay
emitted (change points, and the final verdicts that are congested).
"""

from __future__ import annotations

import json
import logging
import resource
import sys
import time
from typing import Any

import eval_scoring as scoring
import numpy as np
from eval_data import Host, Window

from jitterbug import JitterbugAnalyzer
from jitterbug.detection import ChangePointDetector
from jitterbug.io import DataLoader
from jitterbug.models import JitterbugConfig, MinimumRTTDataset
from jitterbug.streaming import create_online_analyzer, replay


def init_worker() -> None:
    """Quiet the package's logs and keep every worker on one thread."""
    logging.getLogger("jitterbug").setLevel(logging.ERROR)
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


def build_config(overrides: dict[str, Any]) -> JitterbugConfig:
    """Return the package defaults with ``overrides`` (a partial configuration) applied."""
    return JitterbugConfig(**overrides)


def is_online(overrides: dict[str, Any]) -> bool:
    """Whether the configuration runs an online back end (it has a ``streaming`` section)."""
    return "streaming" in overrides


def detection_key(overrides: dict[str, Any]) -> str:
    """
    Identify what decides the change points of a configuration.

    Two named configurations with the same key (say, one detector with each jitter method)
    share their planted-change runs.
    """
    config = build_config(overrides)
    key = {
        "change_point_detection": config.change_point_detection.model_dump(),
        "minimum_interval_minutes": config.data_processing.minimum_interval_minutes,
    }
    if is_online(overrides):
        key["streaming"] = config.streaming.model_dump()
    return json.dumps(key, sort_keys=True)


def online_outcome(events: list[Any]) -> dict[str, Any]:
    """
    Reduce the events of a replay to what the harness scores.

    Returns
    -------
    dict[str, Any]
        ``change_points`` (epochs, revisions applied, without the stream start, which every
        replay reports), ``congested`` (``[start_epoch, end_epoch]`` of the congested final
        verdicts), ``periods`` (final verdicts), ``change_point_delays`` and
        ``final_delays`` (seconds from a change point, or from the end of a period, to the
        sample that reported it).
    """
    points = [event for event in events if event.kind == "change_point"][1:]
    moved = {event.revised_from: event.start_epoch for event in events if event.kind == "revision"}

    def latest(epoch: float) -> float:
        while epoch in moved:
            epoch = moved[epoch]
        return epoch

    finals = [event for event in events if event.kind == "verdict" and event.stage == "final"]
    return {
        "change_points": [float(latest(event.start_epoch)) for event in points],
        "congested": [
            [float(event.start_epoch), float(latest(event.end_epoch))]
            for event in finals
            if event.is_congested
        ],
        "periods": len(finals),
        "change_point_delays": [float(event.delay) for event in points],
        "final_delays": [float(event.delay) for event in finals],
    }


def analyze_window(overrides: dict[str, Any], window: Window) -> dict[str, Any]:
    """
    Run the whole pipeline of one configuration on one window.

    Returns
    -------
    dict[str, Any]
        ``series_id``, ``index``, ``bin_epochs``, ``change_points`` (epochs), ``congested``
        (``[start_epoch, end_epoch]`` of the periods inferred as congested), ``periods``
        (all inferred periods), ``seconds``, ``peak_rss_mb`` (peak resident memory of the
        worker process so far: that of this window alone only with one window per process,
        ``evaluate.py run --fresh-processes``) and ``error`` (``None``, or the message of
        the exception: the lists are then empty and the window counts as reporting nothing).
        An online configuration adds ``change_point_delays`` and ``final_delays``
        (:func:`online_outcome`).
    """
    record: dict[str, Any] = {
        "series_id": window.series_id,
        "index": window.index,
        "bin_epochs": [],
        "change_points": [],
        "congested": [],
        "periods": 0,
        "error": None,
    }
    started = time.perf_counter()
    try:
        config = build_config(overrides)
        if is_online(overrides):
            dataset = DataLoader().load_from_dataframe(window.frame())
            minimum = dataset.compute_minimum_intervals(
                config.data_processing.minimum_interval_minutes
            )
            outcome = online_outcome(replay(dataset, config))
            record["bin_epochs"] = [float(epoch) for epoch in minimum.to_arrays()[0]]
            record.update(outcome)
        else:
            analyzer = JitterbugAnalyzer(config)
            result = analyzer.analyze_from_dataframe(window.frame())
            # Read directly: a checkout without these attributes must fail here, not look quiet.
            record["bin_epochs"] = [float(epoch) for epoch in analyzer.min_rtt_data.to_arrays()[0]]
            record["change_points"] = [float(point.epoch) for point in analyzer.change_points]
            record["periods"] = len(result.inferences)
            record["congested"] = [
                [float(inference.start_epoch), float(inference.end_epoch)]
                for inference in result.inferences
                if inference.is_congested
            ]
    except Exception as error:  # a crash is a result of the configuration: record it
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = time.perf_counter() - started
    # Linux reports KiB, macOS bytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record["peak_rss_mb"] = peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    return record


def _detect(
    config: JitterbugConfig, online: bool, minimum: MinimumRTTDataset, values: np.ndarray
) -> list[int]:
    """
    Return the indices of the change points reported on ``minimum`` with ``values``.

    Offline, the change point stage runs on the bins. Online, the back end gets one sample
    per bin, at the bin's epoch, so its minimum-RTT bins are these values, and its change
    point events are read; the stream start is left out.
    """
    epochs = minimum.to_arrays()[0]
    if online:
        analyzer = create_online_analyzer(config)
        for epoch, value in zip(epochs, values, strict=True):
            analyzer.push(float(epoch), float(value))
        analyzer.flush()
        found = online_outcome(analyzer.events)["change_points"]
    else:
        dataset = MinimumRTTDataset(
            measurements=[
                measurement.model_copy(update={"rtt_value": float(value)})
                for measurement, value in zip(minimum.measurements, values, strict=True)
            ],
            interval_minutes=minimum.interval_minutes,
        )
        detector = ChangePointDetector(config.change_point_detection)
        found = [point.epoch for point in detector.detect(dataset)]
    return sorted(int(np.argmin(np.abs(epochs - epoch))) for epoch in found)


def planted_host(
    overrides: dict[str, Any], host: Host, host_index: int, settings: dict[str, Any]
) -> dict[str, Any]:
    """
    Plant every change of the grid in one host and run the change point stage on each.

    The host's minimum-RTT series comes from the package (``compute_minimum_intervals``);
    a planted run differs from it only in the values that were raised, so its level, noise
    and gaps are the real ones.

    Parameters
    ----------
    overrides : dict[str, Any]
        Partial configuration.
    host : Host
        Quiet stretch.
    host_index : int
        Position of the host in the list; with ``settings["seed"]`` it seeds the positions,
        so every configuration gets the same changes.
    settings : dict[str, Any]
        ``heights_sigma``, ``heights_ms``, ``boxcar_bins``, ``repeats``, ``tolerance_bins``
        and ``seed``.

    Returns
    -------
    dict[str, Any]
        ``series_id``, ``start_day``, ``bins``, ``level_ms`` (median), ``sigma_ms``,
        ``clean_detections`` (count on the unchanged host), ``trials`` (the plan of
        :func:`eval_scoring.trial_plan` with the keys of
        :func:`eval_scoring.planted_outcome`), ``seconds`` and ``error``.
    """
    record: dict[str, Any] = {
        "series_id": host.series_id,
        "start_day": host.start_day,
        "days": host.days,
        "trials": [],
        "error": None,
    }
    started = time.perf_counter()
    try:
        config = build_config(overrides)
        online = is_online(overrides)
        minimum = (
            DataLoader()
            .load_from_dataframe(host.frame())
            .compute_minimum_intervals(config.data_processing.minimum_interval_minutes)
        )
        values = minimum.to_arrays()[1]
        sigma = scoring.robust_sigma(values)
        record.update(bins=len(values), level_ms=float(np.median(values)), sigma_ms=sigma)
        clean = _detect(config, online, minimum, values)
        record["clean_detections"] = len(clean)
        rng = np.random.default_rng([int(settings["seed"]), host_index])
        plan = scoring.trial_plan(
            len(values),
            sigma,
            settings["heights_sigma"],
            settings["heights_ms"],
            settings["boxcar_bins"],
            settings["repeats"],
            rng,
        )
        for trial in plan:
            planted = scoring.plant(
                values, trial["shape"], trial["start"], trial["height_ms"], trial["duration"]
            )
            outcome = scoring.planted_outcome(
                _detect(config, online, minimum, planted),
                clean,
                trial["start"],
                trial["duration"],
                settings["tolerance_bins"],
            )
            record["trials"].append({**trial, **outcome})
    except Exception as error:  # a crash is a result of the configuration: record it
        record["error"] = f"{type(error).__name__}: {error}"
        record["trials"] = []
    record["seconds"] = time.perf_counter() - started
    return record
