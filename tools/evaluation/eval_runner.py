"""
The part of the evaluation harness that runs Jitterbug.

It uses the public API only (``JitterbugConfig``, ``JitterbugAnalyzer``,
``ChangePointDetector``, ``DataLoader``), so it runs unchanged against any checkout of
Jitterbug that is first on ``sys.path`` (``evaluate.py run --jitterbug-src``). Import this
module only after ``sys.path`` is final.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import eval_scoring as scoring
import numpy as np
from eval_data import Host, Window

from jitterbug import JitterbugAnalyzer
from jitterbug.detection import ChangePointDetector
from jitterbug.io import DataLoader
from jitterbug.models import JitterbugConfig, MinimumRTTDataset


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


def detection_key(overrides: dict[str, Any]) -> str:
    """
    Identify what decides the change points of a configuration.

    Two named configurations with the same key (say, one detector with each jitter method)
    share their planted-change runs.
    """
    config = build_config(overrides)
    return json.dumps(
        {
            "change_point_detection": config.change_point_detection.model_dump(),
            "minimum_interval_minutes": config.data_processing.minimum_interval_minutes,
        },
        sort_keys=True,
    )


def analyze_window(overrides: dict[str, Any], window: Window) -> dict[str, Any]:
    """
    Run the whole pipeline of one configuration on one window.

    Returns
    -------
    dict[str, Any]
        ``series_id``, ``index``, ``bin_epochs``, ``change_points`` (epochs), ``congested``
        (``[start_epoch, end_epoch]`` of the periods inferred as congested), ``periods``
        (all inferred periods), ``seconds`` and ``error`` (``None``, or the message of the
        exception: the lists are then empty and the window counts as reporting nothing).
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
        analyzer = JitterbugAnalyzer(build_config(overrides))
        result = analyzer.analyze_from_dataframe(window.frame())
        minimum = getattr(analyzer, "min_rtt_data", None)
        if minimum is not None:
            record["bin_epochs"] = [float(epoch) for epoch in minimum.to_arrays()[0]]
        record["change_points"] = [
            float(point.epoch) for point in getattr(analyzer, "change_points", [])
        ]
        record["periods"] = len(result.inferences)
        record["congested"] = [
            [float(inference.start_epoch), float(inference.end_epoch)]
            for inference in result.inferences
            if inference.is_congested
        ]
    except Exception as error:  # a crash is a result of the configuration: record it
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = time.perf_counter() - started
    return record


def _detect(detector: ChangePointDetector, dataset: MinimumRTTDataset) -> list[int]:
    """Return the indices, in ``dataset``, of the change points the detector reports."""
    epochs = dataset.to_arrays()[0]
    points = detector.detect(dataset)
    return sorted(int(np.argmin(np.abs(epochs - point.epoch))) for point in points)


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
        detector = ChangePointDetector(config.change_point_detection)
        minimum = (
            DataLoader()
            .load_from_dataframe(host.frame())
            .compute_minimum_intervals(config.data_processing.minimum_interval_minutes)
        )
        values = minimum.to_arrays()[1]
        sigma = scoring.robust_sigma(values)
        record.update(bins=len(values), level_ms=float(np.median(values)), sigma_ms=sigma)
        clean = _detect(detector, minimum)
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
            dataset = MinimumRTTDataset(
                measurements=[
                    measurement.model_copy(update={"rtt_value": float(value)})
                    for measurement, value in zip(minimum.measurements, planted, strict=True)
                ],
                interval_minutes=minimum.interval_minutes,
            )
            outcome = scoring.planted_outcome(
                _detect(detector, dataset),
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
