"""
Sliding-window back end: rerun the offline pipeline as the stream grows.

The baseline the incremental detector is measured against. Every ``rerun_every_bins``
closed minimum-RTT bins, the configured detector runs on the trailing ``window_hours`` of
raw samples. A change point is emitted once the detector has placed one within
``TOLERANCE_BINS`` of the same bin in ``stable_runs`` consecutive reruns; change points are
emitted in time order and never retracted. A change point that only stabilizes after a
later one was emitted is dropped (time order is kept).

Final verdicts are what the sequential pipeline (latency jumps, the configured jitter
method, congestion inference) says about the periods between *emitted* change points, not
about the detector's own periods of that rerun. They form a contiguous chain: the verdict
on the period that starts at the last judged boundary is emitted once the change point that
closes it has been emitted and the verdict has been the same in ``stable_runs`` consecutive
reruns. The detector may move, split or withdraw a boundary from one rerun to the next;
judging the emitted boundaries keeps that from delaying a verdict. A closed period the
pipeline cannot judge (with dispersion, one whose previous period has no dispersion value)
is skipped after ``stable_runs`` reruns. If the window moves past a period before it is
judged, that period is skipped with a warning. Either way the chain resumes at the next
emitted change point. The open period after the last emitted change point gets a
provisional verdict from the shared two-period rule, with the configured jitter method
(trailing filters for dispersion), once it holds ``min_period_samples`` jitter samples, as
in the incremental back end.

The window start opens the baseline period, as the stream start does in the incremental
back end: it stands in for the first change point of every rerun, so the first period after
it can be judged (the sequential pipeline needs three change points per verdict). Once the
window has moved past the stream start, change points touching its left edge are ignored:
they are cut by the window and were emitted long before.
"""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ..analyzer import JitterbugAnalyzer
from ..io.normalize import normalize
from ..models import (
    ChangePoint,
    CongestionInference,
    JitterbugConfig,
    MinimumRTTDataset,
    RTTDataset,
)
from .online_analyzer import OpenPeriodBins, StreamingEvent, verdict_event
from .verdict import two_period_verdict

logger = logging.getLogger(__name__)

TOLERANCE_BINS = 2
"""Two boundaries this many bins apart or closer are the same boundary (30 min at 15-min bins).

The offline detector moves a change point by a bin or two as the window slides; the
sequential pipeline keeps change points at least ``change_point_detection.min_time_elapsed``
apart (two bins by default), so a larger tolerance would merge real boundaries."""


class SlidingWindowJitterbug:
    """
    Streaming congestion inference by rerunning the offline pipeline on a window.

    Same interface as ``OnlineJitterbug``: ``push(epoch, rtt)`` returns the events the
    sample triggered, ``flush()`` closes the open bin and reruns once, ``events`` holds
    everything emitted. Samples must arrive in non-decreasing epoch order.

    Parameters
    ----------
    config : JitterbugConfig, optional
        ``streaming.window_hours``, ``streaming.rerun_every_bins`` and
        ``streaming.stable_runs`` drive the back end; the detector and jitter method are
        those of the sequential mode (``analysis_mode`` is forced to ``sequential``).
    """

    def __init__(self, config: JitterbugConfig | None = None) -> None:
        self.config = config or JitterbugConfig()
        self.streaming = self.config.streaming
        if self.streaming.revise_change_points:
            logger.warning(
                "streaming.revise_change_points only applies to the bocpd back end; "
                "ignored with backend=window"
            )
        if self.streaming.standardize:
            logger.warning(
                "streaming.standardize only applies to the bocpd back end; ignored with "
                "backend=window (the offline detector has change_point_detection.bcp_standardize)"
            )
        offline = self.config.model_copy(deep=True)
        offline.analysis_mode = "sequential"
        offline.verbose = False
        self._analyzer = JitterbugAnalyzer(offline)

        self._interval_s = self.config.data_processing.minimum_interval_minutes * 60
        self._window_s = self.streaming.window_hours * 3600

        self._raw_epochs: list[float] = []
        self._raw_rtts: list[float] = []
        self._bin_id: int | None = None
        self._bin_min_rtt = math.inf
        self._bin_min_epoch = math.inf
        self._bins_since_rerun = 0
        self._stream_start: float | None = None

        self._cp_streak: dict[int, int] = {}
        # Period (start, end) -> (verdict, consecutive reruns that gave it).
        self._verdict_streak: dict[tuple[float, float], tuple[bool, int]] = {}
        self._next_final_start: float | None = None  # boundary the next final must start at
        self._unjudged_runs = 0  # reruns in which the closed period there had no verdict
        self._provisional_done: set[int] = set()
        self._congestion_state = False

        self.change_points: list[float] = []
        self.events: list[StreamingEvent] = []

    # ------------------------------------------------------------------ stream input
    def push(self, epoch: float, rtt: float) -> list[StreamingEvent]:
        """Consume one RTT sample (seconds, milliseconds) and return the events it triggered."""
        events: list[StreamingEvent] = []
        if not (rtt > 0) or not math.isfinite(rtt) or not math.isfinite(epoch):
            return events
        if self._raw_epochs and epoch < self._raw_epochs[-1]:
            logger.debug("Out-of-order sample at %s dropped", epoch)
            return events
        bin_id = int(epoch // self._interval_s)
        if self._bin_id is None:
            self._bin_id = bin_id
            self._stream_start = epoch
        elif bin_id > self._bin_id:
            events.extend(self._close_bin(closing_epoch=epoch))
            self._bin_id = bin_id
        self._bin_min_rtt = min(self._bin_min_rtt, rtt)
        self._bin_min_epoch = min(self._bin_min_epoch, epoch)
        self._raw_epochs.append(epoch)
        self._raw_rtts.append(rtt)
        self.events.extend(events)
        return events

    def flush(self) -> list[StreamingEvent]:
        """Close the open bin and rerun once, whatever the cadence."""
        if self._bin_id is None or not math.isfinite(self._bin_min_rtt):
            return []
        self._bins_since_rerun = self.streaming.rerun_every_bins  # force a rerun
        events = self._close_bin(closing_epoch=self._raw_epochs[-1])
        self._bin_id = None
        self.events.extend(events)
        return events

    def open_period_bins(self) -> OpenPeriodBins | None:
        """
        Closed bins of the open period and of the previous one, within the window.

        Read-only; used by ``StateChangeTracker`` for its early latency-jump estimate.
        The open bin and samples already pruned from the window are left out.

        Returns
        -------
        OpenPeriodBins or None
            ``None`` until two change points (the stream start and one more) exist.
        """
        if len(self.change_points) < 2 or not self._raw_epochs:
            return None
        prev_start, cur_start = self.change_points[-2], self.change_points[-1]
        epochs = np.asarray(self._raw_epochs)
        rtts = np.asarray(self._raw_rtts)
        bin_ids = (epochs // self._interval_s).astype(np.int64)
        closed = bin_ids < self._bin_id if self._bin_id is not None else np.ones_like(bin_ids, bool)
        grouped = pd.DataFrame({"epoch": epochs[closed], "rtt": rtts[closed]}).groupby(
            bin_ids[closed]
        )
        bin_epochs = grouped["epoch"].min().to_numpy()
        bin_values = grouped["rtt"].min().to_numpy()
        return OpenPeriodBins(
            start_epoch=cur_start,
            previous=bin_values[(bin_epochs >= prev_start) & (bin_epochs < cur_start)],
            current=bin_values[bin_epochs >= cur_start],
        )

    # ------------------------------------------------------------------ reruns
    def _close_bin(self, closing_epoch: float) -> list[StreamingEvent]:
        events: list[StreamingEvent] = []
        self._bin_min_rtt = math.inf
        self._bin_min_epoch = math.inf
        if not self.change_points and self._stream_start is not None:
            # The stream start opens the baseline period, as in the incremental back end.
            self.change_points.append(self._stream_start)
            events.append(
                StreamingEvent(
                    kind="change_point", emitted_at=closing_epoch, start_epoch=self._stream_start
                )
            )
        self._bins_since_rerun += 1
        if self._bins_since_rerun >= self.streaming.rerun_every_bins:
            self._bins_since_rerun = 0
            events.extend(self._rerun(closing_epoch))
        return events

    def _window(self, now: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Raw samples in the trailing window (pruning older ones) and the window start."""
        start = max(now - self._window_s, self._stream_start or -math.inf)
        epochs = np.asarray(self._raw_epochs)
        first = int(np.searchsorted(epochs, start, side="left"))
        if first > 0:
            del self._raw_epochs[:first]
            del self._raw_rtts[:first]
        return np.asarray(self._raw_epochs), np.asarray(self._raw_rtts), start

    def _detect(
        self, epochs: np.ndarray, rtts: np.ndarray
    ) -> tuple[RTTDataset, MinimumRTTDataset, list[ChangePoint]]:
        """The window's samples, its minimum-RTT bins and the detector's change points."""
        # The samples were normalized when they were loaded or streamed in; the
        # default schema (epoch seconds, RTT milliseconds) describes this frame,
        # whatever the user's input settings are.
        dataset = normalize(pd.DataFrame({"epoch": epochs, "rtt_value": rtts}))
        min_rtt = dataset.compute_minimum_intervals(
            self.config.data_processing.minimum_interval_minutes
        )
        if len(min_rtt) < 2:
            return dataset, min_rtt, []
        return dataset, min_rtt, self._analyzer.change_point_detector.detect(min_rtt)

    def _judge(
        self, dataset: RTTDataset, min_rtt: MinimumRTTDataset, boundaries: list[float]
    ) -> list[CongestionInference]:
        """The sequential pipeline's verdicts on the periods between ``boundaries``."""
        if len(boundaries) < 3:
            return []
        analyzer = self._analyzer
        cps = [
            ChangePoint(
                timestamp=datetime.fromtimestamp(epoch, tz=UTC),
                epoch=epoch,
                confidence=1.0,
                algorithm="emitted",
            )
            for epoch in boundaries
        ]
        jumps = analyzer.latency_jump_analyzer.analyze(min_rtt, cps)
        if self.config.jitter_analysis.method == "jitter_dispersion":
            jitter = analyzer.jitter_analyzer.analyze_jitter_dispersion(min_rtt, cps)
        else:
            jitter = analyzer.jitter_analyzer.analyze_ks_test(dataset, cps)
        return analyzer.congestion_inference_analyzer.infer(jumps, jitter)

    def _bin(self, epoch: float) -> int:
        return int(epoch // self._interval_s)

    def _emitted_near(self, epoch: float) -> float | None:
        """The emitted change point within ``TOLERANCE_BINS`` of ``epoch``, if any."""
        target = self._bin(epoch)
        for cp in reversed(self.change_points):
            if abs(self._bin(cp) - target) <= TOLERANCE_BINS:
                return cp
        return None

    def _rerun(self, now: float) -> list[StreamingEvent]:
        events: list[StreamingEvent] = []
        epochs, rtts, window_start = self._window(now)
        if len(epochs) < 2:
            return events
        dataset, min_rtt, offline_cps = self._detect(epochs, rtts)
        truncated = window_start > (self._stream_start or -math.inf)
        edge = window_start + self._interval_s if truncated else -math.inf
        stable = self.streaming.stable_runs

        # Change points: within the tolerance of the same bin for `stable` reruns, after
        # the window edge, later than and not within the tolerance of an emitted one. The
        # spacing between change points is the offline detector's
        # (change_point_detection.min_time_elapsed); re-filtering here would leave offline
        # periods without an emitted boundary.
        neighbors = range(-TOLERANCE_BINS, TOLERANCE_BINS + 1)
        seen: dict[int, tuple[float, float]] = {}
        for cp in offline_cps:
            if cp.epoch > edge:
                seen[self._bin(cp.epoch)] = (cp.epoch, cp.confidence)
        self._cp_streak = {
            k: 1 + max(self._cp_streak.get(k + d, 0) for d in neighbors) for k in seen
        }
        for cp_key in sorted(seen):
            cp_epoch, confidence = seen[cp_key]
            if self._cp_streak[cp_key] < stable:
                continue
            if cp_epoch <= self.change_points[-1] or self._emitted_near(cp_epoch) is not None:
                continue
            self.change_points.append(cp_epoch)
            if self._next_final_start is None:
                self._next_final_start = cp_epoch  # the first period that can be judged
            events.append(
                StreamingEvent(
                    kind="change_point",
                    emitted_at=now,
                    start_epoch=cp_epoch,
                    detector_probability=confidence,
                )
            )

        # Verdicts on the periods between emitted change points; the window start stands in
        # for the boundary before the first of them that is still inside the window.
        first_epoch = min_rtt.measurements[0].epoch
        inside = [cp for cp in self.change_points if cp > max(edge, first_epoch)]
        verdicts = {
            (period.start_epoch, period.end_epoch): period
            for period in self._judge(dataset, min_rtt, [first_epoch, *inside])
        }
        streak: dict[tuple[float, float], tuple[bool, int]] = {}
        for key, period in verdicts.items():
            is_congested = bool(period.is_congested)
            before = self._verdict_streak.get(key)
            runs = before[1] + 1 if before is not None and before[0] == is_congested else 1
            streak[key] = (is_congested, runs)
        self._verdict_streak = streak

        # Final verdicts: a contiguous chain whose boundaries are emitted change points.
        # n_prev / n_curr count what the jitter test looked at: raw jitter samples for the
        # KS test, causal dispersion values for dispersion (as the provisional verdicts do).
        jitter_epochs = epochs[1:]
        obs_epochs = jitter_epochs
        if self.config.jitter_analysis.method == "jitter_dispersion":
            grouped = pd.DataFrame({"epoch": epochs, "rtt": rtts}).groupby(
                epochs // self._interval_s
            )
            obs_epochs, _ = self._analyzer.jitter_analyzer.compute_causal_jitter_dispersion(
                grouped["epoch"].min().to_numpy(), grouped["rtt"].min().to_numpy()
            )
        while self._next_final_start is not None:
            start_cp = self._next_final_start
            judged = next((key for key in verdicts if key[0] == start_cp), None)
            if judged is None:
                if start_cp <= edge:
                    # The window left this period behind before it was judged.
                    later = [cp for cp in self.change_points if cp > edge]
                    logger.warning(
                        "Period starting at %s left the window before it was judged; skipped",
                        start_cp,
                    )
                    self._next_final_start = later[0] if later else None
                    self._unjudged_runs = 0
                    if self._next_final_start == start_cp:
                        break
                    continue
                closed = start_cp != self.change_points[-1]
                self._unjudged_runs = self._unjudged_runs + 1 if closed else 0
                if self._unjudged_runs < stable:
                    break  # the period is still open, or may yet be judged
                # Closed, and the pipeline has no verdict on it (too short for the jitter
                # method): the offline run has none either. The chain moves on.
                logger.debug("No verdict on the period starting at %s; skipped", start_cp)
                self._unjudged_runs = 0
                self._next_final_start = next(cp for cp in self.change_points if cp > start_cp)
                continue
            self._unjudged_runs = 0
            is_congested, runs = streak[judged]
            if runs < stable:
                break
            period = verdicts[judged]
            end_cp = judged[1]
            prev_cp = next(
                (cp for cp in reversed(self.change_points) if cp < start_cp), window_start
            )
            prev_start = max(prev_cp, window_start)
            in_prev = (obs_epochs >= prev_start) & (obs_epochs < start_cp)
            in_cur = (obs_epochs >= start_cp) & (obs_epochs <= end_cp)
            self._congestion_state = is_congested
            self._next_final_start = end_cp
            jump = period.latency_jump
            jitter = period.jitter_analysis
            ks = jitter is not None and jitter.method == "ks_test"
            events.append(
                StreamingEvent(
                    kind="verdict",
                    emitted_at=now,
                    start_epoch=start_cp,
                    end_epoch=end_cp,
                    stage="final",
                    is_congested=is_congested,
                    confidence=float(period.confidence),
                    has_jump=None if jump is None else jump.has_jump,
                    jump_magnitude=None if jump is None else jump.magnitude,
                    has_jitter=None if jitter is None else jitter.has_significant_jitter,
                    ks_statistic=jitter.jitter_metric if ks and jitter is not None else None,
                    p_value=jitter.p_value if ks and jitter is not None else None,
                    n_prev=int(np.count_nonzero(in_prev)),
                    n_curr=int(np.count_nonzero(in_cur)),
                    jitter_method=None if jitter is None else jitter.method,
                    jitter_metric=None if jitter is None else jitter.jitter_metric,
                )
            )

        # Provisional verdict for the open period after the last emitted change point.
        if len(self.change_points) >= 2:
            cur_start = self.change_points[-1]
            open_key = self._bin(cur_start)
            if open_key not in self._provisional_done:
                prev_start = max(self.change_points[-2], window_start)
                jitter_values = np.diff(rtts)
                cur_jitter = jitter_values[jitter_epochs >= cur_start]
                if len(cur_jitter) >= self.streaming.min_period_samples:
                    prev_jitter = jitter_values[
                        (jitter_epochs >= prev_start) & (jitter_epochs < cur_start)
                    ]
                    grouped = pd.DataFrame({"epoch": epochs, "rtt": rtts}).groupby(
                        epochs // self._interval_s
                    )
                    bin_ids = grouped["rtt"].min().index.to_numpy()
                    bin_values = grouped["rtt"].min().to_numpy()
                    bin_epochs = grouped["epoch"].min().to_numpy()
                    prev_id, cur_id = self._bin(prev_start), self._bin(cur_start)
                    prev_bins = bin_values[(bin_ids >= prev_id) & (bin_ids < cur_id)]
                    cur_bins = bin_values[bin_ids >= cur_id]
                    if self.config.jitter_analysis.method == "jitter_dispersion":
                        d_epochs, d_values = (
                            self._analyzer.jitter_analyzer.compute_causal_jitter_dispersion(
                                bin_epochs, bin_values
                            )
                        )
                        prev_jitter = d_values[(d_epochs >= prev_start) & (d_epochs < cur_start)]
                        cur_jitter = d_values[d_epochs >= cur_start]
                        needed = (
                            self._analyzer.jitter_analyzer.causal_dispersion_delay
                            + self.config.jitter_analysis.moving_average_order
                        )
                        if len(cur_jitter) < needed:
                            return events  # wait until values reflect the new period
                    provisional = two_period_verdict(
                        prev_bins,
                        cur_bins,
                        prev_jitter,
                        cur_jitter,
                        self._congestion_state,
                        self.config,
                    )
                    self._provisional_done.add(open_key)
                    events.append(verdict_event(provisional, "provisional", now, cur_start, None))
        return events
