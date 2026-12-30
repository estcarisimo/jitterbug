"""
Online (streaming) Jitterbug pipeline.

The sequential pipeline is retrospective twice over: the offline Bayesian detector sees
the whole series, and the verdict for period ``i`` needs change point ``i + 1`` to close
the period. This module runs the same decision rule one RTT sample at a time:

1. Minimum-RTT bins close when a sample from a later bin arrives (causal binning).
2. Each closed bin feeds a Bayesian online change point detector (Adams & MacKay 2007,
   ``bayesian_changepoint_detection.streaming.OnlineChangepointDetector``). A change
   point is declared when the MAP run length drops (default), or when the posterior that
   a segment started ``lag`` bins ago (``lag``) or within the last ``lag`` bins
   (``window``) exceeds a threshold. On the paper dataset the MAP rule recovers 14 of the
   15 reference congestion periods with no spurious one, like the offline pipeline, and
   reports congestion onsets one bin (15 min) after they start. The fixed-delay rules
   recover 5 to 12 (``lag``) or 5 to 15 (``window``) of the 15 depending on the setting but
   always with 3 to 6 spurious congested periods, because the posterior mass of a change
   spreads over several run lengths (see ``docs/ONLINE_MODE.md``).
3. The stream start opens the baseline period. When a change point opens a new period, a
   *provisional* verdict is emitted as soon as the open period holds ``min_period_samples``
   jitter samples. When the next change point closes the period, the *final* verdict is
   emitted with the full period, which is exactly what the sequential pipeline computes.

The MAP rule refines a boundary after first reporting it: a few bins later, the most
probable segment start moves one to three bins later. Such a refinement is closer than
``streaming.min_time_elapsed`` to the change point it refines, so by default it is dropped.
With ``streaming.revise_change_points`` it is reported as a ``revision`` event instead
(``start_epoch`` the new epoch, ``revised_from`` the old one): the open period starts at
the revised epoch from then on, its provisional verdict is emitted again on the revised
period, and its final verdict uses it. The stream start is never revised, and the final
verdict of the period before, already emitted, keeps its ``end_epoch``; consumers that
want the period's revised end follow the revision.

Both jitter methods work online. The Kolmogorov-Smirnov test uses consecutive RTT
differences and is causal as it stands. Jitter dispersion uses the trailing version of
the offline filters (``JitterAnalyzer.compute_causal_jitter_dispersion``): same window
lengths, each ending at the bin it describes, so its series is the offline one delayed
by ``JitterAnalyzer.causal_dispersion_delay`` bins (6 bins, 1.5 h, by default). A
dispersion value reflects the new period alone only after that delay, so a provisional
verdict with dispersion waits until the open period holds ``delay + moving_average_order``
dispersion values (12 bins, 3 h, by default); with fewer, the provisional verdict is still
dominated by the previous period's jitter (11 of 31 flipped on the paper dataset with 6,
none with 12).

The detector's prior on the noise variance (``streaming.prior_alpha``, ``prior_beta``) is
fixed, so what it reports depends on the unit of its input: the paper dataset gives 33
change points in milliseconds and 3 in seconds. With ``streaming.standardize`` the detector
runs on ``(x - center) / scale`` instead, with the median and the robust noise scale of the
first ``streaming.standardize_warmup_bins`` bins (``robust_location_scale``, the estimator
the offline ``bcp`` detector uses on the whole series). The two numbers are fixed once
known, because the detector's state is in the units of its input. The bins of the warm-up
wait in a buffer and are fed in order when it ends, so a change point inside the warm-up is
reported then, at its own epoch. Only the detector's input is transformed: epochs, jump
magnitudes and verdicts stay in the units of the data.

Settings live in ``JitterbugConfig.streaming`` (``models.config.StreamingConfig``); the bin
width, latency jump threshold, significance level and device come from the shared
sections of ``JitterbugConfig``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np

from ..analysis.jitter_analyzer import JitterAnalyzer
from ..detection.algorithms import bcp_backend_arguments, robust_location_scale
from ..models import JitterbugConfig
from .verdict import PeriodVerdict, two_period_verdict

logger = logging.getLogger(__name__)


@dataclass
class StreamingEvent:
    """
    Something the online pipeline decided while consuming the stream.

    ``change_point``: a new period starts at ``start_epoch``. ``verdict``: a provisional or
    final verdict on the period that starts at ``start_epoch``. ``revision``: the last
    change point moved from ``revised_from`` to ``start_epoch`` (``bocpd`` back end with
    ``streaming.revise_change_points``); later events about that period use the new epoch.
    """

    kind: Literal["change_point", "verdict", "revision"]
    emitted_at: float
    """Epoch of the sample whose arrival triggered the event."""
    start_epoch: float
    """Change point epoch, or start of the period a verdict is about."""
    end_epoch: float | None = None
    stage: Literal["provisional", "final"] | None = None
    is_congested: bool | None = None
    confidence: float | None = None
    has_jump: bool | None = None
    jump_magnitude: float | None = None
    has_jitter: bool | None = None
    ks_statistic: float | None = None
    p_value: float | None = None
    n_prev: int = 0
    n_curr: int = 0
    detector_probability: float | None = None
    jitter_method: Literal["ks_test", "jitter_dispersion"] | None = None
    """Jitter test behind ``has_jitter``; the KS fields are set for ``ks_test`` only."""
    jitter_metric: float | None = None
    """The jitter test's metric: the KS statistic, or the dispersion change."""
    revised_from: float | None = None
    """For a ``revision``: the epoch the change point had before it (``start_epoch`` is the
    new one). ``None`` for every other kind."""

    @property
    def delay(self) -> float:
        """Seconds between the event's reference time and its emission."""
        return self.emitted_at - (
            self.end_epoch if self.end_epoch is not None else self.start_epoch
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the event as a plain dictionary (JSON-serializable)."""
        return dict(self.__dict__)


@dataclass(frozen=True)
class OpenPeriodBins:
    """Closed minimum-RTT bins of the open period and of the period before it."""

    start_epoch: float
    """Start of the open period (the last emitted change point)."""
    previous: np.ndarray
    """Minimum RTT per closed bin of the previous period (ms)."""
    current: np.ndarray
    """Minimum RTT per closed bin of the open period so far, oldest first (ms)."""


def verdict_event(
    verdict: PeriodVerdict,
    stage: Literal["provisional", "final"],
    emitted_at: float,
    start_epoch: float,
    end_epoch: float | None,
) -> StreamingEvent:
    """Wrap a ``PeriodVerdict`` as a verdict event."""
    return StreamingEvent(
        kind="verdict",
        emitted_at=emitted_at,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        stage=stage,
        is_congested=verdict.is_congested,
        confidence=verdict.confidence,
        has_jump=verdict.has_jump,
        jump_magnitude=verdict.jump_magnitude,
        has_jitter=verdict.has_jitter,
        ks_statistic=verdict.ks_statistic,
        p_value=verdict.p_value,
        n_prev=verdict.n_prev,
        n_curr=verdict.n_curr,
        jitter_method=verdict.jitter_method,
        jitter_metric=verdict.jitter_metric,
    )


class OnlineJitterbug:
    """
    Streaming congestion inference: feed RTT samples, get events.

    Samples must arrive in non-decreasing epoch order; a sample earlier than the last one
    accepted is dropped (logged at DEBUG), whatever bin it falls in. Bins are indexed by
    the samples that arrive, so a gap in the stream does not produce empty bins: the
    detector sees the bins before and after a gap as consecutive, as the offline pipeline
    does after ``dropna`` in ``RTTDataset.compute_minimum_intervals``.

    Parameters
    ----------
    config : JitterbugConfig, optional
        Full configuration; ``config.streaming`` holds the online-specific settings.
    """

    def __init__(self, config: JitterbugConfig | None = None) -> None:
        self.config = config or JitterbugConfig()
        self.streaming = self.config.streaming
        self._jitter_analyzer = JitterAnalyzer(self.config.jitter_analysis)
        try:
            from bayesian_changepoint_detection.hazard_functions import constant_hazard
            from bayesian_changepoint_detection.online_likelihoods import StudentT
            from bayesian_changepoint_detection.streaming import OnlineChangepointDetector
        except ImportError as e:  # pragma: no cover - depends on the extra
            raise ImportError(
                "The bcp extra is required for online detection: "
                "uv sync --extra bcp / pip install 'jitterbug-inference[bcp]'"
            ) from e
        self._constant_hazard = constant_hazard
        self._StudentT = StudentT
        self._OnlineDetector = OnlineChangepointDetector
        self._backend_arguments = bcp_backend_arguments(
            self.config.change_point_detection.bcp_backend, OnlineChangepointDetector
        )
        self._detector: Any = None

        self._interval_s = self.config.data_processing.minimum_interval_minutes * 60
        self._min_sep_bins = max(1, math.ceil(self.streaming.min_time_elapsed / self._interval_s))
        if self.streaming.revise_change_points and self.streaming.decision != "map":
            logger.warning(
                "streaming.revise_change_points only applies to the map decision rule; "
                "ignored with decision=%s",
                self.streaming.decision,
            )

        # Current (open) minimum-RTT bin.
        self._bin_id: int | None = None
        self._bin_min_rtt = math.inf
        self._bin_min_epoch = math.inf
        # Closed bins and raw samples since the start of the previous period.
        self._bin_epochs: list[float] = []
        self._bin_values: list[float] = []
        self._raw_epochs: list[float] = []
        self._raw_rtts: list[float] = []
        self._pruned_bins = 0  # bins dropped from the front, to keep indices global
        self._t = 0  # bins fed to the detector
        # The detector runs on (x - center) / scale; both are fixed once known.
        self._warmed_up = False
        self._center = 0.0
        self._scale = 1.0
        self._map_start = 0  # last MAP-implied segment start (map rule)

        self.change_points: list[float] = []
        self._cp_bin_index: list[int] = []
        self._congestion_state = False
        self._awaiting_provisional = False
        self.events: list[StreamingEvent] = []

    # ------------------------------------------------------------------ stream input
    def push(self, epoch: float, rtt: float) -> list[StreamingEvent]:
        """
        Consume one RTT sample and return the events it triggered.

        Parameters
        ----------
        epoch : float
            Unix timestamp of the sample, seconds.
        rtt : float
            Round-trip time in milliseconds.
        """
        events: list[StreamingEvent] = []
        if not (rtt > 0) or not math.isfinite(rtt):
            return events
        if self._raw_epochs and epoch < self._raw_epochs[-1]:
            logger.debug("Out-of-order sample at %s dropped", epoch)
            return events
        bin_id = int(epoch // self._interval_s)
        if self._bin_id is None:
            self._bin_id = bin_id
        elif bin_id > self._bin_id:
            events.extend(self._close_bin(closing_epoch=epoch))
            self._bin_id = bin_id

        if rtt < self._bin_min_rtt:
            self._bin_min_rtt = rtt
        if epoch < self._bin_min_epoch:
            self._bin_min_epoch = epoch
        self._raw_epochs.append(epoch)
        self._raw_rtts.append(rtt)

        if self._awaiting_provisional and self._provisional_ready():
            events.append(self._verdict("provisional", emitted_at=epoch, end_epoch=None))
            self._awaiting_provisional = False

        self.events.extend(events)
        return events

    def flush(self) -> list[StreamingEvent]:
        """Close the open bin at the end of a finite stream."""
        if self._bin_id is None or not math.isfinite(self._bin_min_rtt):
            return []
        events = self._close_bin(closing_epoch=self._raw_epochs[-1], final=True)
        self._bin_id = None
        self.events.extend(events)
        return events

    # ------------------------------------------------------------------ bins and detector
    def _close_bin(self, closing_epoch: float, final: bool = False) -> list[StreamingEvent]:
        """
        Close the open bin and run the detector on every bin it has not seen.

        With ``streaming.standardize`` the first ``standardize_warmup_bins`` bins wait in
        the buffer: the detector's input is ``(x - center) / scale`` and both numbers come
        from those bins. ``final`` (the end of a finite stream) ends the warm-up early.
        """
        events: list[StreamingEvent] = []
        self._bin_epochs.append(self._bin_min_epoch)
        self._bin_values.append(self._bin_min_rtt)
        self._bin_min_rtt = math.inf
        self._bin_min_epoch = math.inf

        if self._t == 0 and len(self._bin_values) == 1:
            # The stream start opens the baseline period, as the offline detector's
            # change point at index 0 does; the first real change point closes it.
            events.extend(self._accept_change_point(0, None, emitted_at=closing_epoch))
        if not self._warmed_up and self.streaming.standardize:
            if not final and len(self._bin_values) < self.streaming.standardize_warmup_bins:
                return events  # the bin waits in the buffer
            self._center, self._scale = robust_location_scale(np.asarray(self._bin_values))
            logger.debug(
                "Online detector input standardized after %d bins: center=%.6g, scale=%.6g",
                len(self._bin_values),
                self._center,
                self._scale,
            )
        self._warmed_up = True
        # After the warm-up this feeds every buffered bin, oldest first; then one per call.
        while self._t < self._pruned_bins + len(self._bin_values):
            events.extend(self._detect(closing_epoch))
        return events

    def _detect(self, closing_epoch: float) -> list[StreamingEvent]:
        """Feed the next closed bin to the detector and apply the change point rule."""
        events: list[StreamingEvent] = []
        value = (self._bin_values[self._t - self._pruned_bins] - self._center) / self._scale
        if self._detector is None:
            mu = value
            if self.streaming.prior_mu is not None:
                mu = (self.streaming.prior_mu - self._center) / self._scale
            self._detector = self._OnlineDetector(
                partial(self._constant_hazard, self.streaming.hazard_lambda),
                self._StudentT(
                    alpha=self.streaming.prior_alpha,
                    beta=self.streaming.prior_beta,
                    kappa=self.streaming.prior_kappa,
                    mu=mu,
                    device=self.config.change_point_detection.bcp_device,
                ),
                max_run_length=self.streaming.max_run_length,
                device=self.config.change_point_detection.bcp_device,
                **self._backend_arguments,
            )
        posterior = self._detector.update(value)
        self._t += 1
        if self._t == 1:
            return events

        candidate: tuple[int, float] | None = None  # (global bin index, probability)
        if self.streaming.decision == "lag":
            lag = self.streaming.lag
            if self._t > lag:
                p = float(self._detector.changepoint_probability(lag))
                if p > self.streaming.threshold:
                    candidate = (self._t - lag, p)
        elif self.streaming.decision == "window":
            lag = self.streaming.lag
            if self._t > lag:
                head = posterior[: lag + 1].detach().cpu().numpy()
                head[0] = 0.0  # run length 0 is the hazard, not evidence
                if head.sum() > self.streaming.threshold:
                    r = int(head.argmax())
                    candidate = (self._t - r, float(head.sum()))
        else:
            # Run length 0 means "a change at this very observation"; under a constant
            # hazard its mass is the hazard rate, not evidence, so the MAP is taken over
            # run lengths >= 1 (it is also one past the last bin we hold).
            r = int(posterior[1:].argmax()) + 1
            start = self._t - r
            if start > self._map_start:
                self._map_start = start
                candidate = (start, float(posterior[r]))

        if candidate is not None:
            idx, prob = candidate
            last = self._cp_bin_index[-1] if self._cp_bin_index else -self._min_sep_bins
            # Index is the first bin of the new segment; the detector counts from 1.
            if idx - last >= self._min_sep_bins:
                events.extend(self._accept_change_point(idx, prob, emitted_at=closing_epoch))
            elif self._revisable(idx):
                events.extend(self._revise_change_point(idx, prob, emitted_at=closing_epoch))
        return events

    def _revisable(self, bin_index: int) -> bool:
        """Whether a MAP refinement at ``bin_index`` revises the last change point."""
        return (
            self.streaming.revise_change_points
            and self.streaming.decision == "map"
            and len(self._cp_bin_index) >= 2  # never the stream start
            and bin_index > self._cp_bin_index[-1]
        )

    def _revise_change_point(
        self, bin_index: int, prob: float | None, emitted_at: float
    ) -> list[StreamingEvent]:
        """Move the last change point to ``bin_index`` and report it as a revision."""
        old_epoch = self.change_points[-1]
        new_epoch = self._bin_epochs[bin_index - self._pruned_bins]
        self.change_points[-1] = new_epoch
        self._cp_bin_index[-1] = bin_index
        # The open period now starts later: its provisional verdict is judged again.
        self._awaiting_provisional = True
        return [
            StreamingEvent(
                kind="revision",
                emitted_at=emitted_at,
                start_epoch=new_epoch,
                detector_probability=prob,
                revised_from=old_epoch,
            )
        ]

    def _accept_change_point(
        self, bin_index: int, prob: float | None, emitted_at: float
    ) -> list[StreamingEvent]:
        events: list[StreamingEvent] = []
        cp_epoch = self._bin_epochs[bin_index - self._pruned_bins]
        events.append(
            StreamingEvent(
                kind="change_point",
                emitted_at=emitted_at,
                start_epoch=cp_epoch,
                detector_probability=prob,
            )
        )
        # The period that this change point closes gets its final verdict first.
        if len(self.change_points) >= 2:
            events.append(self._verdict("final", emitted_at=emitted_at, end_epoch=cp_epoch))
        self.change_points.append(cp_epoch)
        self._cp_bin_index.append(bin_index)
        self._awaiting_provisional = len(self.change_points) >= 2
        self._prune()
        return events

    def _prune(self) -> None:
        """Drop samples and bins before the start of the previous period."""
        if len(self.change_points) < 2:
            return
        keep_from = self.change_points[-2]
        n_raw = int(np.searchsorted(np.asarray(self._raw_epochs), keep_from, side="left"))
        # Keep one extra raw sample so the first jitter value of the period exists.
        n_raw = max(0, n_raw - 1)
        del self._raw_epochs[:n_raw]
        del self._raw_rtts[:n_raw]
        n_bins = int(np.searchsorted(np.asarray(self._bin_epochs), keep_from, side="left"))
        # The causal dispersion filters look back this many bins before the period.
        n_bins = max(0, n_bins - self._jitter_analyzer.causal_dispersion_lag - 1)
        del self._bin_epochs[:n_bins]
        del self._bin_values[:n_bins]
        self._pruned_bins += n_bins

    def open_period_bins(self) -> OpenPeriodBins | None:
        """
        Closed bins of the open period and of the previous one.

        Read-only; used by ``StateChangeTracker`` for its early latency-jump estimate.

        Returns
        -------
        OpenPeriodBins or None
            ``None`` until two change points (the stream start and one more) exist.
        """
        if len(self.change_points) < 2:
            return None
        prev_start, cur_start = self.change_points[-2], self.change_points[-1]
        epochs = np.asarray(self._bin_epochs)
        values = np.asarray(self._bin_values)
        return OpenPeriodBins(
            start_epoch=cur_start,
            previous=values[(epochs >= prev_start) & (epochs < cur_start)],
            current=values[epochs >= cur_start],
        )

    # ------------------------------------------------------------------ verdicts
    def _jitter(self) -> tuple[np.ndarray, np.ndarray]:
        epochs = np.asarray(self._raw_epochs)
        rtts = np.asarray(self._raw_rtts)
        if len(epochs) < 2:
            return np.empty(0), np.empty(0)
        return epochs[1:], np.diff(rtts)

    def _open_period_jitter_count(self) -> int:
        if not self.change_points:
            return 0
        jitter_epochs, _ = self._jitter()
        return int(np.count_nonzero(jitter_epochs >= self.change_points[-1]))

    def _dispersion(self, include_open_bin: bool) -> tuple[np.ndarray, np.ndarray]:
        """Causal jitter dispersion over the kept bins (plus the open bin's minimum so far)."""
        epochs = np.asarray(self._bin_epochs)
        values = np.asarray(self._bin_values)
        if include_open_bin and math.isfinite(self._bin_min_rtt):
            epochs = np.append(epochs, self._bin_min_epoch)
            values = np.append(values, self._bin_min_rtt)
        return self._jitter_analyzer.compute_causal_jitter_dispersion(epochs, values)

    def _provisional_ready(self) -> bool:
        """Enough of the open period to judge it: jitter samples, and dispersion values."""
        if self._open_period_jitter_count() < self.streaming.min_period_samples:
            return False
        if self.config.jitter_analysis.method == "ks_test":
            return True
        epochs, _ = self._dispersion(include_open_bin=True)
        in_period = np.count_nonzero(epochs >= self.change_points[-1])
        return bool(in_period >= self._provisional_dispersion_values())

    def _provisional_dispersion_values(self) -> int:
        """Dispersion values the open period needs before a provisional verdict."""
        analyzer = self._jitter_analyzer
        return analyzer.causal_dispersion_delay + analyzer.config.moving_average_order

    def _verdict(
        self, stage: Literal["provisional", "final"], emitted_at: float, end_epoch: float | None
    ) -> StreamingEvent:
        prev_start, cur_start = self.change_points[-2], self.change_points[-1]
        end = end_epoch if end_epoch is not None else emitted_at

        bin_epochs = np.asarray(self._bin_epochs)
        bin_values = np.asarray(self._bin_values)
        prev_bins = bin_values[(bin_epochs >= prev_start) & (bin_epochs < cur_start)]
        cur_bins = bin_values[(bin_epochs >= cur_start) & (bin_epochs <= end)]
        if stage == "provisional" and math.isfinite(self._bin_min_rtt):
            cur_bins = np.append(cur_bins, self._bin_min_rtt)  # the open bin counts too

        if self.config.jitter_analysis.method == "ks_test":
            jitter_epochs, jitter_values = self._jitter()
        else:
            jitter_epochs, jitter_values = self._dispersion(include_open_bin=stage == "provisional")
        prev_jitter = jitter_values[(jitter_epochs >= prev_start) & (jitter_epochs < cur_start)]
        cur_jitter = jitter_values[(jitter_epochs >= cur_start) & (jitter_epochs <= end)]

        verdict = two_period_verdict(
            prev_bins, cur_bins, prev_jitter, cur_jitter, self._congestion_state, self.config
        )
        if stage == "final":
            self._congestion_state = verdict.is_congested
        return verdict_event(verdict, stage, emitted_at, cur_start, end_epoch)
