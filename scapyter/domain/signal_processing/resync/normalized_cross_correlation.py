from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from scapyter.domain.signal_processing.resync.shift import shift_trace, shifted_window
from scapyter.domain.signal_processing.trace_processor import TraceProcessor
from scapyter.domain.value_object import Batch, Range

PAD_MODES = ("edge", "zero")


@dataclass(frozen=True)
class Matches:
    """Each trace's best match, and its runner-up: the best position outside
    the best peak itself (more than ``peak_halfwidth`` samples away). A
    runner-up nearly as good as the best means the window also fits
    elsewhere, e.g. one clock period away, so the shift may be wrong."""

    shifts: np.ndarray  # int64, or float64 with subsample
    scores: np.ndarray
    runner_up_shifts: np.ndarray  # int64; meaningless where the score is nan
    runner_up_scores: np.ndarray  # nan where the search has no room outside the peak

    @classmethod
    def concat(cls, parts: "list[Matches]") -> "Matches":
        """The matches of several batches, in order."""
        return cls(
            *(np.concatenate([getattr(p, name) for p in parts]) for name in (
                "shifts", "scores", "runner_up_shifts", "runner_up_scores",
            ))
        )

    @property
    def runner_up_ratio(self) -> np.ndarray:
        """Runner-up score / best score per trace (nan: no runner-up, or a
        best score at or below 0, where the ratio means nothing)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = self.runner_up_scores / self.scores
        return np.where(self.scores > 0, ratio, np.nan)

    def keep(
        self, min_score: float | None = None, max_runner_up: float | None = None
    ) -> np.ndarray:
        """Traces to keep: best score at least ``min_score``, and runner-up
        below ``max_runner_up`` times the best (an uncertain match is
        dropped). None skips a test; a trace with no runner-up is kept."""
        keep = np.ones(len(self.scores), bool)
        if min_score is not None:
            keep &= self.scores >= min_score
        if max_runner_up is not None:
            with np.errstate(invalid="ignore"):
                keep &= ~(self.runner_up_ratio >= max_runner_up)
        return keep


class NCCResyncProcessor(TraceProcessor):
    """Align traces to a reference window by normalized cross-correlation.

    The window ``reference_range`` of ``reference_trace`` is searched for in
    ``search_range`` of every trace. The position with the highest
    normalized cross-correlation (Pearson correlation, -1..1) is taken as the
    match, and the whole trace is shifted so that the match lands on the
    reference window. Samples shifted in at the ends are filled with the
    edge value (``pad_mode="edge"``) or zero.

    The search is done for a whole batch at once with FFTs, so it is cheap
    even for wide search ranges.

    With ``subsample=True`` the peak is located between samples by fitting
    a parabola through the best position and its neighbours, and shifts are
    fractional (traces are then interpolated when shifted).
    """

    def __init__(
        self,
        reference_trace: np.ndarray,
        reference_range: Range,
        search_range: Range,
        pad_mode: str = "edge",
        reference_is_window: bool = False,
        subsample: bool = False,
    ):
        """``reference_trace`` is a whole trace, or with
        ``reference_is_window=True`` just its ``reference_range`` samples
        (so long records need not be read in full)."""
        if pad_mode not in PAD_MODES:
            raise ValueError(f"pad_mode must be one of {PAD_MODES}, got {pad_mode!r}")
        if reference_range.count < 2:
            raise ValueError("the reference window needs at least 2 samples")
        if not (
            search_range.start <= reference_range.start
            and reference_range.end <= search_range.end
        ):
            raise ValueError(
                f"search range {search_range.as_tuple} must contain the reference "
                f"window {reference_range.as_tuple}"
            )

        self.reference_range = reference_range
        self.search_range = search_range
        self.pad_mode = pad_mode
        self.subsample = subsample

        reference = np.asarray(
            reference_trace
            if reference_is_window
            else reference_trace[reference_range.start : reference_range.end],
            dtype=np.float64,
        )
        if len(reference) != reference_range.count:
            raise ValueError(
                f"reference has {len(reference)} samples, expected {reference_range.count}"
            )
        std = reference.std()
        if std == 0:
            raise ValueError("the reference window is flat; pick a window with features")
        self.reference = (reference - reference.mean()) / std
        self.window_size = len(reference)
        self.peak_halfwidth = _peak_halfwidth(self.reference)

    # -- alignment ------------------------------------------------------- #
    def align(self, traces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shift (samples) and match score (NCC, -1..1) for each trace.

        A positive shift means the feature appears later in the trace than in
        the reference, so the trace is moved left by that many samples.
        Shifts are int64, or float64 with ``subsample``.
        """
        traces = np.atleast_2d(traces)
        if self.search_range.end > traces.shape[1]:
            raise ValueError(
                f"search range {self.search_range.as_tuple} exceeds the "
                f"{traces.shape[1]} samples of the traces"
            )
        return self.align_window(traces[:, self.search_range.start : self.search_range.end])

    def align_window(self, search: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Like ``align`` for traces already cut to ``search_range``."""
        matches = self.match_window(search)
        return matches.shifts, matches.scores

    def match_window(self, search: np.ndarray) -> Matches:
        """Best match and runner-up for traces already cut to ``search_range``."""
        search = np.atleast_2d(search)
        if search.shape[1] != self.search_range.count:
            raise ValueError(
                f"expected {self.search_range.count} samples (the search range), "
                f"got {search.shape[1]}"
            )
        search = search.astype(np.float64)
        # NCC ignores offsets; removing the DC level keeps the running-sum
        # variance below accurate for traces with a large offset
        search -= search.mean(axis=1, keepdims=True)
        n = self.window_size

        # sum(ref * x) over every window position (ref is zero mean, so this
        # equals sum(ref * (x - window mean)))
        corr = fftconvolve(search, self.reference[None, ::-1], mode="valid", axes=1)

        # standard deviation of every window position
        csum = np.cumsum(np.pad(search, ((0, 0), (1, 0))), axis=1)
        csum2 = np.cumsum(np.pad(search * search, ((0, 0), (1, 0))), axis=1)
        mean = (csum[:, n:] - csum[:, :-n]) / n
        variance = (csum2[:, n:] - csum2[:, :-n]) / n - mean**2
        std = np.sqrt(np.maximum(variance, 0.0))

        # flat windows (std ~ 0 relative to the trace) can't match anything
        floor = 1e-9 * (search.std(axis=1, keepdims=True) + 1e-30)
        with np.errstate(divide="ignore", invalid="ignore"):
            ncc = np.where(std > floor, corr / (std * n), 0.0)

        best = np.argmax(ncc, axis=1)
        rows = np.arange(len(best))
        scores = ncc[rows, best]
        to_shift = self.search_range.start - self.reference_range.start
        shifts = to_shift + best

        # runner-up: the best position outside the best peak's main lobe
        positions = np.arange(ncc.shape[1])
        in_peak = np.abs(positions[None, :] - best[:, None]) <= self.peak_halfwidth
        outside = np.where(in_peak, -np.inf, ncc)
        second = np.argmax(outside, axis=1)
        runner_up_scores = outside[rows, second]
        runner_up_scores = np.where(np.isfinite(runner_up_scores), runner_up_scores, np.nan)

        if self.subsample:
            shifts = shifts + _parabolic_offset(ncc, best)
        else:
            shifts = shifts.astype(np.int64)
        return Matches(
            shifts=shifts,
            scores=scores,
            runner_up_shifts=(to_shift + second).astype(np.int64),
            runner_up_scores=runner_up_scores,
        )

    @property
    def max_shift(self) -> tuple[int, int]:
        """Most negative and most positive shift the search range allows."""
        return (
            self.search_range.start - self.reference_range.start,
            self.search_range.end - self.reference_range.end,
        )

    def shift_traces(self, traces: np.ndarray, shifts: np.ndarray) -> np.ndarray:
        return np.stack(
            [shift_trace(t, s, self.pad_mode) for t, s in zip(traces, shifts)]
        ) if len(traces) else traces.copy()

    # -- TraceProcessor -------------------------------------------------- #
    def process(self, batch: Batch) -> Batch:
        shifts, _ = self.align(batch.traces)
        return Batch(
            indices=batch.indices,
            traces=self.shift_traces(batch.traces, shifts),
            metadata=batch.metadata,
        )

    # kept for callers of the per-trace API
    def _find_best_match(self, trace: np.ndarray) -> int:
        shifts, _ = self.align(trace[None, :])
        return int(shifts[0]) + self.reference_range.start

    def _shift_trace(self, trace: np.ndarray, shift: int) -> np.ndarray:
        return shift_trace(trace, shift, self.pad_mode)


def _peak_halfwidth(reference: np.ndarray) -> int:
    """Half-width (samples) of a match peak: how far the reference must move
    against itself before its correlation falls to 0.5. Positions closer to
    the best match than this belong to the same peak, not a rival match."""
    n = len(reference)
    autocorrelation = fftconvolve(reference, reference[::-1], mode="full")[n - 1 :] / n
    below = np.flatnonzero(autocorrelation[1:] <= 0.5)
    return int(below[0]) + 1 if len(below) else n


def _parabolic_offset(scores: np.ndarray, best: np.ndarray) -> np.ndarray:
    """Offset (-0.5..0.5) of each row's true peak from ``best``, from a
    parabola through the best score and its two neighbours (0 at the edges
    of the search, or where the scores are flat)."""
    rows = np.arange(len(best))
    inside = (best > 0) & (best < scores.shape[1] - 1)
    left = scores[rows, np.maximum(best - 1, 0)]
    centre = scores[rows, best]
    right = scores[rows, np.minimum(best + 1, scores.shape[1] - 1)]
    curvature = left - 2 * centre + right
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = np.where(inside & (curvature < 0), 0.5 * (left - right) / curvature, 0.0)
    return np.clip(offset, -0.5, 0.5)


def refine_reference(
    reference: np.ndarray,
    reference_range: Range,
    search_range: Range,
    search_traces: np.ndarray,
    iterations: int = 1,
    subsample: bool = False,
    min_score: float | None = None,
    max_runner_up: float | None = None,
) -> np.ndarray:
    """A less noisy reference window: align ``search_traces`` (traces cut to
    ``search_range``) to ``reference`` (the window's samples), average their
    aligned windows, and repeat ``iterations`` times.

    A single trace's window carries that trace's noise, which limits how
    well others can match it; the mean of many aligned windows keeps only
    the shared feature. Traces matching below ``min_score``, or whose
    runner-up reaches ``max_runner_up`` times the best (likely on the wrong
    period), are left out of the mean (all are used if none pass).
    """
    search_traces = np.atleast_2d(np.asarray(search_traces, dtype=np.float64))
    reference = np.asarray(reference, dtype=np.float64)
    offset = reference_range.start - search_range.start
    width = reference_range.count
    for _ in range(iterations):
        processor = NCCResyncProcessor(
            reference, reference_range, search_range,
            reference_is_window=True, subsample=subsample,
        )
        matches = processor.match_window(search_traces)
        shifts = matches.shifts
        keep = matches.keep(min_score, max_runner_up)
        if not keep.any():
            keep[:] = True
        windows = np.empty((int(keep.sum()), width))
        for out, row, shift in zip(windows, search_traces[keep], shifts[keep]):
            shifted_window(row, 0, offset + shift, width, row.shape[0], out=out)
        reference = windows.mean(axis=0)
    return reference

