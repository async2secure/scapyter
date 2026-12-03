import numpy as np
from scipy.signal import fftconvolve

from scapyter.domain.signal_processing.trace_processor import TraceProcessor
from scapyter.domain.value_object import Batch, Range

PAD_MODES = ("edge", "zero")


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
    """

    def __init__(
        self,
        reference_trace: np.ndarray,
        reference_range: Range,
        search_range: Range,
        pad_mode: str = "edge",
        reference_is_window: bool = False,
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

    # -- alignment ------------------------------------------------------- #
    def align(self, traces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Shift (samples) and match score (NCC, -1..1) for each trace.

        A positive shift means the feature appears later in the trace than in
        the reference, so the trace is moved left by that many samples.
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
        scores = ncc[np.arange(len(best)), best]
        shifts = self.search_range.start + best - self.reference_range.start
        return shifts.astype(np.int64), scores

    @property
    def max_shift(self) -> tuple[int, int]:
        """Most negative and most positive shift the search range allows."""
        return (
            self.search_range.start - self.reference_range.start,
            self.search_range.end - self.reference_range.end,
        )

    def shift_traces(self, traces: np.ndarray, shifts: np.ndarray) -> np.ndarray:
        return np.stack(
            [shift_trace(t, int(s), self.pad_mode) for t, s in zip(traces, shifts)]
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


def shift_trace(trace: np.ndarray, shift: int, pad_mode: str = "edge") -> np.ndarray:
    """Move ``trace`` left by ``shift`` samples (right if negative), no wraparound."""
    out = np.empty_like(trace)
    n = len(trace)
    if shift == 0:
        out[:] = trace
        return out
    if abs(shift) >= n:
        out[:] = (trace[-1] if shift > 0 else trace[0]) if pad_mode == "edge" else 0
        return out
    if shift > 0:
        out[:-shift] = trace[shift:]
        out[-shift:] = trace[-1] if pad_mode == "edge" else 0
    else:
        shift = -shift
        out[shift:] = trace[:-shift]
        out[:shift] = trace[0] if pad_mode == "edge" else 0
    return out
