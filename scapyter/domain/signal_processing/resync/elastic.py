"""Elastic alignment with dynamic time warping (DTW).

Cross-correlation moves a whole trace by one amount. When the misalignment
changes along the trace (an unstable clock, random delays inserted by a
countermeasure), different parts need different shifts. DTW finds, for every
sample of a reference, the samples of a trace that match it: a monotone
*warp path*. Each reference position then takes the mean of its matched
trace samples, so the output has the reference's length and timing
(Van Woudenberg, Witteman, Bakker, "Improving differential power analysis
by elastic alignment", CT-RSA 2011).

The path is searched within ``band`` samples of the diagonal (Sakoe-Chiba
band): the most any point may move. This bounds the cost to
``n * (2 * band + 1)`` cells per trace and stops absurd warps. Remove large
global shifts first (cross-correlation resync), so the band only has to
cover the local drift.

Paths are found on *prepared* copies of the traces: optionally smoothed
(moving average), then standardised to zero mean and unit variance, so
gain and offset differences don't drive the warping. The warp is applied to
the original samples.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@dataclass(frozen=True)
class ElasticResult:
    warped: np.ndarray  # (traces, samples) aligned to the reference
    cost: np.ndarray  # mean squared difference along the path (prepared units)
    deviation: np.ndarray  # mean |trace sample - reference sample| along the path
    max_deviation: np.ndarray  # largest |trace sample - reference sample|

    def at_band(self, band: int) -> np.ndarray:
        """Traces whose path touches the edge of the band: they may need more."""
        return self.max_deviation >= band


def prepare(traces: np.ndarray, smooth: int = 0) -> np.ndarray:
    """Moving average over ``smooth`` samples (0/1: none), then each row
    standardised. Flat rows become zeros."""
    x = np.atleast_2d(np.asarray(traces, dtype=np.float64))
    if smooth and smooth > 1:
        width = min(int(smooth), x.shape[1])
        left = (width - 1) // 2
        padded = np.pad(x, ((0, 0), (left, width - 1 - left)), mode="edge")
        csum = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
        x = (csum[:, width:] - csum[:, :-width]) / width
    x = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.divide(x, std, out=np.zeros_like(x), where=std > 0)


@njit(cache=True)
def _warp_one(a, b, original, band, penalty, out):
    """DTW of ``b`` onto ``a`` (same length) within ``band`` of the
    diagonal; writes the warped ``original`` into ``out``. Returns (mean
    cost, mean deviation, max deviation) along the path."""
    n = a.shape[0]
    width = 2 * band + 1
    steps = np.empty((n, width), np.int8)  # 0 diagonal, 1 from (i-1, j), 2 from (i, j-1)
    prev = np.full(n, np.inf)
    curr = np.full(n, np.inf)
    for i in range(n):
        lo = max(0, i - band)
        hi = min(n, i + band + 1)
        for j in range(lo, hi):
            d = a[i] - b[j]
            c = d * d
            if i == 0 and j == 0:
                curr[j] = c
                steps[i, j - i + band] = 0
                continue
            best = np.inf
            step = 0
            if i > 0 and j > 0 and prev[j - 1] < best:
                best = prev[j - 1]
                step = 0
            if i > 0 and prev[j] + penalty < best:
                best = prev[j] + penalty
                step = 1
            if j > 0 and curr[j - 1] + penalty < best:
                best = curr[j - 1] + penalty
                step = 2
            curr[j] = best + c
            steps[i, j - i + band] = step
        if i > 0:  # clear row i-1 so the array can hold row i+1
            for j in range(max(0, i - 1 - band), min(n, i + band)):
                prev[j] = np.inf
        prev, curr = curr, prev
    total = prev[n - 1]

    sums = np.zeros(n)
    counts = np.zeros(n)
    i = n - 1
    j = n - 1
    length = 0
    deviation = 0.0
    max_deviation = 0
    while True:
        sums[i] += original[j]
        counts[i] += 1
        shift = abs(j - i)
        deviation += shift
        if shift > max_deviation:
            max_deviation = shift
        length += 1
        if i == 0 and j == 0:
            break
        step = steps[i, j - i + band]
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    for k in range(n):
        out[k] = sums[k] / counts[k]
    return total / length, deviation / length, max_deviation


@njit(parallel=True, cache=True)
def _warp_batch(reference, prepared, original, band, penalty, out, cost, deviation, max_deviation):
    for k in prange(prepared.shape[0]):
        c, d, m = _warp_one(reference, prepared[k], original[k], band, penalty, out[k])
        cost[k] = c
        deviation[k] = d
        max_deviation[k] = m


class ElasticAligner:
    """Warps traces onto a reference window of the same length.

    reference: the reference samples (e.g. one trace over the region to
        align, or a refined mean, see ``refine_elastic_reference``).
    band: the most samples any point may move (Sakoe-Chiba band).
    smooth: moving-average width used only to find the paths (0: none);
        a few samples keeps noise from pulling the path around.
    penalty: extra cost of every non-diagonal step, in standardised squared
        units (0: plain DTW). A little (0.1-1) discourages warping noise
        and keeps the path diagonal where traces already agree.
    """

    def __init__(self, reference: np.ndarray, band: int, smooth: int = 0, penalty: float = 0.0):
        reference = np.asarray(reference, dtype=np.float64).ravel()
        if len(reference) < 2:
            raise ValueError("the reference needs at least 2 samples")
        if not 1 <= band < len(reference):
            raise ValueError(f"band must be between 1 and {len(reference) - 1} samples")
        if smooth < 0:
            raise ValueError("smooth must not be negative")
        if penalty < 0:
            raise ValueError("penalty must not be negative")
        if np.ptp(reference) == 0:
            raise ValueError("the reference is flat; pick a region with features")
        self.reference = reference
        self.band = int(band)
        self.smooth = int(smooth)
        self.penalty = float(penalty)
        self._prepared_reference = prepare(reference, self.smooth)[0]

    @property
    def sample_count(self) -> int:
        return len(self.reference)

    def align(self, traces: np.ndarray) -> ElasticResult:
        traces = np.atleast_2d(np.asarray(traces))
        if traces.shape[1] != self.sample_count:
            raise ValueError(
                f"traces have {traces.shape[1]} samples, the reference {self.sample_count}"
            )
        original = np.ascontiguousarray(traces, dtype=np.float64)
        prepared = np.ascontiguousarray(prepare(original, self.smooth))
        count = len(traces)
        out = np.empty_like(original)
        cost = np.empty(count)
        deviation = np.empty(count)
        max_deviation = np.empty(count, np.int64)
        if count:
            _warp_batch(
                self._prepared_reference, prepared, original, self.band, self.penalty,
                out, cost, deviation, max_deviation,
            )
        return ElasticResult(out, cost, deviation, max_deviation)


def refine_elastic_reference(
    reference: np.ndarray,
    traces: np.ndarray,
    band: int,
    smooth: int = 0,
    penalty: float = 0.0,
    iterations: int = 1,
) -> np.ndarray:
    """Replace ``reference`` by the mean of ``traces`` warped onto it, and
    repeat: the average keeps the shared structure without one trace's
    noise, so the paths found against it are more reliable."""
    reference = np.asarray(reference, dtype=np.float64)
    for _ in range(iterations):
        aligner = ElasticAligner(reference, band, smooth, penalty)
        reference = aligner.align(traces).warped.mean(axis=0)
    return reference
