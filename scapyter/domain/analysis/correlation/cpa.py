from typing import Optional
import numpy as np

from scapyter.domain.analysis.correlation.correlation import Correlation
from scapyter.domain.analysis.correlation.value_objects.trace_statistics import (
    TraceStatistics,
)
from scapyter.domain.value_object import TraceAndModeledLeakage


# A leakage variance below this fraction of its mean square is rounding error
CONSTANT_LEAKAGE_TOLERANCE = 1e-13


class CpaCorrelation(Correlation):

    def __init__(self) -> None:
        self._accM: Optional[np.ndarray] = None
        self._accM2: Optional[np.ndarray] = None
        self._accXM: Optional[np.ndarray] = None
        # Per-sample shift subtracted from traces before accumulating m^T x,
        # so that a large DC offset does not cancel catastrophically in the
        # covariance term. Taken from the first batch's mean.
        self._shift: Optional[np.ndarray] = None

    def _initialize_buffers(self, guess_count: int, sample_count: int) -> None:
        self._accM = np.zeros(guess_count, dtype=np.float64)
        self._accM2 = np.zeros(guess_count, dtype=np.float64)
        self._accXM = np.zeros((guess_count, sample_count), dtype=np.float64)

    def update(self, batch: TraceAndModeledLeakage) -> None:
        if self._accXM is None:
            self._initialize_buffers(batch.guess_count, batch.sample_count)
            self._shift = batch.traces.mean(axis=0, dtype=np.float64)

        m = batch.modeled_leakage

        # accumulators
        self._accM += m.sum(axis=0)
        self._accM2 += (m * m).sum(axis=0)

        # dot product (keep as float64 input assumed upstream)
        self._accXM += m.T @ (batch.traces.astype(np.float64) - self._shift)

    def compute(self, trace_statistics: TraceStatistics) -> np.ndarray:
        mean = trace_statistics.mean
        variance = trace_statistics.variance
        n = trace_statistics.processed_traces

        numerator = (self._accXM / n) - np.outer(self._accM / n, mean - self._shift)
        mean_square = self._accM2 / n
        denominator_inner = mean_square - (self._accM / n) ** 2
        # A guess whose leakage never changes has no correlation. Its covariance
        # is only rounding noise, which must not be divided by (almost) zero.
        constant = denominator_inner <= CONSTANT_LEAKAGE_TOLERANCE * mean_square
        denominator_inner[constant] = 1.0
        numerator[constant] = 0.0
        denominator = np.sqrt(np.outer(denominator_inner, variance))

        # Handling divide-by-zero
        mask = variance == 0.0
        numerator[:, mask] = 0.0
        denominator[:, mask] = 1.0

        return np.nan_to_num(numerator / denominator)
