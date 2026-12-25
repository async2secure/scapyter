"""Univariate second-order CPA: correlates the leakage model with (x - mean)^2.

On a masked implementation the mean of a sample does not depend on the key, but
its spread does when both shares (v ^ m and m) are handled at the same time.
Shares handled at different times need a bivariate attack instead: they leave
nothing to find at any single sample.

For shares that leak their Hamming weight the correct key has a *negative*
correlation, so rank by the absolute value, as ``key_ranking`` does.
"""

from typing import Optional

import numpy as np

from scapyter.domain.analysis.correlation.correlation import Correlation
from scapyter.domain.analysis.correlation.cpa import CONSTANT_LEAKAGE_TOLERANCE
from scapyter.domain.analysis.correlation.value_objects.trace_statistics import (
    TraceStatistics,
)
from scapyter.domain.value_object import TraceAndModeledLeakage

# (x - mean)^2 varying less than this, relative to its mean square, is constant
CONSTANT_SQUARE_TOLERANCE = 1e-12
# a sample's variance below this fraction of its squared offset is rounding error
CONSTANT_SAMPLE_TOLERANCE = 1e-24


class SecondOrderCpaCorrelation(Correlation):
    """Reads the traces once: the exact mean is only known at the end, so sums of
    y and y^2 are kept for y = x - shift, with the first batch's mean as the
    shift, and re-centred on the mean in ``compute``."""

    def __init__(self) -> None:
        self._shift: Optional[np.ndarray] = None
        self._m: Optional[np.ndarray] = None  # sum of m, per guess
        self._m2: Optional[np.ndarray] = None
        self._ym: Optional[np.ndarray] = None  # sum of m * y, (guesses, samples)
        self._y2m: Optional[np.ndarray] = None  # sum of m * y^2
        self._powers: Optional[np.ndarray] = None  # sums of y, y^2, y^3, y^4

    def update(self, batch: TraceAndModeledLeakage) -> None:
        if self._shift is None:
            shape = (batch.guess_count, batch.sample_count)
            self._shift = batch.traces.mean(axis=0, dtype=np.float64)
            self._m, self._m2 = np.zeros(shape[0]), np.zeros(shape[0])
            self._ym, self._y2m = np.zeros(shape), np.zeros(shape)
            self._powers = np.zeros((4, shape[1]))

        m = batch.modeled_leakage
        self._m += m.sum(axis=0)
        self._m2 += (m * m).sum(axis=0)

        y = batch.traces.astype(np.float64) - self._shift
        y2 = y * y
        self._ym += m.T @ y
        self._y2m += m.T @ y2
        self._powers += [
            y.sum(axis=0),
            y2.sum(axis=0),
            np.einsum("ij,ij->j", y, y2),
            np.einsum("ij,ij->j", y2, y2),
        ]

    def compute(self, trace_statistics: TraceStatistics) -> np.ndarray:
        n = trace_statistics.processed_traces
        d, s2, s3, s4 = self._powers / n  # d = mean - shift
        variance = s2 - d**2
        fourth = s4 - 4 * d * s3 + 6 * d**2 * s2 - 3 * d**4
        square_variance = fourth - variance**2  # variance of (x - mean)^2

        # covariance of m and (y - d)^2 = y^2 - 2 d y + d^2
        m_mean = self._m / n
        corr = self._y2m / n
        corr -= self._ym * (2 * d / n)
        corr -= np.outer(m_mean, variance - d**2)

        m_mean_square = self._m2 / n
        m_variance = m_mean_square - m_mean**2
        # nothing to correlate with: 0 instead of amplified rounding errors
        constant_guess = m_variance <= CONSTANT_LEAKAGE_TOLERANCE * m_mean_square
        constant_sample = (square_variance <= CONSTANT_SQUARE_TOLERANCE * fourth) | (
            variance <= CONSTANT_SAMPLE_TOLERANCE * self._shift**2
        )
        m_variance[constant_guess] = 1.0
        square_variance[constant_sample] = 1.0
        corr /= np.sqrt(m_variance)[:, None]
        corr /= np.sqrt(square_variance)
        corr[constant_guess] = 0.0
        corr[:, constant_sample] = 0.0
        return corr
