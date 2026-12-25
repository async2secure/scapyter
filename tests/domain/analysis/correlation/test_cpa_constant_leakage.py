import warnings

import numpy as np
import pytest

from scapyter.domain.analysis.correlation.cpa import CpaCorrelation
from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.value_object import TraceAndModeledLeakage


def correlate(traces, leakage, batch_size=50):
    statistics, cpa = TraceStatisticsAccumulator(), CpaCorrelation()
    for i in range(0, len(traces), batch_size):
        statistics.update(traces[i : i + batch_size])
        cpa.update(TraceAndModeledLeakage(traces[i : i + batch_size], leakage[i : i + batch_size]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division by zero either
        return cpa.compute(statistics.compute())


@pytest.mark.parametrize("constant", [0, 1, 7, 0.1, 1234.567, -0.3])
def test_constant_leakage_gives_zero_and_leaves_other_guesses_alone(constant):
    rng = np.random.default_rng(0)
    traces = rng.normal(5, 1, (730, 40)).astype(np.float32)
    varying = rng.integers(0, 9, (730, 2)).astype(np.float64)
    leakage = np.column_stack([varying[:, 0], np.full(730, constant), varying[:, 1]])

    corr = correlate(traces, leakage)

    np.testing.assert_array_equal(corr[1], 0)
    expected = np.corrcoef(np.column_stack([varying, traces]).astype(np.float64).T)[:2, 2:]
    np.testing.assert_allclose(corr[[0, 2]], expected, atol=1e-10)


def test_rarely_changing_leakage_is_not_treated_as_constant():
    rng = np.random.default_rng(1)
    traces = rng.normal(0, 1, (5000, 3))
    leakage = np.full((5000, 1), 1000.0)
    leakage[17] = 1001.0
    expected = np.corrcoef(np.column_stack([leakage, traces]).T)[:1, 1:]
    np.testing.assert_allclose(correlate(traces, leakage), expected, rtol=1e-6)
