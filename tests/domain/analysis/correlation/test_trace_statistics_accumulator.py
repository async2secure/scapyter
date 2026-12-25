import numpy as np
import pytest

from scapyter.domain.analysis.correlation.cpa import CpaCorrelation
from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.value_object import TraceAndModeledLeakage


def accumulate(traces, batch_size):
    acc = TraceStatisticsAccumulator()
    for start in range(0, len(traces), batch_size):
        acc.update(traces[start : start + batch_size])
    return acc.compute()


@pytest.fixture
def traces():
    return np.random.default_rng(0).normal(3.0, 2.0, size=(257, 6))


@pytest.mark.parametrize("batch_size", [1, 7, 64, 257])
def test_matches_numpy_for_any_batch_size(traces, batch_size):
    stats = accumulate(traces, batch_size)
    assert stats.processed_traces == len(traces)
    np.testing.assert_allclose(stats.mean, traces.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(stats.variance, traces.var(axis=0), rtol=1e-10)


def test_large_offset_does_not_lose_precision():
    rng = np.random.default_rng(1)
    traces = 1e4 + rng.normal(0.0, 1e-3, size=(1000, 4))

    stats = accumulate(traces, batch_size=100)

    np.testing.assert_allclose(stats.variance, traces.var(axis=0), rtol=1e-6)


def test_integer_traces_do_not_overflow():
    traces = np.full((300, 3), 30000, dtype=np.int16)
    traces[::2] = -30000

    stats = accumulate(traces, batch_size=50)

    np.testing.assert_allclose(stats.mean, traces.astype(np.float64).mean(axis=0))
    np.testing.assert_allclose(stats.variance, traces.astype(np.float64).var(axis=0))


def test_constant_samples_have_zero_variance():
    traces = np.full((50, 3), 1e6)
    stats = accumulate(traces, batch_size=8)
    np.testing.assert_array_equal(stats.variance, 0.0)
    assert np.all(stats.variance >= 0)


def test_cpa_with_large_offset_matches_numpy_corrcoef():
    rng = np.random.default_rng(2)
    n, samples, guesses = 2000, 5, 3
    model = rng.integers(0, 9, size=(n, guesses)).astype(np.float64)
    traces = 1e4 + 1e-3 * (model[:, :1] + rng.normal(0, 1, size=(n, samples)))

    acc = TraceStatisticsAccumulator()
    cpa = CpaCorrelation()
    for start in range(0, n, 250):
        sl = slice(start, start + 250)
        acc.update(traces[sl])
        cpa.update(TraceAndModeledLeakage(traces=traces[sl], modeled_leakage=model[sl]))
    corr = cpa.compute(acc.compute())

    expected = np.array(
        [[np.corrcoef(model[:, g], traces[:, s])[0, 1] for s in range(samples)] for g in range(guesses)]
    )
    np.testing.assert_allclose(corr, expected, atol=1e-6)
