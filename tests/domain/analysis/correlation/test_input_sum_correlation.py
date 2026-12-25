"""ChosenRegisterAttack / InputSumCorrelation against one plain CPA per model."""

import numpy as np
import pytest

from scapyter.application.analysis.correlation.chosen_analysis.chosen_analysis_service import (
    ChosenRegisterAttack,
)
from scapyter.application.analysis.models.attack_group import AttackGroup
from scapyter.application.chosen_modes import CHOSEN_MODES
from scapyter.domain.analysis.correlation.cpa import CpaCorrelation
from scapyter.domain.analysis.correlation.input_sum_correlation import InputSumCorrelation
from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.value_object import (
    Batch,
    KeyByteGuesses,
    Range,
    RangeParameters,
    TraceAndModeledLeakage,
)

ROUND_KEY = bytes(range(16))


class Reader:
    def __init__(self, traces, known):
        self.traces, self.known = traces, known

    def get_batch(self, trace_range, sample_range=None):
        rows = slice(trace_range.start, trace_range.end)
        columns = slice(sample_range.start, sample_range.end)
        return Batch(
            indices=range(trace_range.start, trace_range.end),
            traces=self.traces[rows, columns],
            metadata={"plaintext": self.known[rows], "ciphertext": self.known[rows]},
        )


def reference(models, traces, known, batch_size=50):
    """Every trace through its own CPA per model, then summed |rho|."""
    statistics = TraceStatisticsAccumulator()
    correlations = [CpaCorrelation() for _ in models]
    for start in range(0, len(traces), batch_size):
        x, k = traces[start : start + batch_size], known[start : start + batch_size]
        statistics.update(x)
        for model, correlation in zip(models, correlations):
            correlation.update(TraceAndModeledLeakage(x, model.calculate(k)))
    return sum(np.abs(c.compute(statistics.compute())) for c in correlations)


def make_data(kind, n=700, samples=23, seed=3):
    rng = np.random.default_rng(seed)
    known = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    if kind == "chosen":  # only byte 0 varies
        known[:, 1:] = known[0, 1:]
    traces = rng.normal(5, 1, (n, samples)).astype(np.float32)
    traces[:, 4] += 0.5 * (known[:, 0] & 1)
    return traces, known


def attack_for(mode_name, reader=None, key_guesses=None):
    mode = CHOSEN_MODES[mode_name]
    round_key = ROUND_KEY if mode.needs_round_key else None
    return ChosenRegisterAttack(
        reader, mode.data_source, mode.target_factory(round_key), key_guesses
    )


def group(byte_locations, n, samples):
    return AttackGroup(
        byte_locations=byte_locations,
        range_parameters=RangeParameters(
            trace_range=Range(0, n), sample_range=Range(0, samples)
        ),
    )


@pytest.mark.parametrize("kind", ["chosen", "random"])
@pytest.mark.parametrize("mode_name", sorted(CHOSEN_MODES))
def test_attack_matches_plain_cpa(mode_name, kind):
    traces, known = make_data(kind)
    attack = attack_for(mode_name, Reader(traces, known))
    results = attack.attack_groups([group([0, 5], *traces.shape)], 64, lambda d, t: None)
    assert [r.byte_index for r in results] == [0, 5]
    for result in results:
        expected = reference(attack.build_models(result.byte_index), traces, known)
        assert result.corr_matrix.shape == (256, 23)
        np.testing.assert_allclose(result.corr_matrix, expected, atol=1e-10)


def test_progressive_snapshots_match_plain_cpa():
    traces, known = make_data("random", n=600)
    attack = attack_for("chosen_plaintext", Reader(traces, known))
    [snapshots] = attack.attack_groups_progressive(
        [group([0], *traces.shape)], step=200, batch_size=100
    )
    assert [s.processed_traces for s in snapshots] == [200, 400, 600]
    for s in snapshots:
        n = s.processed_traces
        expected = reference(attack.build_models(0), traces[:n], known[:n])
        np.testing.assert_allclose(s.byte_result.corr_matrix, expected, atol=1e-10)


def test_restricted_key_guesses():
    traces, known = make_data("chosen")
    attack = attack_for(
        "chosen_plaintext", Reader(traces, known), lambda b: KeyByteGuesses([7, 0x2B, 200])
    )
    [result] = attack.attack_groups([group([0], *traces.shape)], 64, lambda d, t: None)
    assert list(result.key_candidates) == [7, 0x2B, 200]
    np.testing.assert_allclose(
        result.corr_matrix, reference(attack.build_models(0), traces, known), atol=1e-10
    )


@pytest.mark.parametrize("kind", ["chosen", "random"])
@pytest.mark.parametrize("max_inputs, chunk_samples", [(1, 5), (100, 23), (10_000, 1)])
def test_limits_do_not_change_the_result(kind, max_inputs, chunk_samples):
    traces, known = make_data(kind, n=300)
    models = attack_for("chosen_plaintext").build_models(0)[:5]
    correlation = InputSumCorrelation({0: models}, max_inputs, chunk_samples)
    for start in range(0, 300, 70):
        correlation.update(traces[start : start + 70], known[start : start + 70])
    np.testing.assert_allclose(
        correlation.compute(0), reference(models, traces, known), atol=1e-10
    )


def test_large_offset_constant_samples_and_constant_leakage():
    traces, known = make_data("chosen")
    models = attack_for("chosen_plaintext").build_models(0)

    shifted = traces.astype(np.float64) + 1e8
    shifted[:, 7] = 42.0
    correlation = InputSumCorrelation({0: models})
    correlation.update(shifted, known)
    result = correlation.compute(0)
    expected = reference(models, traces, known)
    expected[:, 7] = 0
    np.testing.assert_allclose(result, expected, atol=1e-6)

    correlation = InputSumCorrelation({0: models})
    correlation.update(traces, np.repeat(known[:1], len(known), axis=0))
    np.testing.assert_array_equal(correlation.compute(0), 0)


def test_attacked_byte_that_does_not_vary_stays_finite():
    traces, known = make_data("chosen")  # only byte 0 varies
    attack = attack_for("chosen_plaintext", Reader(traces, known))
    [result] = attack.attack_groups([group([5], *traces.shape)], 64, lambda d, t: None)
    # the output byte equal to the varying byte may still correlate, but the
    # key guess cannot matter, and nothing may overflow
    assert np.isfinite(result.corr_matrix).all()
    np.testing.assert_allclose(result.corr_matrix, result.corr_matrix[:1].repeat(256, 0), atol=1e-10)


def test_bad_batches_are_rejected():
    correlation = InputSumCorrelation({0: attack_for("chosen_plaintext").build_models(0)})
    with pytest.raises(ValueError, match="empty"):
        correlation.update(np.zeros((0, 5)), np.zeros((0, 16), np.uint8))
    with pytest.raises(ValueError, match="mismatch"):
        correlation.update(np.zeros((3, 5)), np.zeros((2, 16), np.uint8))
