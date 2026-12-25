import numpy as np
import pytest

from scapyter.domain.signal_processing.resync.normalized_cross_correlation import (
    NCCResyncProcessor,
    shift_trace,
)
from scapyter.domain.value_object import Batch, Range
from tests.conftest import JITTER_WINDOW, make_jittered_traces


def processor(traces, max_shift=20, **kwargs):
    window = Range(*JITTER_WINDOW)
    return NCCResyncProcessor(
        reference_trace=traces[0],
        reference_range=window,
        search_range=Range(window.start - max_shift, window.end + max_shift),
        **kwargs,
    )


def test_align_finds_every_shift():
    traces, _, shifts = make_jittered_traces(n=100)
    found, scores = processor(traces).align(traces)
    np.testing.assert_array_equal(found, shifts)
    assert scores.min() > 0.8
    assert scores[0] == pytest.approx(1.0)


def test_align_ignores_a_large_dc_offset_and_gain():
    traces, _, shifts = make_jittered_traces(n=50)
    found, _ = processor(traces).align(traces * 7.0 + 1e4)
    np.testing.assert_array_equal(found, shifts)


def test_process_lines_up_the_feature():
    traces, metadata, shifts = make_jittered_traces(n=50)
    batch = Batch(indices=range(50), traces=traces, metadata=metadata)
    aligned = processor(traces).process(batch).traces
    window = slice(*JITTER_WINDOW)
    assert aligned.dtype == traces.dtype
    # the pattern is now at the same place in every trace
    assert np.std(aligned[:, window], axis=0).max() < 1.0
    assert np.std(traces[:, window], axis=0).max() > 2.0


def test_shift_trace_pads_without_wraparound():
    trace = np.arange(6, dtype=np.float32)
    np.testing.assert_array_equal(shift_trace(trace, 2), [2, 3, 4, 5, 5, 5])
    np.testing.assert_array_equal(shift_trace(trace, -2), [0, 0, 0, 1, 2, 3])
    np.testing.assert_array_equal(shift_trace(trace, 2, "zero"), [2, 3, 4, 5, 0, 0])
    np.testing.assert_array_equal(shift_trace(trace, 9), [5] * 6)


def test_rejects_flat_window_and_bad_search_range():
    flat = np.zeros(100)
    with pytest.raises(ValueError, match="flat"):
        NCCResyncProcessor(flat, Range(10, 20), Range(0, 30))
    with pytest.raises(ValueError, match="contain"):
        NCCResyncProcessor(np.arange(100.0), Range(10, 20), Range(15, 30))


def test_runner_up_is_clear_for_a_one_off_feature():
    traces, _, shifts = make_jittered_traces(n=50)
    matches = processor(traces).match_window(traces[:, 20:90])
    np.testing.assert_array_equal(matches.shifts, shifts)
    # a random pattern fits only once: the runner-up is far below the best
    assert np.nanmax(matches.runner_up_scores / matches.scores) < 0.7
    # and lies outside the best peak
    assert np.all(np.abs(matches.runner_up_shifts - matches.shifts) > 0)


def test_runner_up_flags_a_window_that_repeats():
    """A window that repeats every 8 samples fits as well one period away."""
    rng = np.random.default_rng(1)
    period = 8
    cycle = rng.normal(0, 1, period)
    traces = np.tile(cycle, (20, 200 // period)) + rng.normal(0, 0.05, (20, 200))
    p = NCCResyncProcessor(traces[0], Range(80, 120), Range(60, 140))
    assert p.peak_halfwidth < period / 2
    matches = p.match_window(traces[:, 60:140])
    assert np.all(matches.runner_up_scores / matches.scores > 0.95)
    distance = np.abs(matches.runner_up_shifts - matches.shifts)
    assert np.all(distance % period == 0) and np.all(distance > 0)


def test_align_window_matches_match_window():
    traces, _, _ = make_jittered_traces(n=20)
    p = processor(traces, subsample=True)
    shifts, scores = p.align_window(traces[:, 20:90])
    matches = p.match_window(traces[:, 20:90])
    np.testing.assert_array_equal(shifts, matches.shifts)
    np.testing.assert_array_equal(scores, matches.scores)


def test_matches_keep_by_score_and_runner_up():
    from scapyter.domain.signal_processing.resync.normalized_cross_correlation import Matches

    m = Matches(
        shifts=np.array([0, 1, 2, 3, 4]),
        scores=np.array([0.9, 0.9, 0.4, 0.9, -0.2]),
        runner_up_shifts=np.array([25, 26, 27, 28, 29]),
        runner_up_scores=np.array([0.5, 0.88, 0.1, np.nan, -0.3]),
    )
    np.testing.assert_array_equal(m.keep(), [True] * 5)
    np.testing.assert_array_equal(m.keep(min_score=0.5), [True, True, False, True, False])
    # 0.88/0.9 = 0.98 is uncertain; no runner-up (nan) or a negative best is kept
    np.testing.assert_array_equal(m.keep(max_runner_up=0.95), [True, False, True, True, True])
    np.testing.assert_array_equal(
        m.keep(0.5, 0.95), [True, False, False, True, False]
    )
    both = Matches.concat([m, m])
    np.testing.assert_array_equal(both.shifts, np.tile(m.shifts, 2))
    np.testing.assert_array_equal(both.keep(max_runner_up=0.95), np.tile(m.keep(max_runner_up=0.95), 2))
