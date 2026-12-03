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
