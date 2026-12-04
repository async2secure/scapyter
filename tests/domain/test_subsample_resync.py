import numpy as np
import pytest

pytest.importorskip("scipy")

from scapyter.domain.signal_processing.resync.normalized_cross_correlation import (
    NCCResyncProcessor,
    refine_reference,
)
from scapyter.domain.signal_processing.resync.shift import (
    cubic_weights,
    is_integral,
    shift_trace,
    shifted_window,
)
from scapyter.domain.value_object import Range

WINDOW = Range(100, 160)
SEARCH = Range(80, 180)


def delayed(signal: np.ndarray, delay: float) -> np.ndarray:
    """``signal`` moved right by ``delay`` samples (exact, via the FFT)."""
    freqs = np.fft.rfftfreq(len(signal))
    return np.fft.irfft(np.fft.rfft(signal) * np.exp(-2j * np.pi * freqs * delay), len(signal))


def smooth_pattern(n=400, seed=0):
    rng = np.random.default_rng(seed)
    spectrum = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    spectrum[n // 10 :] = 0  # band-limited: interpolation is meaningful
    return np.fft.irfft(spectrum, n) * 30


def jittered(delays, noise=0.0, seed=1):
    pattern = smooth_pattern()
    rng = np.random.default_rng(seed)
    return np.stack([delayed(pattern, d) + noise * rng.normal(size=len(pattern)) for d in delays])


def test_cubic_weights_sum_to_one_and_hit_samples():
    for t in (0.0, 0.25, 0.5, 0.9):
        assert cubic_weights(t).sum() == pytest.approx(1.0)
    np.testing.assert_allclose(cubic_weights(0.0), [0, 1, 0, 0], atol=1e-15)


def test_fractional_shift_is_exact_on_a_ramp_and_pads_at_the_ends():
    ramp = np.arange(10, dtype=np.float64)
    np.testing.assert_allclose(shift_trace(ramp, 2.5)[:6], ramp[:6] + 2.5)
    np.testing.assert_allclose(shift_trace(ramp, -1.5)[3:], ramp[3:] - 1.5)
    assert shift_trace(ramp, 2.5)[-1] == 9.0  # edge fill
    assert shift_trace(ramp, 2.5, "zero")[-1] == 0.0
    assert shift_trace(ramp.astype(np.int16), 0.5).dtype == np.float32


def test_whole_shifts_keep_the_dtype_and_values():
    trace = np.arange(6, dtype=np.int16)
    np.testing.assert_array_equal(shift_trace(trace, 2), [2, 3, 4, 5, 5, 5])
    np.testing.assert_array_equal(shift_trace(trace, 2.0), [2, 3, 4, 5, 5, 5])
    assert shift_trace(trace, 2).dtype == np.int16
    assert is_integral(np.array([1.0, -3.0])) and not is_integral(np.array([0.5]))


def test_window_reads_from_an_offset_row():
    trace = np.arange(100, dtype=np.float64)
    row = trace[40:70]
    np.testing.assert_allclose(shifted_window(row, 40, 45.25, 10, 100), trace[45:55] + 0.25)


def test_subsample_recovers_fractional_shifts():
    delays = np.array([0.0, 0.3, -2.6, 4.5, 7.8, -5.25])
    traces = jittered(delays)
    reference = traces[0]
    whole = NCCResyncProcessor(reference, WINDOW, SEARCH)
    fine = NCCResyncProcessor(reference, WINDOW, SEARCH, subsample=True)

    shifts, scores = fine.align(traces)
    assert shifts.dtype == np.float64
    assert np.abs(shifts - delays).max() < 0.1
    assert np.abs(whole.align(traces)[0] - delays).max() > 0.25
    assert scores.min() > 0.95

    aligned = fine.shift_traces(traces, shifts)
    middle = slice(WINDOW.start, WINDOW.end)
    assert np.abs(aligned[:, middle] - reference[middle]).max() < 0.05 * np.ptp(reference)


def test_refined_reference_aligns_noisy_traces_better():
    rng = np.random.default_rng(7)
    delays = rng.integers(-15, 16, 300).astype(float)
    delays[0] = 0
    traces = jittered(delays, noise=1.0, seed=2)
    search = traces[:, SEARCH.start : SEARCH.end]
    noisy_reference = traces[0, WINDOW.start : WINDOW.end]

    def correct(reference):
        processor = NCCResyncProcessor(reference, WINDOW, SEARCH, reference_is_window=True)
        return int(np.sum(processor.align_window(search)[0] == delays))

    refined = refine_reference(noisy_reference, WINDOW, SEARCH, search, iterations=2)
    clean = smooth_pattern()[WINDOW.start : WINDOW.end]
    assert np.corrcoef(refined, clean)[0, 1] > np.corrcoef(noisy_reference, clean)[0, 1] + 0.3
    assert correct(refined) > correct(noisy_reference) + 40
