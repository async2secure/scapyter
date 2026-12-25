import numpy as np
import pytest

pytest.importorskip("scipy")

from scapyter.domain.signal_processing.filters import (
    FilterSpec,
    SpectrumAccumulator,
    power_spectrum,
    spectrogram,
)

FS = 100e6  # 100 MS/s
N = 4000


def tones(*freqs, traces=3, seed=0):
    t = np.arange(N) / FS
    rng = np.random.default_rng(seed)
    clean = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    return clean + 0.01 * rng.normal(size=(traces, N))


def amplitude_at(traces, freq):
    """Amplitude of the ``freq`` component, away from the trace edges."""
    middle = traces[:, 500:-500]
    t = np.arange(500, N - 500) / FS
    reference = np.exp(-2j * np.pi * freq * t)
    return float(np.mean(np.abs(middle @ reference) * 2 / middle.shape[1]))


@pytest.mark.parametrize(
    "kwargs, kept, removed",
    [
        (dict(kind="lowpass", cutoff=5e6), 1e6, 20e6),
        (dict(kind="highpass", cutoff=5e6), 20e6, 1e6),
        (dict(kind="bandpass", cutoff=5e6, cutoff_high=12e6), 8e6, 20e6),
        (dict(kind="bandstop", cutoff=5e6, cutoff_high=12e6), 1e6, 8e6),
        (dict(kind="notch", cutoff=8e6, notch_q=10), 20e6, 8e6),
    ],
)
@pytest.mark.parametrize("design", ["butter", "cheby1", "cheby2", "ellip", "bessel", "fir"])
def test_filters_keep_the_passband_and_remove_the_stopband(kwargs, kept, removed, design):
    order = 201 if design == "fir" else 6
    spec = FilterSpec(design=design, order=order, sample_rate=FS, attenuation_db=60, **kwargs)
    filtered = spec.apply(tones(kept, removed))
    assert amplitude_at(filtered, kept) > 0.8
    assert amplitude_at(filtered, removed) < 0.05


@pytest.mark.parametrize("design", ["butter", "fir"])
def test_filtering_in_batches_matches_all_at_once(design):
    spec = FilterSpec(kind="bandpass", design=design, order=101 if design == "fir" else 4,
                      cutoff=2e6, cutoff_high=9e6, sample_rate=FS)
    traces = tones(3e6, 30e6, traces=6)
    whole = spec.apply(traces)
    np.testing.assert_allclose(np.vstack([spec.apply(traces[:2]), spec.apply(traces[2:])]), whole)
    assert whole.shape == traces.shape


def test_zero_phase_keeps_features_in_place_causal_delays_them():
    pulse = np.zeros((1, 1000))
    pulse[0, 500] = 1.0
    spec = FilterSpec(kind="lowpass", cutoff=0.05, order=4)
    assert int(np.argmax(spec.apply(pulse))) == 500
    causal = FilterSpec(kind="lowpass", cutoff=0.05, order=4, zero_phase=False)
    assert int(np.argmax(causal.apply(pulse))) > 500


def test_response_is_minus_3_db_at_the_cutoff():
    spec = FilterSpec(kind="lowpass", cutoff=10e6, sample_rate=FS, zero_phase=False)
    assert spec.response(np.array([10e6]))[0] == pytest.approx(1 / np.sqrt(2), rel=1e-3)
    both_ways = FilterSpec(kind="lowpass", cutoff=10e6, sample_rate=FS)
    assert both_ways.response(np.array([10e6]))[0] == pytest.approx(0.5, rel=1e-3)


def test_short_traces_can_be_filtered():
    spec = FilterSpec(kind="highpass", cutoff=0.1, order=8)
    assert spec.apply(np.ones((2, 10))).shape == (2, 10)


def test_fir_highpass_uses_an_odd_number_of_taps():
    spec = FilterSpec(kind="highpass", design="fir", order=100, cutoff=0.1)
    assert spec.taps == 101
    assert len(spec.coefficients()[1]) == 101
    assert "101 taps" in spec.describe()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(kind="wobble"), "kind must be"),
        (dict(design="magic"), "design must be"),
        (dict(cutoff=0.5), "Nyquist"),
        (dict(cutoff=0), "Nyquist"),
        (dict(cutoff=40e6, sample_rate=50e6), "Nyquist"),
        (dict(kind="bandpass", cutoff=0.1), "needs cutoff_high"),
        (dict(kind="bandpass", cutoff=0.2, cutoff_high=0.1), "above cutoff"),
        (dict(kind="lowpass", cutoff=0.1, cutoff_high=0.2), "single cutoff"),
        (dict(order=0), "order"),
        (dict(order=21), "order"),
        (dict(design="fir", order=2), "taps"),
        (dict(kind="notch", notch_q=0), "notch_q"),
        (dict(design="cheby1", ripple_db=0), "ripple"),
        (dict(design="cheby2", attenuation_db=0), "attenuation"),
        (dict(sample_rate=0), "sample_rate"),
    ],
)
def test_invalid_specs_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FilterSpec(**kwargs)


def test_power_spectrum_peaks_at_the_tone():
    freqs, psd = power_spectrum(tones(7e6), sample_rate=FS)
    assert psd.shape == (3, len(freqs))
    assert freqs[-1] == pytest.approx(FS / 2)
    assert freqs[np.argmax(psd.mean(axis=0))] == pytest.approx(7e6, abs=FS / N)

    # a shorter segment: coarser bins, same peak
    freqs, psd = power_spectrum(tones(7e6), sample_rate=FS, segment=500)
    assert len(freqs) == 251
    assert freqs[np.argmax(psd.mean(axis=0))] == pytest.approx(7e6, abs=FS / 500)


def test_accumulator_averages_batches():
    traces = tones(3e6, 11e6, traces=7)
    accumulator = SpectrumAccumulator(FS)
    accumulator.update(traces[:3])
    accumulator.update(traces[3:])
    freqs, psd = power_spectrum(traces, FS)
    np.testing.assert_allclose(accumulator.mean(), psd.mean(axis=0))
    np.testing.assert_array_equal(accumulator.freqs, freqs)
    assert accumulator.count == 7
    with pytest.raises(ValueError):
        SpectrumAccumulator().mean()


def test_spectrogram_finds_a_tone_that_starts_halfway():
    trace = np.zeros(N)
    t = np.arange(N // 2) / FS
    trace[N // 2 :] = np.sin(2 * np.pi * 20e6 * t)
    freqs, samples, power = spectrogram(trace, FS, segment=128, max_columns=100)
    assert power.shape == (len(freqs), len(samples))
    assert len(samples) <= 110
    tone = np.argmin(np.abs(freqs - 20e6))
    assert power[tone, samples > N * 0.6].mean() > 1000 * power[tone, samples < N * 0.4].mean()
