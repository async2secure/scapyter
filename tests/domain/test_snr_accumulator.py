import numpy as np
import pytest

from scapyter.domain.analysis.snr.accumulator import SnrAccumulator


def direct_snr(traces, labels):
    traces = traces.astype(np.float64)
    classes = np.unique(labels)
    weights = np.array([np.mean(labels == c) for c in classes])[:, None]
    means = np.array([traces[labels == c].mean(0) for c in classes])
    variances = np.array([traces[labels == c].var(0) for c in classes])
    signal = (weights * (means - (weights * means).sum(0)) ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return signal / (weights * variances).sum(0)


def test_matches_direct_computation_in_any_batches():
    rng = np.random.default_rng(0)
    traces = rng.normal(size=(3000, 40)) + 5000.0  # large offset: precision
    labels = rng.integers(0, 256, 3000)
    traces[:, 7] += labels / 64

    acc = SnrAccumulator()
    for start in range(0, 3000, 217):
        acc.update(traces[start : start + 217], labels[start : start + 217])

    np.testing.assert_allclose(acc.snr(), direct_snr(traces, labels), rtol=1e-8)
    assert acc.trace_count == 3000 and acc.class_count == 256
    assert np.argmax(acc.snr()) == 7


def test_noise_floor_and_signal_plus_noise_is_total_variance():
    rng = np.random.default_rng(1)
    traces = rng.normal(size=(20000, 30))
    labels = rng.integers(0, 9, 20000)  # e.g. Hamming weights
    acc = SnrAccumulator()
    acc.update(traces, labels)

    assert acc.noise_floor == pytest.approx(8 / 20000)
    assert np.mean(acc.snr()) == pytest.approx(acc.noise_floor, rel=0.3)
    signal, noise = acc.signal_and_noise()
    np.testing.assert_allclose(signal + noise, traces.var(0), rtol=1e-9)


def test_classes_appear_in_later_batches_and_flat_samples():
    traces = np.zeros((6, 3))
    traces[:, 1] = [0, 0, 1, 1, 9, 9]  # no noise within classes
    traces[:, 2] = [0, 1, 4, 5, 10, 11]
    labels = np.array([0, 0, 1, 1, 5, 5])
    acc = SnrAccumulator()
    acc.update(traces[:2], labels[:2])
    acc.update(traces[2:], labels[2:])
    snr = acc.snr()
    assert snr[0] == 0 and snr[1] == 0  # flat, and noise-free: reported as 0
    np.testing.assert_allclose(snr[2], direct_snr(traces, labels)[2])
    assert acc.class_count == 3


def test_rejects_bad_input():
    acc = SnrAccumulator()
    with pytest.raises(ValueError, match="no traces"):
        acc.snr()
    with pytest.raises(ValueError, match="labels"):
        acc.update(np.zeros((3, 4)), np.array([0, 1]))
    with pytest.raises(ValueError, match="negative"):
        acc.update(np.zeros((2, 4)), np.array([0, -1]))
    acc.update(np.zeros((2, 4)), np.array([0, 1]))
    with pytest.raises(ValueError, match="samples"):
        acc.update(np.zeros((2, 5)), np.array([0, 1]))
