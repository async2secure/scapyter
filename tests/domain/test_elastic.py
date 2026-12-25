import numpy as np
import pytest

from scapyter.domain.signal_processing.resync.elastic import (
    ElasticAligner,
    prepare,
    refine_elastic_reference,
)

SAMPLES = 400


def pattern(n=SAMPLES):
    t = np.arange(n)
    return 3 * np.sin(t / 7.0) + np.sin(t / 3.1) + 0.5 * np.sin(t / 1.7)


def warped(drift, n=SAMPLES):
    """``pattern`` read at t + drift(t): a time warp pinned at both ends."""
    t = np.arange(n)
    return np.interp(np.clip(t + drift, 0, n - 1), t, pattern(n))


def smooth_drift(rng, amplitude, n=SAMPLES):
    knots = np.r_[0, rng.uniform(-amplitude, amplitude, 3), 0]
    return np.interp(np.arange(n), np.linspace(0, n - 1, 5), knots)


def python_dtw(a, b, original, band, penalty):
    """Plain banded DTW with the same step order, for checking the compiled
    one: (warped original, mean cost along the path)."""
    n = len(a)
    d = np.full((n, n), np.inf)
    step = np.zeros((n, n), int)
    for i in range(n):
        for j in range(max(0, i - band), min(n, i + band + 1)):
            c = (a[i] - b[j]) ** 2
            if i == 0 and j == 0:
                d[i, j] = c
                continue
            best, choice = np.inf, 0
            if i and j and d[i - 1, j - 1] < best:
                best, choice = d[i - 1, j - 1], 0
            if i and d[i - 1, j] + penalty < best:
                best, choice = d[i - 1, j] + penalty, 1
            if j and d[i, j - 1] + penalty < best:
                best, choice = d[i, j - 1] + penalty, 2
            d[i, j], step[i, j] = best + c, choice
    matched = [[] for _ in range(n)]
    i = j = n - 1
    length = 0
    while True:
        matched[i].append(original[j])
        length += 1
        if i == j == 0:
            break
        i, j = {0: (i - 1, j - 1), 1: (i - 1, j), 2: (i, j - 1)}[step[i, j]]
    return np.array([np.mean(m) for m in matched]), d[-1, -1] / length


def test_identical_traces_are_untouched():
    reference = pattern()
    result = ElasticAligner(reference, band=10, smooth=0).align(np.stack([reference, reference]))
    np.testing.assert_allclose(result.warped, [reference, reference])
    np.testing.assert_array_equal(result.deviation, 0)
    assert result.cost.max() == pytest.approx(0)


@pytest.mark.parametrize("penalty", [0.0, 0.7])
@pytest.mark.parametrize("smooth", [0, 3])
def test_matches_a_plain_python_dtw(penalty, smooth):
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=60), rng.normal(size=60)
    result = ElasticAligner(a, band=7, smooth=smooth, penalty=penalty).align(b[None])
    expected, cost = python_dtw(prepare(a, smooth)[0], prepare(b, smooth)[0], b, 7, penalty)
    np.testing.assert_allclose(result.warped[0], expected)
    assert result.cost[0] == pytest.approx(cost)


def test_undoes_a_smooth_time_warp():
    rng = np.random.default_rng(1)
    reference = pattern()
    drifts = [smooth_drift(rng, 10) for _ in range(20)]
    traces = np.stack([warped(d) for d in drifts])
    result = ElasticAligner(reference, band=15, smooth=0, penalty=0.1).align(traces)

    middle = slice(20, -20)
    before = np.abs(traces[:, middle] - reference[middle]).mean()
    after = np.abs(result.warped[:, middle] - reference[middle]).mean()
    assert after < before / 5
    # the paths moved by about as much as the warps did
    true_move = np.mean([np.abs(d).mean() for d in drifts])
    assert result.deviation.mean() == pytest.approx(true_move, rel=0.3)
    assert result.max_deviation.max() <= 15


def test_band_limits_the_warp_and_flags_traces_that_need_more():
    drift = np.interp(np.arange(SAMPLES), [0, 150, 250, SAMPLES - 1], [0, 25, 25, 0])
    trace = warped(drift)
    narrow = ElasticAligner(pattern(), band=8, smooth=0).align(trace[None])
    wide = ElasticAligner(pattern(), band=30, smooth=0).align(trace[None])
    assert narrow.max_deviation[0] == 8 and narrow.at_band(8)[0]
    assert not wide.at_band(30)[0]
    assert wide.cost[0] < narrow.cost[0] / 10


def test_batches_are_independent():
    rng = np.random.default_rng(2)
    traces = np.stack([warped(smooth_drift(rng, 8)) + 0.1 * rng.normal(size=SAMPLES) for _ in range(9)])
    aligner = ElasticAligner(traces[0], band=12, smooth=3, penalty=0.5)
    whole = aligner.align(traces)
    parts = [aligner.align(traces[:4]), aligner.align(traces[4:])]
    np.testing.assert_allclose(np.vstack([p.warped for p in parts]), whole.warped)
    np.testing.assert_allclose(np.concatenate([p.cost for p in parts]), whole.cost)


def test_gain_and_offset_do_not_change_the_warp():
    rng = np.random.default_rng(3)
    trace = warped(smooth_drift(rng, 8))
    aligner = ElasticAligner(pattern(), band=12, smooth=0)
    plain = aligner.align(trace[None])
    scaled = aligner.align((3 * trace + 5)[None])
    np.testing.assert_allclose(scaled.warped, 3 * plain.warped + 5)
    np.testing.assert_allclose(scaled.deviation, plain.deviation)


def test_prepare_standardises_and_smooths():
    x = np.array([[0, 0, 9, 0, 0, 0.0], [1, 1, 1, 1, 1, 1.0]])
    prepared = prepare(x)
    np.testing.assert_allclose(prepared[0].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(prepared[0].std(), 1)
    np.testing.assert_array_equal(prepared[1], 0)  # flat rows become zeros
    smoothed = prepare(x, smooth=3)
    assert smoothed[0].argmax() in (1, 2, 3) and np.ptp(smoothed[0]) < np.ptp(prepared[0])


def test_refined_reference_finds_a_weak_leak():
    rng = np.random.default_rng(1)
    n = 600
    t = np.arange(SAMPLES)
    hw = rng.integers(0, 9, n)
    traces = []
    for k in range(n):
        drift = smooth_drift(rng, 12) if k else np.zeros(SAMPLES)
        source = np.clip(t + drift, 0, SAMPLES - 1)
        leak = 0.3 * hw[k] * np.exp(-0.5 * ((source - 200) / 2.0) ** 2)
        traces.append(np.interp(source, t, pattern()) + leak + 1.0 * rng.normal(size=SAMPLES))
    traces = np.array(traces)

    def leak_correlation(x):
        return max(abs(np.corrcoef(x[:, s], hw)[0, 1]) for s in range(185, 215))

    plain = ElasticAligner(traces[0], band=20, smooth=3, penalty=1.0).align(traces).warped
    reference = refine_elastic_reference(traces[0], traces[:200], 20, 3, 1.0, iterations=2)
    refined = ElasticAligner(reference, band=20, smooth=3, penalty=1.0).align(traces).warped
    assert leak_correlation(traces) < 0.25
    assert leak_correlation(refined) > 2 * leak_correlation(traces)
    assert leak_correlation(refined) >= leak_correlation(plain) - 0.02


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(band=0), "band"),
        (dict(band=400), "band"),
        (dict(band=5, smooth=-1), "smooth"),
        (dict(band=5, penalty=-1), "penalty"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ElasticAligner(pattern(), **kwargs)
    with pytest.raises(ValueError, match="flat"):
        ElasticAligner(np.ones(10), band=2)
