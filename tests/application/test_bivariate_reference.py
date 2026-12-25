"""Bivariate CPA on the CPU and the GPU against a plain float64 calculation that
shares no code with either; and progress, Cancel and fallback within a byte."""

import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from scapyter.domain.analysis.correlation import bivariate_cpa
from scapyter.domain.analysis.correlation.bivariate_cpa import (
    BivariateCpaService,
    GpuUnavailable,
    usable_gpu,
)
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.targets.constants.sbox_values import SBOX
from scapyter.domain.value_object import Range, RangeParameters

KEY = 0x3C
GUESSES = np.arange(256, dtype=np.uint8)
FIRST, SECOND = Range(0, 8), Range(8, 24)


def hw_model(known):
    return HW[SBOX[known[:, :1] ^ GUESSES[None]]].astype(np.float64)


def bit_model(known):
    return (SBOX[known[:, :1] ^ GUESSES[None]] & 1).astype(np.float64)


def gpu_available() -> bool:
    try:
        usable_gpu()
    except GpuUnavailable:
        return False
    return True


DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(
    not gpu_available(), reason="no usable GPU"))]


def quiet(done, total):
    pass


def reader_for(traces, known):
    traces = traces.astype(np.float32)
    return SimpleNamespace(
        get_batch=lambda t, sample_range: SimpleNamespace(
            traces=traces[t.to_slice, sample_range.to_slice], metadata={"d": known[t.to_slice]}
        )
    )


def service(traces, known, device, first=FIRST, second=SECOND, **options):
    return BivariateCpaService(
        reader_for(traces, known), RangeParameters(Range(0, len(traces)), first), second, "d",
        use_gpu=device == "gpu", **options,
    )


def run(traces, known, device, model=hw_model, first=FIRST, second=SECOND, **options):
    engine = service(traces, known, device, first, second, **options)
    [result] = engine.run(
        [SimpleNamespace(byte_location=0, key_byte_guesses=list(range(256)), calculate=model)],
        batch_size=1000, on_progress=quiet,
    )
    assert engine.used_gpu == (device == "gpu"), engine.gpu_problem
    return result


def reference(traces, known, model, first, second):
    """|correlation| of the leakage with every centred product, (guesses, first, second)."""
    x = traces.astype(np.float32).astype(np.float64)  # what the engines read
    x -= x.mean(axis=0)
    leakage = model(known)
    leakage = (leakage - leakage.mean(axis=0)) / leakage.std(axis=0)
    out = np.zeros((256, first.count, second.count))
    for i, a in enumerate(range(first.start, first.end)):
        product = x[:, a : a + 1] * x[:, second.to_slice]
        product -= product.mean(axis=0)
        spread = product.std(axis=0)
        varying = spread > 1e-9 * (np.abs(product).max() + 1e-300)
        out[:, i, varying] = leakage.T @ product[:, varying] / len(x) / spread[varying]
    return np.abs(out)


def masked(n, seed=1):
    """Shares SB(d ^ KEY) ^ m at sample 3 and m at sample 14, a new m per trace."""
    rng = np.random.default_rng(seed)
    known = rng.integers(0, 256, (n, 1), dtype=np.uint8)
    mask = rng.integers(0, 256, n, dtype=np.uint8)
    traces = rng.normal(0, 1, (n, 24))
    traces[:, 3] += HW[SBOX[known[:, 0] ^ KEY] ^ mask]
    traces[:, 14] += HW[mask]
    return traces, known


def rank(scores):
    peaks = np.abs(scores).reshape(len(scores), -1).max(axis=1)
    return int((peaks > peaks[KEY]).sum())


def changed(name, traces, rng):
    traces = traces.copy()
    if name == "dc offset":
        traces += 1e4
    elif name == "volts":  # small signal on a large level, as from a scope
        traces = 1 + traces * 1e-4
    elif name == "large scale":
        traces *= 1e6
    elif name == "quantised":
        traces = np.round(traces * 8)
    elif name == "outliers":
        traces[rng.integers(0, len(traces), 20)] *= 1000
    elif name == "constant samples":
        traces[:, 5], traces[:, 16] = 7.0, 0.1
    return traces


CASES = ["plain", "dc offset", "volts", "large scale", "quantised", "outliers", "constant samples"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES)
def test_matches_the_reference(device, case):
    traces, known = masked(6000)
    traces = changed(case, traces, np.random.default_rng(2))
    expected = reference(traces, known, hw_model, FIRST, SECOND)
    result = run(traces, known, device)

    tolerance = 1e-6 if device == "gpu" else 1e-10
    best = expected.max(axis=2)
    np.testing.assert_allclose(np.abs(result.corr_matrix), best, atol=tolerance)
    # the partner it reports is (one of) the strongest
    partner = (result.partner_samples - SECOND.start)[:, :, None]
    chosen = np.take_along_axis(expected, partner, axis=2)[:, :, 0]
    np.testing.assert_allclose(chosen, best, atol=tolerance)
    assert rank(result.corr_matrix) == rank(best)
    if case != "outliers":  # outliers hide the leak, for the reference too
        assert rank(best) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_one_bit_model_and_overlapping_windows(device):
    traces, known = masked(6000)
    first, second = Range(0, 16), Range(8, 24)
    expected = reference(traces, known, bit_model, first, second)
    result = run(traces, known, device, bit_model, first, second)
    tolerance = 1e-6 if device == "gpu" else 1e-10
    np.testing.assert_allclose(np.abs(result.corr_matrix), expected.max(axis=2), atol=tolerance)


@pytest.mark.parametrize("device", DEVICES)
def test_nearly_constant_product(device):
    """Two samples that each take only two values, split almost 50/50, in
    step with each other: their product is nearly constant. float32 on the GPU
    then loses most of its precision, but the key's rank is not affected."""
    traces, known = masked(20000)
    traces[:, 5] = np.where(np.arange(20000) < 10010, 1, -1)
    traces[:, 16] = traces[:, 5]
    expected = reference(traces, known, hw_model, FIRST, SECOND)
    result = run(traces, known, device)
    tolerance = 1e-2 if device == "gpu" else 1e-8
    np.testing.assert_allclose(np.abs(result.corr_matrix), expected.max(axis=2), atol=tolerance)
    assert rank(result.corr_matrix) == rank(expected) == 0


# -- progress and Cancel -------------------------------------------------- #
SLOW = 0.01  # seconds added to every block, so that blocks can be told apart


@pytest.fixture
def counted(monkeypatch):
    """Counts the blocks computed, each made a little slower."""
    calls = []
    strongest = bivariate_cpa._ByteProducts.strongest

    def slow(self, chunk):
        time.sleep(SLOW)
        out = strongest(self, chunk)
        calls.append(chunk)
        return out

    monkeypatch.setattr(bivariate_cpa._ByteProducts, "strongest", slow)
    return calls


def two_bytes():
    return [
        SimpleNamespace(byte_location=b, key_byte_guesses=list(range(256)), calculate=hw_model)
        for b in (0, 1)
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_progress_moves_with_every_block(device, counted):
    traces, known = masked(2000)
    engine = service(traces, known, device, block_values=256 * SECOND.count)  # 1 sample a block
    seen = []
    engine.run(two_bytes(), batch_size=500, on_progress=lambda d, t: seen.append((d, t, len(counted))))

    batches, blocks = 4, FIRST.count  # 2000 traces / 500; one block per first-window sample
    assert seen[-1][:2] == (batches + 2 * blocks, batches + 2 * blocks)
    assert len(counted) == 2 * blocks
    # before the first block is reported, not all of a byte's blocks are done
    first_report = seen[batches + 1]
    assert first_report[2] < blocks
    if device == "gpu":  # computed one at a time
        assert [s[2] for s in seen[batches + 1:]] == list(range(1, 2 * blocks + 1))


@pytest.mark.parametrize("device", DEVICES)
def test_cancel_stops_the_remaining_blocks(device, counted):
    traces, known = masked(2000)
    engine = service(traces, known, device, block_values=256 * SECOND.count)
    batches = 4

    def cancel(done, total):
        if done > batches:  # right after the first block
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        engine.run(two_bytes(), batch_size=500, on_progress=cancel)
    time.sleep(10 * SLOW)  # let blocks already running on the CPU finish
    # the second byte is never started, and the first is not finished on the GPU
    assert len(counted) <= FIRST.count
    if device == "gpu":
        assert len(counted) == 1


# -- the GPU failing part-way through a byte -------------------------------- #
@pytest.mark.skipif(not gpu_available(), reason="no usable GPU")
def test_out_of_memory_within_a_byte_finishes_on_the_cpu(monkeypatch):
    traces, known = masked(6000)
    expected = run(traces, known, "cpu")
    strongest = bivariate_cpa._ByteProducts.strongest
    gpu_blocks = []

    def fails_third(self, chunk):
        if self._torch is not None:
            gpu_blocks.append(chunk)
            if len(gpu_blocks) == 3:
                raise GpuUnavailable("the GPU ran out of memory")
        return strongest(self, chunk)

    monkeypatch.setattr(bivariate_cpa._ByteProducts, "strongest", fails_third)
    engine = service(traces, known, "gpu", block_values=256 * SECOND.count)
    [result] = engine.run(
        [SimpleNamespace(byte_location=0, key_byte_guesses=list(range(256)), calculate=hw_model)],
        batch_size=1000, on_progress=quiet,
    )
    assert engine.used_gpu and "out of memory" in engine.gpu_problem
    np.testing.assert_allclose(result.corr_matrix, expected.corr_matrix, atol=1e-6)
    np.testing.assert_array_equal(result.partner_samples, expected.partner_samples)


# -- memory ---------------------------------------------------------------- #
@pytest.mark.parametrize("device", DEVICES)
def test_one_byte_is_held_at_a_time(device, monkeypatch):
    """The previous byte's copy of the windows is freed before the next is made."""
    alive, held = weakref.WeakSet(), []
    init = bivariate_cpa._ByteProducts.__init__

    def tracked(self, *args, **kwargs):
        held.append(len(alive))
        alive.add(self)
        init(self, *args, **kwargs)

    monkeypatch.setattr(bivariate_cpa._ByteProducts, "__init__", tracked)
    traces, known = masked(2000)
    engine = service(traces, known, device)
    engine.run(two_bytes() + two_bytes(), batch_size=500, on_progress=quiet)
    assert engine.used_gpu == (device == "gpu")
    assert held == [0, 0, 0, 0]
