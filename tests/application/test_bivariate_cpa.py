"""Bivariate second-order CPA, on masked S-box traces whose shares leak at
different times."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from scapyter.application.analysis_runner import estimate_memory, run_cpa
from scapyter.application.config import CpaConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.application.results_io import load_report, save_report
from scapyter.application.results_name import results_name
from scapyter.domain.analysis.correlation.bivariate_cpa import BivariateCpaService
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.value_object import Range, RangeParameters
from tests.application.test_notebook_export import execute
from tests.application.test_second_order_cpa import (
    BYTES,
    LEAK,
    SAMPLES,
    TRACES,
    known_key_peaks,
    masked_file,
    quiet,
)
from tests.conftest import KEY

DELAY = 15
WINDOWS = dict(sample_range=(5, 18), second_window=(20, 35))


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    return masked_file(tmp_path_factory.mktemp("masked"), DELAY)


def config_for(path, **changes):
    options = dict(byte_locations=BYTES, known_key=KEY.hex(), order=2, **WINDOWS)
    return CpaConfig(path, **{**options, **changes})


# -- finding the key ------------------------------------------------------ #
def test_finds_the_key_and_both_shares(path):
    report = run_cpa(config_for(path), on_progress=quiet)
    assert set(report.known_key_ranks.values()) == {0}
    assert min(known_key_peaks(report)) > 2 * report.bivariate_noise_level
    for i, byte in enumerate(BYTES):
        result = report.result_for(byte)
        assert result.best_pair(KEY[byte], report.sample_start) == (LEAK + i, LEAK + i + DELAY)
        assert result.corr_matrix[KEY[byte], LEAK + i - 5] < 0


def test_a_window_without_the_second_share_finds_nothing(path):
    report = run_cpa(config_for(path, second_window=(0, 9)), on_progress=quiet)
    assert max(known_key_peaks(report)) < report.bivariate_noise_level
    assert 0 not in report.known_key_ranks.values()


# -- the numbers ---------------------------------------------------------- #
@pytest.mark.parametrize("max_classes", [512, 3])  # grouped, and too many to group
@pytest.mark.parametrize("offset", [0.0, 1000.0])
def test_matches_correlating_every_product(max_classes, offset):
    rng = np.random.default_rng(8)
    n = 700
    traces = (rng.gamma(2.0, 1.0, (n, 14)) + offset).astype(np.float32)
    traces[:, 2] = offset + 0.1  # constant sample
    traces[:, 3] = traces[:, 11] = offset + np.tile([-1, 1], n // 2)  # constant product
    known = rng.integers(0, 9, (n, 1), dtype=np.uint8)
    model = SimpleNamespace(
        byte_location=0,
        key_byte_guesses=[0, 1, 2],
        calculate=lambda k: np.column_stack([k[:, 0], np.full(len(k), 7), (k[:, 0] * 5) % 9]),
    )
    reader = SimpleNamespace(
        get_batch=lambda t, sample_range: SimpleNamespace(
            traces=traces[t.to_slice, sample_range.to_slice], metadata={"rand": known[t.to_slice]}
        )
    )
    first, second = Range(1, 7), Range(4, 13)  # overlapping, starting off zero
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        [result] = BivariateCpaService(
            reader, RangeParameters(Range(0, n), first), second, "rand",
            max_classes=max_classes, block_values=256 * second.count * 4,  # 4 + 2 samples
        ).run([model], batch_size=64, on_progress=quiet)

    x = traces.astype(np.float64)
    x -= x.mean(axis=0)
    leakage = model.calculate(known).astype(np.float64)
    for a in range(first.start, first.end):
        for guess in (0, 2):
            expected = np.array([
                0.0 if 2 in (a, b) or (a, b) == (3, 11)
                else np.corrcoef(leakage[:, guess], x[:, a] * x[:, b])[0, 1]
                for b in range(second.start, second.end)
            ])
            i = np.abs(expected).argmax()
            assert result.corr_matrix[guess, a - first.start] == pytest.approx(expected[i], abs=1e-8)
            if a != 2:
                assert result.partner_samples[guess, a - first.start] == second.start + i
    np.testing.assert_array_equal(result.corr_matrix[1], 0)


def test_trace_range_and_batch_size(path):
    whole = run_cpa(config_for(path, trace_range=(1000, 3000)), on_progress=quiet)
    small = run_cpa(config_for(path, trace_range=(1000, 3000), batch_size=333), on_progress=quiet)
    for a, b in zip(whole.results, small.results):
        np.testing.assert_allclose(a.corr_matrix, b.corr_matrix)
    assert whole.range_parameters.trace_range.count == 2000


def test_target_that_needs_the_previous_trace(path):
    config = config_for(path, target="InvSboxPreviousTraceHD", byte_locations=(0,),
                        trace_range=(1, 400), key_guesses="0-7", second_window=(20, 24))
    [result] = run_cpa(config, on_progress=quiet).results
    assert result.corr_matrix.shape == (8, 13)
    assert np.isfinite(result.corr_matrix).all()


def test_can_be_cancelled(path):
    def cancel(done, total):
        if done > total // 2:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        run_cpa(config_for(path), on_progress=cancel)


# -- config, files, notebook, memory --------------------------------------- #
def test_config():
    config = config_for("x.h5")
    assert config_from_json(config.to_json()) == config
    assert config.second_window == Range(20, 35)
    with pytest.raises(ValueError, match="order 2"):
        config_for("x.h5", order=1)
    for window in ((5, 5), (9, 3), (-1, 4)):
        with pytest.raises(ValueError, match="second_window"):
            config_for("x.h5", second_window=window)
    with pytest.raises(ValueError, match="exceeds"):
        config.resolve_ranges(100, 30)


def test_results_file(path, tmp_path):
    report = run_cpa(config_for(path, trace_range=(0, 500)), on_progress=quiet)
    name = results_name(report.config, TRACES, SAMPLES)
    assert name == "masked_cpa-bivariate_SB-plaintext_HW_traces0-500_samples5-18x20-35.h5"
    loaded = load_report(save_report(report, tmp_path / name))
    assert loaded.config == report.config
    assert loaded.pair_count == 13 * 15
    for a, b in zip(loaded.results, report.results):
        np.testing.assert_array_equal(a.partner_samples, b.partner_samples)


@pytest.mark.parametrize("guesses", ["all", "known+2"])
def test_notebook_reproduces_the_runner(path, guesses):
    config = config_for(path, trace_range=(0, 500), key_guesses=guesses)
    namespace = execute(config_to_notebook(config))
    for got, want in zip(namespace["results"], run_cpa(config, on_progress=quiet).results):
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)
        np.testing.assert_array_equal(got.partner_samples, want.partner_samples)


def test_memory_estimate_follows_the_windows():
    small, large = (
        estimate_memory(config_for("x", second_window=(0, w)), 100_000, 10_000).total
        for w in (100, 5000)
    )
    assert large > small


# -- GUI -------------------------------------------------------------------- #
def test_cpa_tab(path):
    pytest.importorskip("panel")
    import asyncio

    from scapyter.gui.app import ScapyterApp, rank_table

    tab = ScapyterApp(path).cpa
    assert not tab.window2_start.visible
    tab.order.value = "bivariate"
    assert tab.window2_start.visible and tab.window2_from_range.visible
    asyncio.run(tab._on_run())  # no second window yet
    assert tab.report is None and "second_window" in tab.message.object

    tab.ranges.sample_start.value, tab.ranges.sample_end.value = 20, 35
    tab._copy_window2()
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = 5, 18
    tab.byte_locations.value = list(BYTES)
    tab.known_key.value = KEY.hex()
    assert "Memory" in tab.memory_note.object
    asyncio.run(tab._on_run())
    assert tab.report is not None, tab.message.object
    assert tab.report.config.second_window == Range(20, 35)
    assert set(tab.report.known_key_ranks.values()) == {0}
    assert "_cpa-bivariate_" in tab.results_path.value
    assert "195 sample pairs" in tab.results[0].object
    assert list(rank_table(tab.report)["samples of #1"])[0] == f"{LEAK} × {LEAK + DELAY}"
    tab.view.layout.value = "stacked"

    tab.set_config(config_for(path, second_window=None))
    assert tab.order.value == 2 and not tab.window2_start.visible
    tab.set_config(config_for(path))
    assert tab.order.value == "bivariate" and tab.window2_end.value == 35
