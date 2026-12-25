"""Univariate second-order CPA, on simulated Boolean-masked S-box traces."""

import json
import warnings

import numpy as np
import pytest

from scapyter.application.analysis_runner import estimate_memory, run_cpa
from scapyter.application.config import CpaConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.application.results_io import load_report, save_report
from scapyter.application.results_name import results_name
from scapyter.domain.analysis.correlation.second_order_cpa import SecondOrderCpaCorrelation
from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import SBOX
from scapyter.domain.value_object import TraceAndModeledLeakage
from tests.application.test_notebook_export import execute
from tests.conftest import KEY, _write

BYTES = (0, 5, 11, 15)
TRACES = 6000
SAMPLES = 40
LEAK = 10  # byte BYTES[i] leaks at LEAK + i
NOISE_LIMIT = 4.5 / np.sqrt(TRACES)


def quiet(*args):
    pass


def masked_file(folder, second_share_delay):
    """Shares SB(pt ^ k) ^ m and m each leak their Hamming weight, with a new
    mask per trace and byte; m leaks ``second_share_delay`` samples later."""
    rng = np.random.default_rng(42)
    plaintext = rng.integers(0, 256, (TRACES, 16), dtype=np.uint8)
    traces = rng.normal(100, 0.5, (TRACES, SAMPLES))  # with a DC offset
    for i, byte in enumerate(BYTES):
        mask = rng.integers(0, 256, TRACES, dtype=np.uint8)
        traces[:, LEAK + i] += HW[SBOX[plaintext[:, byte] ^ KEY[byte]] ^ mask]
        traces[:, LEAK + i + second_share_delay] += HW[mask]
    return _write(folder / "masked.h5", traces.astype(np.float32), {"plaintext": plaintext})


@pytest.fixture(scope="module")
def same_time_file(tmp_path_factory):
    return masked_file(tmp_path_factory.mktemp("same"), 0)


@pytest.fixture(scope="module")
def different_time_file(tmp_path_factory):
    return masked_file(tmp_path_factory.mktemp("different"), 15)


def config_for(path, order, **changes):
    return CpaConfig(path, byte_locations=BYTES, known_key=KEY.hex(), order=order, **changes)


def known_key_peaks(report):
    return [np.abs(r.corr_matrix[KEY[r.byte_index]]).max() for r in report.results]


# -- finding the key ------------------------------------------------------ #
def test_second_order_finds_the_key_where_first_order_fails(same_time_file):
    first = run_cpa(config_for(same_time_file, 1), on_progress=quiet)
    second = run_cpa(config_for(same_time_file, 2), on_progress=quiet)

    assert max(known_key_peaks(first)) < NOISE_LIMIT
    assert 0 not in first.known_key_ranks.values()

    assert set(second.known_key_ranks.values()) == {0}
    assert min(known_key_peaks(second)) > 2 * NOISE_LIMIT
    for i, byte in enumerate(BYTES):
        row = second.result_for(byte).corr_matrix[KEY[byte]]
        assert np.argmax(np.abs(row)) == LEAK + i
        assert row[LEAK + i] < 0  # heavier value, smaller spread


def test_shares_at_different_times_are_not_found(different_time_file):
    """The documented limit: this needs a bivariate attack."""
    for order in (1, 2):
        report = run_cpa(config_for(different_time_file, order), on_progress=quiet)
        assert max(known_key_peaks(report)) < NOISE_LIMIT


# -- the numbers ---------------------------------------------------------- #
@pytest.mark.parametrize("offset", [0.0, 5000.0])
@pytest.mark.parametrize("batch_size", [1, 77, 1000])
def test_matches_correlating_the_centred_squares(offset, batch_size):
    rng = np.random.default_rng(3)
    traces = offset + rng.gamma(2.0, 1.0, (1000, 12))  # skewed
    traces += np.linspace(0, 3, 1000)[:, None]  # drift: first batch's mean is off
    traces[:, 4] = 0.1 + offset  # constant sample
    traces[:, 7] = offset + np.tile([-1.0, 1.0], 500)  # constant square
    leakage = rng.integers(0, 9, (1000, 3)).astype(np.float64)
    leakage[:, 1] = 7  # constant guess

    statistics, cpa = TraceStatisticsAccumulator(), SecondOrderCpaCorrelation()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for i in range(0, 1000, batch_size):
            part = slice(i, i + batch_size)
            statistics.update(traces[part])
            cpa.update(TraceAndModeledLeakage(traces[part], leakage[part]))
        corr = cpa.compute(statistics.compute())
        again = cpa.compute(statistics.compute())

    np.testing.assert_array_equal(corr, again)  # computing changes nothing
    np.testing.assert_array_equal(corr[1], 0)
    np.testing.assert_array_equal(corr[:, [4, 7]], 0)
    samples = [s for s in range(12) if s not in (4, 7)]
    squares = (traces[:, samples] - traces[:, samples].mean(axis=0)) ** 2
    expected = np.corrcoef(np.column_stack([leakage[:, [0, 2]], squares]).T)[:2, 2:]
    np.testing.assert_allclose(corr[np.ix_([0, 2], samples)], expected, atol=1e-9)


# -- config, files, notebook, memory --------------------------------------- #
def test_order_in_configs():
    config = CpaConfig("x.h5", order=2)
    assert config_from_json(config.to_json()) == config
    old = json.loads(CpaConfig("x.h5").to_json())
    del old["order"]  # saved before there was a second order
    assert CpaConfig.from_dict(old).order == 1
    for order in (0, 3, "2"):
        with pytest.raises(ValueError, match="order"):
            CpaConfig("x.h5", order=order)


def test_results_file_keeps_the_order(same_time_file, tmp_path):
    report = run_cpa(config_for(same_time_file, 2, trace_range=(0, 500)), on_progress=quiet)
    name = results_name(report.config, TRACES, SAMPLES)
    assert name == "masked_cpa-order2_SB-plaintext_HW_traces0-500_samples0-40.h5"
    loaded = load_report(save_report(report, tmp_path / name))
    assert loaded.config == report.config
    assert loaded.score_label == "Second-order correlation"


def test_notebook_reproduces_the_runner(same_time_file):
    config = config_for(same_time_file, 2, trace_range=(0, 500))
    namespace = execute(config_to_notebook(config))
    for got, want in zip(namespace["results"], run_cpa(config, on_progress=quiet).results):
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)


def test_memory_estimate_grows():
    first, second = (estimate_memory(CpaConfig("x", order=o), 1000, 10_000).total for o in (1, 2))
    assert second > first


# -- GUI -------------------------------------------------------------------- #
def test_cpa_tab_runs_second_order(same_time_file):
    pytest.importorskip("panel")
    import asyncio

    from scapyter.gui.app import ScapyterApp

    tab = ScapyterApp(same_time_file).cpa
    assert tab.order in tab.option_widgets()
    tab.set_config(config_for(same_time_file, 2))
    assert tab.order.value == 2
    asyncio.run(tab._on_run())
    assert tab.report is not None, tab.message.object
    assert tab.report.config.order == 2
    assert set(tab.report.known_key_ranks.values()) == {0}
    assert "_cpa-order2_" in tab.results_path.value
    figure = tab.detail[1].object
    assert figure.title.text == "Second-order correlation vs sample"
    tab.set_config(config_for(same_time_file, 1))
    assert tab.order.value == 1
