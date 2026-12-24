import asyncio
import shutil

import pytest

pytest.importorskip("panel")

from scapyter.application.config import SnrConfig
from scapyter.application.results_io import load_report
from scapyter.gui.app import ScapyterApp
from tests.conftest import KEY, LEAK_SAMPLE


def run(tab):
    asyncio.run(tab._on_run())


@pytest.fixture
def aes_copy(aes_file, tmp_path):
    return str(shutil.copy(aes_file, tmp_path / "aes.h5"))


def test_snr_tab_runs_saves_and_loads(aes_copy, tmp_path):
    app = ScapyterApp(aes_copy)
    tab = app.snr
    run(tab)
    assert tab.message.alert_type == "danger" and "known key" in tab.message.object

    tab.known_key.from_file.clicks += 1  # fill from the file's key metadata
    assert tab.known_key.value == KEY.hex()
    tab.byte_locations.value = [3, 9]
    tab.leakage_function.value = "HammingWeight"
    assert "Memory" in tab.memory_note.object
    run(tab)

    assert tab.report is not None, tab.message.object
    assert tab.report.peak(3)[0] == LEAK_SAMPLE + 3
    summary, table, highlight, plot = tab.results
    assert "Highest SNR" in summary.object
    assert list(table.object["at sample"]) == [LEAK_SAMPLE + 3, LEAK_SAMPLE + 9]
    assert list(highlight.options.values()) == [None, 3, 9]
    highlight.value = 9
    assert len(plot) == 1

    size = f"traces0-{app.state.trace_count}_samples0-{app.state.sample_count}"
    assert tab.results_path.value == str(tmp_path / f"aes_snr_SB-plaintext_HW_{size}.h5")
    tab._on_save_results()
    assert tab.message.alert_type == "success", tab.message.object

    fresh = ScapyterApp()
    fresh.snr.results_path.value = tab.results_path.value
    fresh.snr._on_load_results()
    assert fresh.snr.message.alert_type == "success", fresh.snr.message.object
    assert fresh.snr.leakage_function.value == "HammingWeight"
    assert fresh.snr.byte_locations.value == [3, 9]
    assert fresh.snr.report.peak(9) == tab.report.peak(9)

    # SNR results don't open in the CPA tab
    fresh.cpa.results_path.value = tab.results_path.value
    fresh.cpa._on_load_results()
    assert "SNR tab" in fresh.cpa.message.object
    assert isinstance(load_report(tab.results_path.value).config, SnrConfig)


def test_snr_notebook_download(aes_copy):
    app = ScapyterApp(aes_copy)
    app.snr.known_key.value = KEY.hex()
    data = app.snr._notebook_file().read()
    assert b"SnrAccumulator" in data
