import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("panel")
pytest.importorskip("scipy")

from scapyter.application.config import FilterConfig, config_from_json
from scapyter.gui.app import ScapyterApp
from tests.application.test_filter import FS, HIGH, LOW, tone_file  # noqa: F401 (fixture)


def test_sample_rate_and_units_come_from_the_file(tone_file, aes_file):
    path, _ = tone_file
    app = ScapyterApp(path)
    tab = app.frequency
    assert tab.sample_rate.value == pytest.approx(FS / 1e6)
    assert tab.cutoff.label == "Cutoff (MHz)"
    assert tab.cutoff.value == pytest.approx(FS / 2 / 4 / 1e6)  # a quarter of Nyquist
    assert "lowpass Butterworth" in tab.filter_note.object

    app.project.load(aes_file)  # records no sample period
    assert tab.sample_rate.value == 0
    assert tab.cutoff.label == "Cutoff (cycles/sample)"
    assert tab.cutoff.value == pytest.approx(0.125)


def test_widgets_follow_the_filter_kind_and_design(tone_file):
    tab = ScapyterApp(tone_file[0]).frequency
    assert not tab.cutoff_high.visible and not tab.notch_q.visible
    tab.kind.value = "bandpass"
    assert tab.cutoff_high.visible and tab.cutoff.label == "Low edge (MHz)"
    tab.design.value = "ellip"
    assert tab.ripple.visible and tab.attenuation.visible
    tab.design.value = "fir"
    assert tab.order.value == 101 and "FIR" in tab.filter_note.object
    tab.kind.value = "notch"
    assert tab.notch_q.visible and not tab.design.visible and not tab.order.visible
    tab.cutoff.value = 40.0  # above Nyquist
    assert "Nyquist" in tab.filter_note.object


def test_spectrum_spectrogram_and_preview(tone_file):
    tab = ScapyterApp(tone_file[0]).frequency
    tab.__panel__()
    tab.kind.value = "highpass"
    tab.cutoff.value = 5.0
    asyncio.run(tab._on_spectrum())
    result = tab.last_spectrum
    assert result.trace_count == 120 and result.filtered is not None
    assert "1 MHz" in tab.spectrum_note.object  # strongest component
    assert len(tab.spectrum_plot) == 1

    # changing the filter keeps the spectrum but drops the stale filtered curve
    tab.cutoff.value = 6.0
    assert "Compute spectrum" in tab.spectrum_note.object

    tab._on_spectrogram()
    assert len(tab.spectrogram_plot) == 1 and not tab.message.visible
    tab._on_filter_preview()
    assert len(tab.filter_preview_plots) == 2 and not tab.message.visible
    assert tab.last_preview.before.shape == tab.last_preview.after.shape


def test_run_writes_and_opens_the_filtered_file(tone_file, tmp_path):
    path, _ = tone_file
    app = ScapyterApp(path)
    tab = app.frequency
    tab.kind.value = "bandstop"
    tab.cutoff.value, tab.cutoff_high.value = 10.0, 20.0
    tab.output_path.value = str(tmp_path / "out.h5")
    asyncio.run(tab._on_run())
    assert "Wrote **120** filtered traces" in tab.results[0].object, tab.message.object
    assert app.state.file_path == str(tmp_path / "out.h5")
    assert app.state.horiz_interval == pytest.approx(1 / FS)


def test_config_round_trip_through_the_form(tone_file, tmp_path):
    path, _ = tone_file
    tab = ScapyterApp(path).frequency
    config = FilterConfig(
        file_path=path, kind="bandpass", design="cheby2", order=6, cutoff=2e6,
        cutoff_high=8e6, sample_rate=FS, attenuation_db=50.0, zero_phase=False,
        output_path=str(tmp_path / "x.h5"),
    )
    tab.set_config(config)
    assert tab.config_from_widgets() == config
    saved = config_from_json(tab._config_file().getvalue())
    assert saved == config
    notebook = json.loads(tab._notebook_file().getvalue())
    assert any("FilterSpec(" in "".join(cell["source"]) for cell in notebook["cells"])
