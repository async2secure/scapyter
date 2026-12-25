import asyncio
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("panel")

from scapyter.application.results_io import load_report
from scapyter.gui.app import ScapyterApp
from tests.conftest import JITTER_LEAK, JITTER_WINDOW, KEY


def run(tab):
    asyncio.run(tab._on_run())


# ---------------------------------------------------------------------- #
# Saving and loading results
# ---------------------------------------------------------------------- #
@pytest.fixture
def aes_copy(aes_file, tmp_path):
    """A private copy, so default result paths land in tmp_path."""
    return str(shutil.copy(aes_file, tmp_path / "aes.h5"))


def test_results_path_defaults_next_to_the_trace_file(aes_copy, tmp_path):
    app = ScapyterApp(aes_copy)
    assert app.cpa.results_path.value == str(tmp_path / "aes_cpa_results.h5")
    assert app.tvla.results_path.value == str(tmp_path / "aes_tvla_results.h5")
    assert app.cpa.save_results.disabled  # nothing to save yet

    # a path the user typed is kept when another file is loaded
    app.cpa.results_path.value = str(tmp_path / "mine.h5")
    other = shutil.copy(aes_copy, tmp_path / "other.h5")
    app.project.load(str(other))
    assert app.cpa.results_path.value == str(tmp_path / "mine.h5")
    assert app.tvla.results_path.value == str(tmp_path / "other_tvla_results.h5")


def test_cpa_save_then_load_in_a_new_app(aes_copy, tmp_path):
    app = ScapyterApp(aes_copy)
    app.cpa.byte_locations.value = [0, 1, 2]
    app.cpa.known_key.value = KEY.hex()
    run(app.cpa)
    assert not app.cpa.save_results.disabled
    app.cpa._on_save_results()
    assert app.cpa.message.alert_type == "success"
    saved = Path(app.cpa.results_path.value)
    assert load_report(saved).recovered_bytes == app.cpa.report.recovered_bytes

    fresh = ScapyterApp()
    fresh.cpa.results_path.value = str(saved)
    fresh.cpa._on_load_results()

    assert fresh.cpa.message.alert_type == "success", fresh.cpa.message.object
    assert fresh.state.file_path == aes_copy  # trace file opened from the config
    assert fresh.cpa.byte_locations.value == [0, 1, 2]
    assert fresh.cpa.report.recovered_bytes == app.cpa.report.recovered_bytes
    assert "Recovered key" in fresh.cpa.results[0].object
    assert fresh.cpa.byte_select.options == [0, 1, 2]
    assert fresh.cpa.results_path.value == str(saved)


def test_results_load_without_the_trace_file(aes_copy, tmp_path):
    app = ScapyterApp(aes_copy)
    app.cpa.byte_locations.value = [4]
    run(app.cpa)
    app.cpa.results_path.value = str(tmp_path / "cpa.h5")
    app.cpa._on_save_results()
    Path(aes_copy).unlink()

    fresh = ScapyterApp()
    fresh.cpa.results_path.value = str(tmp_path / "cpa.h5")
    fresh.cpa._on_load_results()
    assert fresh.cpa.message.alert_type == "warning"
    assert "was not found" in fresh.cpa.message.object
    assert fresh.cpa.report.recovered_bytes == app.cpa.report.recovered_bytes
    assert not fresh.state.loaded


def test_tvla_results_are_refused_by_the_cpa_tab(tvla_file, tmp_path):
    app = ScapyterApp(tvla_file)
    run(app.tvla)
    app.tvla.results_path.value = str(tmp_path / "tvla.h5")
    app.tvla._on_save_results()
    assert "No leakage" not in app.tvla.results[0].object  # leakage was found

    app.cpa.results_path.value = str(tmp_path / "tvla.h5")
    app.cpa._on_load_results()
    assert app.cpa.message.alert_type == "danger"
    assert "TVLA tab" in app.cpa.message.object

    app.tvla.results.clear()
    app.tvla._on_load_results()
    assert app.tvla.message.alert_type == "success"
    assert "Leakage detected" in app.tvla.results[0].object


def test_load_bad_results_file_shows_error(aes_file, tmp_path):
    app = ScapyterApp()
    app.cpa.results_path.value = aes_file
    app.cpa._on_load_results()
    assert app.cpa.message.alert_type == "danger"
    assert "not a scapyter results file" in app.cpa.message.object


# ---------------------------------------------------------------------- #
# Resync tab
# ---------------------------------------------------------------------- #
@pytest.fixture
def jitter_copy(jitter_file, tmp_path):
    path, shifts = jitter_file
    return str(shutil.copy(path, tmp_path / "jitter.h5")), shifts


def set_window(tab):
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = JITTER_WINDOW
    tab.max_shift.value = 20


def test_resync_tab_needs_a_window(jitter_copy, tmp_path):
    path, _ = jitter_copy
    app = ScapyterApp(path)
    tab = app.resync
    assert tab.output_path.value == str(tmp_path / "jitter.resync.h5")
    tab.output_mode.value = "copy"
    assert tab.output_path.value == str(tmp_path / "jitter_resync.h5")
    assert "new trace file" in tab.output_help.object
    assert tab.ranges.sample_start.label == "Window start"
    run(tab)
    assert tab.message.alert_type == "danger"
    assert "reference window" in tab.message.object


def test_resync_preview_then_alignment_file_opens_as_aligned_view(jitter_copy, tmp_path):
    path, shifts = jitter_copy
    app = ScapyterApp(path)
    app.__panel__()
    tab = app.resync
    set_window(tab)
    tab.preview.trace_count.value = 8

    tab._on_preview()
    assert not tab.message.visible, tab.message.object
    np.testing.assert_array_equal(tab.last_preview.shifts, shifts[:8])
    assert len(tab.preview_plots) == 2

    run(tab)
    assert tab.report is not None, tab.message.object
    np.testing.assert_array_equal(tab.report.shifts, shifts)
    assert "Aligned **400** traces" in tab.results[0].object
    side = str(tmp_path / "jitter.resync.h5")
    assert Path(side).stat().st_size < Path(path).stat().st_size / 10

    # the alignment file is now the project: an aligned view of the traces
    assert app.state.file_path == side
    assert app.state.is_aligned and app.state.aligned_source == str(Path(path).resolve())
    assert "Aligned view" in app.project.info.object
    assert "400 of 400 traces" in app.project.info.object
    assert app.project.open_original.visible
    assert tab.aligned_panel.visible and not tab.form.visible

    app.cpa.ranges.sample_start.value = JITTER_LEAK
    app.cpa.ranges.sample_end.value = JITTER_LEAK + 16
    run(app.cpa)
    assert bytes(app.cpa.report.recovered_bytes[b] for b in range(16)) == KEY

    # write a full copy from the aligned view, then go back to the original
    asyncio.run(tab._on_export())
    assert tab.message.alert_type == "success", tab.message.object
    copy = tmp_path / "jitter_resync.h5"
    assert copy.exists()
    tab._on_open_original()
    assert app.state.file_path == str(Path(path).resolve())
    assert not app.state.is_aligned and not app.project.open_original.visible
    assert tab.form.visible and not tab.aligned_panel.visible


def test_resync_copy_mode_writes_a_trace_file(jitter_copy, tmp_path):
    path, shifts = jitter_copy
    app = ScapyterApp(path)
    tab = app.resync
    set_window(tab)
    tab.output_mode.value = "copy"
    run(tab)
    assert "Wrote **400** aligned traces" in tab.results[0].object, tab.message.object
    assert app.state.file_path == str(tmp_path / "jitter_resync.h5")
    assert not app.state.is_aligned


def test_resync_config_round_trip_through_the_form(jitter_copy, tmp_path):
    path, _ = jitter_copy
    app = ScapyterApp(path)
    tab = app.resync
    set_window(tab)
    tab.reference_trace.value = 3
    tab.max_shift.value = 25
    tab.drop_poor.value = True
    tab.min_score.value = 0.7
    assert tab.max_runner_up.disabled
    tab.drop_uncertain.value = True
    tab.max_runner_up.value = 0.9
    tab.output_mode.value = "copy"
    tab.open_output.value = False
    tab.output_path.value = str(tmp_path / "custom.h5")
    config = tab.config_from_widgets()
    assert config.reference_window.as_tuple == JITTER_WINDOW
    assert config.min_score == 0.7 and config.output_mode == "copy"
    assert config.max_runner_up == 0.9

    other = ScapyterApp(path)
    other.resync.set_config(config)
    assert other.resync.config_from_widgets() == config
    assert not other.resync.min_score.disabled
    assert not other.resync.max_runner_up.disabled
    # the notebook export works for resync too
    assert other.resync._notebook_file().getvalue()


def test_missing_trace_file_of_an_alignment_shows_error(jitter_copy, tmp_path):
    path, _ = jitter_copy
    app = ScapyterApp(path)
    set_window(app.resync)
    app.resync.open_output.value = False
    run(app.resync)
    Path(path).unlink()

    fresh = ScapyterApp()
    assert not fresh.project.load(str(tmp_path / "jitter.resync.h5"))
    assert "Trace file for jitter.resync.h5 not found" in fresh.project.error.object
