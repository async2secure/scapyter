import asyncio
import io
import json

import nbformat
import numpy as np
import pytest

pytest.importorskip("panel")

from scapyter.application.config import CpaConfig, TvlaConfig
from scapyter.gui.app import ScapyterApp, rank_table
from tests.conftest import KEY


def run(tab):
    asyncio.run(tab._on_run())


def test_app_loads_file_and_fills_ranges(aes_file):
    app = ScapyterApp(aes_file)
    app.__panel__()

    assert app.state.trace_count == 600
    assert app.state.sample_count == 60
    assert app.state.metadata_fields == ["key", "plaintext"]
    assert app.cpa.ranges.trace_end.value == 600
    assert app.viewer.ranges.sample_end.value == 60
    assert "600 traces" in app.project.info.object


def test_bad_path_shows_error(tmp_path):
    app = ScapyterApp()
    app.project.path_input.value = str(tmp_path / "missing.h5")
    app.project._on_load()
    assert app.project.error.visible
    assert not app.state.loaded


def test_running_without_file_shows_error():
    app = ScapyterApp()
    run(app.cpa)
    assert app.cpa.message.visible
    assert app.cpa.message.alert_type == "danger"
    assert "Load a trace file" in app.cpa.message.object


def test_trace_viewer_overlay_then_stacked(aes_file):
    app = ScapyterApp(aes_file)
    viewer = app.viewer
    viewer.first_trace.value = 5
    viewer.trace_count.value = 8
    viewer.ranges.sample_start.value = 10
    viewer.ranges.sample_end.value = 50
    viewer._on_plot()

    assert not viewer.message.visible
    assert len(viewer.lines.source.data["xs"]) == 8
    assert viewer.lines.source.data["xs"][0][0] == 10

    viewer.mode.value = "stacked"  # re-draws without re-reading
    fig = viewer.plot.object
    assert set(fig.yaxis.major_label_overrides.values()) == {str(i) for i in range(5, 13)}


def test_trace_viewer_clamps_to_file_end_and_rejects_bad_range(aes_file):
    viewer = ScapyterApp(aes_file).viewer
    viewer.first_trace.value = 595
    viewer.trace_count.value = 50
    viewer._on_plot()
    assert len(viewer.lines.source.data["xs"]) == 5

    viewer.ranges.sample_end.value = 999
    viewer._on_plot()
    assert viewer.message.visible and viewer.message.alert_type == "danger"


def test_cpa_tab_run_shows_key_and_details(aes_file):
    app = ScapyterApp(aes_file)
    tab = app.cpa
    tab.byte_locations.value = [0, 3]
    tab.known_key.value = KEY.hex()
    run(tab)

    assert not tab.message.visible, tab.message.object
    assert tab.report.recovered_bytes == {0: KEY[0], 3: KEY[3]}
    assert f"{KEY[0]:02X} ·· ·· {KEY[3]:02X}" in tab.results[0].object
    assert "2/2 bytes match" in tab.results[0].object
    assert tab.byte_select.options == [0, 3]
    assert len(tab.detail) == 3

    tab.byte_select.value = 3
    assert "Byte 3" in tab.detail[0].object
    assert not tab.run_button.disabled and tab.cancel_button.disabled


def test_rank_table_columns(aes_file):
    app = ScapyterApp(aes_file)
    app.cpa.byte_locations.value = [1]
    app.cpa.known_key.value = KEY.hex()
    run(app.cpa)
    table = rank_table(app.cpa.report)
    assert list(table.columns) == ["byte", "#1", "#2", "#3", "margin", "known", "rank"]
    assert table.loc[0, "rank"] == 0
    assert table.loc[0, "#1"].startswith(f"{KEY[1]:02X}")


def test_tvla_tab_run(tvla_file):
    app = ScapyterApp(tvla_file)
    tab = app.tvla
    run(tab)
    assert not tab.message.visible, tab.message.object
    assert not tab.report.passed
    assert "Leakage detected" in tab.results[0].object


def test_invalid_fixed_value_is_reported(tvla_file):
    tab = ScapyterApp(tvla_file).tvla
    tab.fixed_value.value = "not hex"
    run(tab)
    assert tab.message.alert_type == "danger"
    assert "hex" in tab.message.object
    assert tab.report is None


def test_cancel_stops_run(tvla_file):
    tab = ScapyterApp(tvla_file).tvla

    def run_then_cancel(config, on_progress):
        on_progress(1, 10)
        tab._on_cancel()
        on_progress(2, 10)
        raise AssertionError("should have been cancelled")

    tab.run_analysis = run_then_cancel
    run(tab)
    assert tab.message.alert_type == "warning"
    assert tab.message.object == "Cancelled."
    assert tab.report is None
    assert not tab.run_button.disabled


def test_analysis_error_is_shown(tvla_file):
    tab = ScapyterApp(tvla_file).tvla

    def boom(config, on_progress):
        raise RuntimeError("disk on fire")

    tab.run_analysis = boom
    run(tab)
    assert tab.message.alert_type == "danger"
    assert "disk on fire" in tab.message.object


def test_save_and_load_config(aes_file, tvla_file):
    app = ScapyterApp(aes_file)
    tab = app.cpa
    tab.byte_locations.value = [4, 2]
    tab.ranges.sample_start.value = 5
    tab.target.value = "InvSboxOutput"

    saved = tab._config_file().getvalue()
    config = CpaConfig.from_dict(json.loads(saved))
    assert config.byte_locations == (2, 4)
    assert config.trace_range is None  # whole file stays portable
    assert config.sample_range.as_tuple == (5, 60)
    assert tab.save_config.filename == "aes_cpa.json"

    # load it into a fresh app pointing at another file: switches file too
    other = ScapyterApp(tvla_file)
    other.cpa.load_config.value = saved.encode()
    assert other.cpa.message.alert_type == "success"
    assert other.state.file_path == aes_file
    assert other.cpa.byte_locations.value == [2, 4]
    assert other.cpa.target.value == "InvSboxOutput"
    assert other.cpa.ranges.sample_start.value == 5


def test_loading_config_into_wrong_tab_is_rejected(aes_file):
    app = ScapyterApp(aes_file)
    app.tvla.load_config.value = CpaConfig(file_path=aes_file).to_json().encode()
    assert app.tvla.message.alert_type == "danger"
    assert "CPA tab" in app.tvla.message.object


def test_export_notebook(tvla_file):
    tab = ScapyterApp(tvla_file).tvla
    tab.threshold.value = 6.0
    data = tab._notebook_file().getvalue()
    notebook = nbformat.reads(data.decode(), as_version=4)
    nbformat.validate(notebook)
    assert "threshold = 6.0" in "".join(c.source for c in notebook.cells)
    assert tab.export_notebook.filename == "tvla_tvla.ipynb"


def test_tvla_group_field_follows_file(aes_file, tvla_file):
    app = ScapyterApp(aes_file)
    assert app.tvla.group_field.options == ["key", "plaintext"]
    assert app.tvla.group_field.value == "plaintext"
    app.project.path_input.value = tvla_file
    app.project._on_load()
    assert app.tvla.group_field.options == ["plaintext"]


def test_cpa_memory_note_has_no_limit(aes_file):
    tab = ScapyterApp(aes_file).cpa
    tab._update_memory_note()
    assert tab.memory_note.object.startswith("Memory ≈")
    assert "limit" not in tab.memory_note.object


def test_key_guesses_input_flows_into_config(aes_file):
    tab = ScapyterApp(aes_file).cpa
    tab.known_key.value = KEY.hex()
    tab.key_guesses.value = "known+3"
    config = tab.config_from_widgets()
    assert config.key_guesses == "known+3"
    assert len(config.guesses_for(0)) == 4

    tab.key_guesses.value = "bogus"
    run(tab)
    assert "Cannot read key guess" in tab.message.object

    other = ScapyterApp(aes_file).cpa
    other.load_config.value = config.to_json().encode()
    assert other.key_guesses.value == "known+3"


def test_progress_status_shows_elapsed_and_eta():
    from scapyter.gui.app import format_duration, progress_status

    assert format_duration(75) == "1:15"
    assert format_duration(3725) == "1:02:05"
    assert progress_status(0.0, 3) == "0% · elapsed 0:03 · ETA estimating…"
    # a quarter done in 30 s -> 90 s left
    assert progress_status(0.25, 30) == "25% · elapsed 0:30 · ETA 1:30"


def test_progress_text_updates_while_running(aes_file, monkeypatch):
    import scapyter.gui.app as app_module

    tab = ScapyterApp(aes_file).tvla
    tab._set_running(True)
    assert tab.progress_text.visible
    monkeypatch.setattr(app_module.time, "monotonic", lambda: tab._started + 20)
    tab._fraction = 0.5
    tab._sync_progress()
    assert tab.progress_text.object == "50% · elapsed 0:20 · ETA 0:20"
    tab._set_running(False)
    assert not tab.progress_text.visible


def test_known_key_entered_after_the_run_redraws_results(aes_file):
    app = ScapyterApp(aes_file)
    tab = app.cpa
    tab.byte_locations.value = [0, 3]
    run(tab)
    assert "match the known key" not in tab.results[0].object
    assert "known" not in tab.results[1].object.columns
    tab.byte_select.value = 3
    assert "green = known key" not in tab.detail[0].object

    tab.known_key.value = KEY.hex()  # no new run
    assert not tab.message.visible, tab.message.object
    assert tab.report.config.known_key == KEY.hex()  # saved results carry it
    assert "2/2 bytes match" in tab.results[0].object
    assert tab.results[1].object["rank"].tolist() == [0, 0]
    assert tab.byte_select.value == 3  # the shown byte stays
    assert "green = known key" in tab.detail[0].object

    wrong = bytes([KEY[0] ^ 1]) + KEY[1:]
    tab.known_key.value = wrong.hex()
    assert "1/2 bytes match" in tab.results[0].object

    tab.known_key.value = "abcd"  # wrong length: the results keep the last key
    assert tab.message.alert_type == "warning"
    assert "16 bytes" in tab.message.object
    assert "1/2 bytes match" in tab.results[0].object

    tab.known_key.value = ""  # cleared
    assert "match the known key" not in tab.results[0].object


def test_known_key_change_needs_a_run_when_guesses_depend_on_it(aes_file):
    app = ScapyterApp(aes_file)
    tab = app.cpa
    tab.byte_locations.value = [0]
    tab.known_key.value = KEY.hex()
    tab.key_guesses.value = "known+3"
    run(tab)
    assert tab.report is not None, tab.message.object
    tab.known_key.value = bytes(16).hex()
    assert tab.message.alert_type == "warning"
    assert "run again" in tab.message.object
    assert tab.report.config.known_key == KEY.hex()


def test_key_bytes_can_be_stepped_with_arrows_and_stacked(aes_file):
    app = ScapyterApp(aes_file)
    tab = app.cpa
    view = tab.view
    tab.byte_locations.value = [0, 3, 7]
    tab.known_key.value = KEY.hex()
    run(tab)
    assert view.byte_select.value == 0
    assert view.previous_byte.disabled and not view.next_byte.disabled

    view.next_byte.clicks += 1
    assert view.byte_select.value == 3 and "Byte 3" in view.detail[0].object
    assert not view.previous_byte.disabled
    view.next_byte.clicks += 1
    assert view.byte_select.value == 7 and view.next_byte.disabled
    view.step_byte(1)  # past the end: stays
    assert view.byte_select.value == 7
    view.previous_byte.clicks += 1
    assert view.byte_select.value == 3

    view.layout.value = "stacked"
    assert not view.byte_select.visible and not view.next_byte.visible
    assert len(view.detail) == 2
    fig = view.detail[1].object
    assert "all bytes (stacked)" in fig.title.text
    assert sorted(fig.yaxis[0].major_label_overrides.values()) == ["0", "3", "7"]
    labels = set(fig.renderers[0].data_source.data["label"])
    assert "byte 7: best 0x%02X" % KEY[7] in labels
    assert "byte 0: other guesses" in labels

    view.layout.value = "single"
    assert view.byte_select.visible and "Byte 3" in view.detail[0].object


def test_loading_a_file_is_announced(aes_file, tmp_path, monkeypatch):
    from scapyter.gui import app as gui

    shown = []
    monkeypatch.setattr(gui, "notify", shown.append)
    project = ScapyterApp().project

    assert not project.load(str(tmp_path / "missing.h5"))
    assert shown == [] and project.error.visible

    assert project.load(aes_file)
    assert shown == ["Loaded aes.h5: 600 traces × 60 samples"]
    assert not project.error.visible

    # opening the same file again after a failed attempt clears the error too
    project.path_input.value = str(tmp_path / "missing.h5")
    project._on_load()
    assert project.load(aes_file)
    assert len(shown) == 2
    assert not project.error.visible
    assert project.path_input.value == aes_file
