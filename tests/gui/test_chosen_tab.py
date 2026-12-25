import asyncio
import json

import pandas as pd
import pytest

pytest.importorskip("panel")

from scapyter.application.config import ChosenConfig
from scapyter.gui.app import ScapyterApp, _parse_byte_list
from scapyter.gui.recent_files import load_recent


def run(tab):
    asyncio.run(tab._on_run())


@pytest.fixture
def app(example_chosen_file):
    app = ScapyterApp(example_chosen_file)
    app.chosen.ranges.sample_end.value = 25
    return app


def test_blocks_detected_on_load(app):
    table = app.chosen.groups.value
    assert len(table) == 16
    assert table.iloc[3].tolist() == ["3", 300, 400]
    assert "Detected 16 block(s)" in app.chosen.groups_note.object


def test_run_with_key_from_file(app):
    tab = app.chosen
    assert not tab.known_key.from_file.disabled
    tab.known_key.from_file.clicks += 1
    assert tab.known_key.value == "5f82c2d9cfeb0fa321d7d982f8bd1045"

    run(tab)
    assert not tab.message.visible, tab.message.object
    summary = tab.results[0].object
    assert "16/16 bytes match" in summary
    assert "Expected K0 (the master key)" in summary
    assert list(tab.results[1].object.columns[:2]) == ["byte", "traces"]
    assert tab.results[1].object.loc[5, "traces"] == "500–600"
    assert "Σ|correlation|" in tab.view.detail[1].object.title.text


def test_mode_switch_redetects_and_shows_round_key(app):
    tab = app.chosen
    assert not tab.round_key.visible
    tab.mode.value = "chosen_plaintext_round2"
    assert tab.round_key.visible
    assert tab.round_key.label == "Round key K0 (hex)"
    # one varying plaintext byte reaches a whole column of round 1
    assert app.chosen.groups.value.iloc[0]["bytes"] == "0 1 2 3"

    run(tab)  # no round key given
    assert tab.message.alert_type == "danger"
    assert "needs round_key (K0)" in tab.message.object


def test_edited_table_is_kept_when_mode_changes(app):
    tab = app.chosen
    tab.groups.value = pd.DataFrame(
        [{"bytes": "4, 5", "first trace": 400, "end trace": 600}]
    )
    tab.mode.value = "chosen_ciphertext"
    assert len(tab.groups.value) == 1
    config = tab.config_from_widgets()
    assert config.groups[0].byte_locations == (4, 5)

    tab.detect_button.clicks += 1  # explicit re-detect replaces the edit
    # random ciphertexts: a single block from which every byte is attackable
    assert tab.groups.value.iloc[0].tolist() == [" ".join(map(str, range(16))), 0, 1600]


def test_add_and_remove_groups(app):
    tab = app.chosen
    tab._on_add()
    assert len(tab.groups.value) == 17
    assert tab.groups.value.iloc[-1].tolist() == ["", 1599, 1600]
    tab.groups.selection = [0, 16]
    tab._on_remove()
    assert len(tab.groups.value) == 15
    assert tab.groups.value.iloc[0]["bytes"] == "1"


def test_empty_rows_are_ignored_and_bad_bytes_reported(app):
    tab = app.chosen
    tab._on_add()
    assert len(tab.table_groups()) == 16

    tab.groups.value = pd.DataFrame([{"bytes": "x y", "first trace": 0, "end trace": 10}])
    run(tab)
    assert tab.message.alert_type == "danger"
    assert "numbers 0-15" in tab.message.object


def test_parse_byte_list():
    assert _parse_byte_list("0 4, 8  0xc") == (0, 4, 8, 12)


def test_save_and_load_config_restores_groups(app, example_chosen_file):
    tab = app.chosen
    tab.groups.value = pd.DataFrame([{"bytes": "7", "first trace": 700, "end trace": 800}])
    saved = json.loads(tab._config_file().getvalue())
    assert saved["groups"] == [{"byte_locations": [7], "trace_range": [700, 800]}]

    other = ScapyterApp(example_chosen_file)
    other.chosen.load_config.value = json.dumps(saved).encode()
    assert other.chosen.groups.value.iloc[0].tolist() == ["7", 700, 800]
    assert "loaded from the config" in other.chosen.groups_note.object


def test_config_without_groups_redetects(app, example_chosen_file):
    config = ChosenConfig(file_path=example_chosen_file, sample_range=(0, 25))
    app.chosen.groups.value = pd.DataFrame([{"bytes": "1", "first trace": 0, "end trace": 9}])
    app.chosen.set_config(config)
    assert len(app.chosen.groups.value) == 16


def test_file_without_chosen_blocks_explains(aes_file):
    app = ScapyterApp(aes_file)
    app.chosen.mode.value = "chosen_ciphertext"  # aes_file has no ciphertext
    assert "no `ciphertext` metadata" in app.chosen.groups_note.object
    assert len(app.chosen.groups.value) == 0


# --------------------------------------------------------------------------- #
# File selection
# --------------------------------------------------------------------------- #
def test_browser_opens_in_typed_folder_and_loads_on_click(example_chosen_file, aes_file, tmp_path):
    from pathlib import Path

    app = ScapyterApp()
    project = app.project
    project.path_input.value = example_chosen_file
    project._toggle_browser()
    browser = project.browser
    assert project.browser_panel.visible
    assert browser.folder == Path(example_chosen_file).parent
    labels = list(browser.entries.options)
    assert "📄 aes128_perbyte.h5" in labels
    assert not any(label.endswith(".ipynb") for label in labels)  # trace files only

    browser.show_all.value = True
    assert any(label.endswith(".ipynb") for label in browser.entries.options)

    # navigate: up, then into a folder by clicking it
    browser.up_button.clicks += 1
    assert browser.folder == Path(example_chosen_file).parent.parent
    browser.entries.value = [str(Path(example_chosen_file).parent)]
    assert browser.folder == Path(example_chosen_file).parent

    browser.entries.value = [example_chosen_file]  # click a file -> load
    assert app.state.file_path == example_chosen_file
    assert not project.browser_panel.visible


def test_browser_reports_unreadable_folder(tmp_path):
    app = ScapyterApp()
    browser = app.project.browser
    before = browser.folder
    browser.open_folder(tmp_path / "missing")
    assert "Cannot open" in browser.message.object
    assert browser.folder == before

    (tmp_path / "notes.txt").write_text("x")
    browser.open_folder(tmp_path)
    assert "No trace files here" in browser.message.object


def test_recent_files_are_remembered_and_selectable(example_chosen_file, aes_file):
    app = ScapyterApp(aes_file)
    app.project.load(example_chosen_file)
    assert load_recent()[:2] == [example_chosen_file, aes_file]

    fresh = ScapyterApp()
    assert set(fresh.project.recent.options.values()) >= {aes_file, example_chosen_file}
    fresh.project.recent.value = aes_file
    assert fresh.state.file_path == aes_file
    assert fresh.project.recent.value == ""  # reset after loading


def test_loading_config_updates_file_info(aes_file, tvla_file):
    app = ScapyterApp(tvla_file)
    from scapyter.application.config import CpaConfig

    app.cpa.load_config.value = CpaConfig(file_path=aes_file).to_json().encode()
    assert app.project.path_input.value == aes_file
    assert "600 traces" in app.project.info.object


def test_master_key_entered_after_the_run_redraws_results(app):
    tab = app.chosen
    run(tab)
    assert "match the known key" not in tab.results[0].object
    tab.known_key.from_file.clicks += 1  # no new run
    assert not tab.message.visible, tab.message.object
    assert "16/16 bytes match" in tab.results[0].object
    assert "Expected K0 (the master key)" in tab.results[0].object


def test_known_data_field_follows_mode_and_can_be_changed(app):
    tab = app.chosen
    assert tab.data_source.value == "plaintext"
    assert "key" in tab.data_source.options  # any 16-byte field is offered
    assert tab.build_config(file_path="x.h5").data_source is None  # mode default

    tab.mode.value = "chosen_ciphertext"
    assert tab.data_source.value == "ciphertext"

    tab.data_source.value = "plaintext"  # re-detects with the chosen field
    assert len(tab.groups.value) == 16
    config = tab.build_config(file_path="x.h5")
    assert config.data_source == "plaintext" and config.data_field == "plaintext"

    tab.mode.value = "chosen_plaintext"
    tab.apply_config(config)
    assert tab.mode.value == "chosen_ciphertext" and tab.data_source.value == "plaintext"
