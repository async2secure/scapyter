import asyncio
import shutil
import sys
from pathlib import Path

import pytest

from scapyter.gui import native_dialog
from scapyter.gui.native_dialog import NoNativeDialog, choose_file, dialog_command

TYPES = [("Results files", ["*.h5", "*.hdf5"]), ("All files", ["*"])]


@pytest.fixture
def dialogs_on(monkeypatch):
    monkeypatch.setenv("SCAPYTER_NATIVE_DIALOGS", "1")
    monkeypatch.setenv("DISPLAY", ":0")


def test_switched_off_or_without_display_is_unavailable(monkeypatch, dialogs_on):
    monkeypatch.setattr(sys, "platform", "linux")
    assert native_dialog.available() or not (shutil.which("zenity") or native_dialog._has_tk())
    monkeypatch.setenv("SCAPYTER_NATIVE_DIALOGS", "0")
    assert not native_dialog.available()
    monkeypatch.setenv("SCAPYTER_NATIVE_DIALOGS", "1")
    monkeypatch.delenv("DISPLAY")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert not native_dialog.available()
    with pytest.raises(NoNativeDialog):
        asyncio.run(choose_file("open"))


def _only(monkeypatch, tool):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == tool else None)


def test_zenity_command(monkeypatch, tmp_path):
    _only(monkeypatch, "zenity")
    command = dialog_command("save", "Save results", tmp_path / "a_results.h5", TYPES)
    assert command[:3] == ["zenity", "--file-selection", "--title=Save results"]
    assert f"--filename={tmp_path / 'a_results.h5'}" in command
    assert "--save" in command
    assert "--file-filter=Results files | *.h5 *.hdf5" in command
    opened = dialog_command("open", "Load", tmp_path, TYPES)
    assert f"--filename={tmp_path}/" in opened and "--save" not in opened


def test_kdialog_and_tk_commands(monkeypatch, tmp_path):
    _only(monkeypatch, "kdialog")
    command = dialog_command("open", "Load", tmp_path, TYPES)
    assert command[:4] == ["kdialog", "--title", "Load", "--getopenfilename"]
    assert command[-1] == "*.h5 *.hdf5|Results files\n*|All files"

    _only(monkeypatch, None)
    command = dialog_command("save", "Save", tmp_path / "r.h5", TYPES)
    assert command[0] == sys.executable and command[3:7] == ["save", "Save", str(tmp_path), "r.h5"]
    with pytest.raises(ValueError):
        dialog_command("delete", "x", tmp_path, TYPES)


@pytest.mark.parametrize(
    "script, expected",
    [
        ("print('/data/run_results.h5')", "/data/run_results.h5"),
        ("import sys; sys.exit(1)", None),  # cancelled
        ("print('', end='')", None),  # Tk: cancelled
    ],
)
def test_choose_file_reads_the_chosen_path(monkeypatch, dialogs_on, script, expected):
    monkeypatch.setattr(native_dialog, "available", lambda: True)
    monkeypatch.setattr(native_dialog, "dialog_command", lambda *a: [sys.executable, "-c", script])
    assert asyncio.run(choose_file("open")) == expected


def test_failing_dialog_is_reported(monkeypatch):
    monkeypatch.setattr(native_dialog, "available", lambda: True)
    monkeypatch.setattr(
        native_dialog,
        "dialog_command",
        lambda *a: [sys.executable, "-c", "import sys; sys.stderr.write('no display'); sys.exit(5)"],
    )
    with pytest.raises(NoNativeDialog, match="no display"):
        asyncio.run(choose_file("open"))


# -- in the GUI ---------------------------------------------------------- #
@pytest.fixture
def saved_results(aes_file, tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    copy = str(shutil.copy(aes_file, tmp_path / "aes.h5"))
    app = ScapyterApp(copy)
    app.cpa.byte_locations.value = [0, 1]
    asyncio.run(app.cpa._on_run())
    app.cpa._on_save_results()
    return Path(app.cpa.results_path.value), app


def _fake_dialog(monkeypatch, answer, calls):
    async def choose(mode, **kwargs):
        calls.append((mode, kwargs))
        return answer

    monkeypatch.setattr(native_dialog, "choose_file", choose)


def test_browse_results_with_desktop_dialog(monkeypatch, saved_results):
    from scapyter.gui.app import ScapyterApp

    saved, _ = saved_results
    calls = []
    _fake_dialog(monkeypatch, str(saved), calls)
    fresh = ScapyterApp()
    asyncio.run(fresh.cpa._on_browse_results())
    assert calls[0][0] == "open" and calls[0][1]["file_types"][0][0] == "Results files"
    assert fresh.cpa.results_path.value == str(saved)
    assert fresh.cpa.message.alert_type == "success", fresh.cpa.message.object
    assert fresh.cpa.report is not None and not fresh.cpa.browse_results.disabled

    # cancelling changes nothing
    _fake_dialog(monkeypatch, None, calls)
    asyncio.run(fresh.cpa._on_browse_results())
    assert fresh.cpa.results_path.value == str(saved)


def test_browse_results_falls_back_to_in_app_browser(saved_results):
    from scapyter.gui.app import ScapyterApp

    saved, _ = saved_results
    fresh = ScapyterApp(str(saved.with_name("aes.h5")))
    tab = fresh.cpa
    asyncio.run(tab._on_browse_results())  # dialogs are off in tests
    assert tab.results_browser_panel.visible
    assert tab.results_browser.folder == saved.parent
    names = list(tab.results_browser.entries.options)
    assert f"📄 {saved.name}" in names
    tab.results_browser.entries.value = [str(saved)]
    assert not tab.results_browser_panel.visible
    assert tab.message.alert_type == "success" and tab.report is not None


def test_save_results_as(monkeypatch, saved_results, tmp_path):
    from scapyter.application.results_io import load_report

    _, app = saved_results
    calls = []
    _fake_dialog(monkeypatch, str(tmp_path / "picked"), calls)
    assert not app.cpa.save_results_as.disabled
    asyncio.run(app.cpa._on_save_results_as())
    assert calls[0][0] == "save"
    assert app.cpa.results_path.value == str(tmp_path / "picked.h5")  # .h5 added
    assert load_report(tmp_path / "picked.h5").recovered_bytes == app.cpa.report.recovered_bytes


def test_browse_trace_file_with_desktop_dialog(monkeypatch, aes_file):
    from scapyter.gui.app import ScapyterApp

    calls = []
    _fake_dialog(monkeypatch, aes_file, calls)
    app = ScapyterApp()
    asyncio.run(app.project._on_browse())
    assert app.state.file_path == aes_file
    assert calls[0][1]["file_types"][0][0] == "Trace files"
    assert not app.project.browser_panel.visible
