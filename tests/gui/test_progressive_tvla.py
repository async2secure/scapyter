import asyncio

import pytest

pytest.importorskip("panel")

from bokeh.models import ColumnDataSource

from scapyter.gui.app import ScapyterApp


def test_progressive_run_save_and_load(tvla_file, tmp_path):
    tab = ScapyterApp(tvla_file).tvla
    asyncio.run(tab._on_run())
    assert len(tab.results) == 2  # off by default: summary and t-scores only

    note = tab.memory_note.object
    tab.step_size.value = 1
    assert tab.memory_note.object != note
    tab.step_size.value = 100
    asyncio.run(tab._on_run())
    assert not tab.message.visible, tab.message.object
    assert "first above the threshold at" in tab.results[0].object
    source = tab.results[2].object.select_one({"type": ColumnDataSource})
    assert list(source.data["traces"]) == [100, 200, 300, 400]

    tab.results_path.value = str(tmp_path / "r.h5")
    tab._on_save_results()
    other = ScapyterApp(tvla_file).tvla
    other.results_path.value = str(tmp_path / "r.h5")
    other._on_load_results()
    assert other.message.alert_type == "success", other.message.object
    assert other.step_size.value == 100
    assert len(other.results) == 3
