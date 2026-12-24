import asyncio

import pytest

pytest.importorskip("panel")

from scapyter.gui.app import ScapyterApp
from tests.application.test_metadata_fields import N, custom_file  # noqa: F401 (fixture)
from tests.conftest import KEY


def test_known_data_lists_fields_that_fit(custom_file):  # noqa: F811
    app = ScapyterApp(custom_file)
    known = app.cpa.data_source
    assert known.select.options == ["plaintext", "block2", "wide"]
    assert known.select.value == "plaintext"
    assert "`trace_id` has one value per trace" in known.note.object
    assert "`wide`" not in known.note.object  # int16 type fits; its values are checked at run time

    # all 16 bytes need 16 columns, so the 8-byte nonce is out
    assert "nonce" not in known.select.options
    app.cpa.byte_locations.value = [0, 7]
    assert "nonce" in known.select.options
    app.cpa.target.value = "ShiftRowsInvSboxXor"  # whole block again
    assert "nonce" not in known.select.options

    app.cpa.target.value = "SboxOutput"
    app.cpa.byte_locations.value = list(range(16))
    known.select.value = "block2"
    app.cpa.ranges.sample_start.value, app.cpa.ranges.sample_end.value = 10, 26
    asyncio.run(app.cpa._on_run())
    assert app.cpa.report is not None, app.cpa.message.object
    assert app.cpa.report.config.data_source == "block2"
    assert bytes(app.cpa.report.recovered_bytes[b] for b in range(16)) == KEY

    # a config naming the field round-trips through the form
    app.cpa.set_config(app.cpa.report.config)
    assert app.cpa.data_source.value == "block2"

    # a field the file can't use fails with an explanation
    known.value = "wide"
    asyncio.run(app.cpa._on_run())
    assert app.cpa.message.alert_type == "danger"
    assert "values 300..300" in app.cpa.message.object


def test_snr_tab_uses_the_same_picker(custom_file):  # noqa: F811
    app = ScapyterApp(custom_file)
    tab = app.snr
    tab.data_source.select.value = "block2"
    tab.known_key.value = KEY.hex()
    tab.byte_locations.value = [4]
    tab.leakage_function.value = "HammingWeight"
    asyncio.run(tab._on_run())
    assert tab.report.peak(4)[0] == 14


def test_metadata_inspector(custom_file):  # noqa: F811
    app = ScapyterApp(custom_file)
    inspector = app.metadata
    table = inspector.summary[1].object.set_index("field")
    assert table.loc["plaintext", "stored as"] == "plain_text"
    assert table.loc["nonce", "varying columns"] == "2"
    assert table.loc["wide", "distinct rows"] == "1"
    assert table.loc["plaintext", "known data (16 bytes)"] == "yes"
    assert table.loc["trace_id", "known data (16 bytes)"].startswith("no:")
    assert table.loc["trace_id", "range"] == f"0 – {N - 1}"

    values = inspector.values[0].object
    assert list(values["trace"]) == list(range(10))
    assert len(values["plaintext"][0].split()) == 16

    inspector.view_start.value = N - 3  # clipped at the end of the file
    assert list(inspector.values[0].object["trace"]) == [N - 3, N - 2, N - 1]

    inspector.scan_start.value, inspector.scan_count.value = 100, 50
    inspector.scan()
    assert "traces 100–150" in inspector.summary[0].object
    assert inspector.summary[1].object.set_index("field").loc["trace_id", "range"] == "100 – 149"


def test_inspector_without_a_file():
    app = ScapyterApp()
    assert "No file loaded" in app.metadata.summary[0].object
    assert app.cpa.data_source.select.options == ["plaintext", "ciphertext"]


def test_target_dropdown_shows_each_operation(custom_file):  # noqa: F811
    from scapyter.application.config import KEYED_TARGETS, TARGET_FORMULAS, TARGETS

    # a new target needs its formula
    assert set(TARGET_FORMULAS) == set(TARGETS) | set(KEYED_TARGETS)
    app = ScapyterApp(custom_file)
    labels = {value: label for label, value in app.cpa.target.options.items()}
    assert labels["ShiftRowsInvSboxXor"] == (
        "ShiftRowsInvSboxXor: SR(plaintext) ^ ISB(plaintext ^ KEY)"
    )
    app.cpa.target.value = "ShiftRowsInvSboxXor"
    assert app.cpa.target.value == "ShiftRowsInvSboxXor"  # configs keep the name
