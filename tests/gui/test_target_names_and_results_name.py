"""Target names follow the known data; results are named after the analysis."""

import asyncio
import shutil
from pathlib import Path

import pytest

pytest.importorskip("panel")

from scapyter.application import custom_targets
from scapyter.application.config import (
    KEYED_TARGETS,
    SAME_TARGETS,
    TARGETS,
    ChosenConfig,
    ChosenGroup,
    CpaConfig,
    SnrConfig,
    TvlaConfig,
    target_formula,
    target_options,
)
from scapyter.application.results_io import load_report
from scapyter.application.results_name import TARGET_TAGS, free_path, results_name
from scapyter.domain.value_object import Range
from scapyter.gui.app import ScapyterApp
from tests.conftest import KEY


def run(tab):
    asyncio.run(tab._on_run())
    assert tab.message.alert_type != "danger" or not tab.message.visible, tab.message.object


@pytest.fixture
def app(aes_file, tmp_path):
    app = ScapyterApp(str(shutil.copy(aes_file, tmp_path / "aes.h5")))
    app.cpa.byte_locations.value = [0, 1]
    return app


# -- target names -------------------------------------------------------- #
def test_formulas_use_the_known_data_field():
    f = lambda name: target_formula(name, "f1_block_input")  # noqa: E731
    assert f("SboxOutput") == "SB(f1_block_input ^ KEY)"
    assert f("SboxInput") == f("InvSboxInput") == "f1_block_input ^ KEY"
    assert f("InvSboxPreviousTraceHD") == (
        "ISB(f1_block_input ^ KEY) ^ ISB(f1_block_input_prev ^ KEY)"
        "   [f1_block_input_prev = previous trace]"
    )
    assert f("DecryptLastRoundHD") == target_formula("DecryptLastRoundHD")  # BO is fixed


def test_options_list_the_same_operation_once():
    options = target_options(include_keyed=True, data_field="temp")
    assert len(set(options)) == len(options)
    assert set(options.values()) == (set(TARGETS) | set(KEYED_TARGETS)) - set(SAME_TARGETS)
    operations = [label.split(": ", 1)[1] for label in options if ": " in label]
    assert len(set(operations)) == len(operations)


def test_dropdowns_follow_the_known_data(app):
    for tab in (app.cpa, app.snr):
        for field in ("ciphertext", "plaintext"):
            tab.data_source.select.value = field
            labels = {value: label for label, value in tab.target.options.items()}
            assert labels["SboxOutput"] == f"SboxOutput: SB({field} ^ KEY)"
            assert labels["SboxInput"] == f"SboxInput: {field} ^ KEY"
            assert "InvSboxInput" not in labels
        tab.target.value = "InvSboxOutput"
        tab.data_source.select.value = "ciphertext"
        assert tab.target.value == "InvSboxOutput"  # the choice is kept
    assert "DecryptRound13HD" in app.cpa.target.options.values()
    assert "DecryptRound13HD" not in app.snr.target.options.values()


def test_config_with_the_merged_target_still_opens(app):
    config = CpaConfig(app.state.file_path, data_source="ciphertext", target="InvSboxInput")
    app.cpa.set_config(config)
    assert app.cpa.target.value == "SboxInput"
    assert app.cpa.data_source.value == "ciphertext"


def test_custom_formula_is_left_alone(monkeypatch):
    monkeypatch.setitem(TARGETS, "Mine", TARGETS["SboxOutput"])
    monkeypatch.setitem(custom_targets.TARGET_FORMULAS, "Mine", "my PT trick")
    assert target_options(data_field="temp")["Mine: my PT trick"] == "Mine"


# -- results name -------------------------------------------------------- #
def test_results_names():
    file = "/data/card A.sx"
    part = dict(trace_range=Range(0, 10000), sample_range=Range(500, 2000))
    end = "_traces0-10000_samples500-2000.h5"
    cases = [
        (CpaConfig(file, data_source="f1_block_input", **part), "cpa_SB-f1_block_input_HW"),
        (CpaConfig(file, target="InvSboxInput", data_source="ciphertext",
                   leakage_function="Value", **part), "cpa_XORKEY-ciphertext_Value"),
        (SnrConfig(file, known_key=KEY.hex(), **part), "snr_SB-plaintext_Value"),
        (TvlaConfig(file, group_field="rand", **part), "tvla_by-rand"),
        (ChosenConfig(file, **part), "chosen_plaintext-plaintext"),
    ]
    for config, model in cases:
        assert results_name(config, 20000, 5000) == f"card A_{model}{end}"
    whole = results_name(CpaConfig(file), 20000, 5000)
    assert whole.endswith("_traces0-20000_samples0-5000.h5")
    groups = (ChosenGroup((0,), Range(100, 200)), ChosenGroup((1,), Range(300, 400)))
    assert "_traces100-400_" in results_name(ChosenConfig(file, groups=groups), 20000, 5000)
    assert set(TARGET_TAGS) == (set(TARGETS) | set(KEYED_TARGETS)) - set(SAME_TARGETS)


def test_free_path(tmp_path):
    path = tmp_path / "a.h5"
    assert free_path(path) == path
    path.touch()
    (tmp_path / "a_2.h5").touch()
    assert free_path(path) == tmp_path / "a_3.h5"


def test_each_run_suggests_its_own_name(app, tmp_path):
    tab = app.cpa
    n, m = app.state.trace_count, app.state.sample_count
    run(tab)
    first = tmp_path / f"aes_cpa_SB-plaintext_HW_traces0-{n}_samples0-{m}.h5"
    assert tab.results_path.value == str(first)
    tab._on_save_results()
    tab._on_save_results()  # the same results again: same file
    assert list(tmp_path.glob("*_cpa_*")) == [first]

    # changing the form does not rename the results that are shown
    tab.leakage_function.value = "Value"
    assert tab.results_path.value == str(first)
    run(tab)
    assert "_SB-plaintext_Value_" in tab.results_path.value

    tab.leakage_function.value = "HammingWeight"
    run(tab)
    assert tab.results_path.value == str(first.with_name(first.stem + "_2.h5"))


def test_a_name_from_the_user_is_kept(app, tmp_path):
    tab = app.cpa
    tab.results_path.value = str(tmp_path / "mine.h5")
    run(tab)
    assert tab.results_path.value == str(tmp_path / "mine.h5")
    tab.results_path.value = ""  # cleared: suggestions are back
    run(tab)
    assert "_cpa_SB-plaintext_HW_" in tab.results_path.value


def test_run_after_loading_does_not_reuse_the_loaded_file(app, tmp_path):
    tab = app.cpa
    run(tab)
    tab.results_path.value = str(tmp_path / "old.h5")
    tab._on_save_results()
    tab._on_load_results()
    assert tab.results_path.value == str(tmp_path / "old.h5")
    before = Path(tmp_path / "old.h5").read_bytes()
    tab.leakage_function.value = "Value"
    run(tab)
    tab._on_save_results()
    assert "_SB-plaintext_Value_" in tab.results_path.value
    assert Path(tmp_path / "old.h5").read_bytes() == before
    assert load_report(tab.results_path.value).config.leakage_function == "Value"


@pytest.mark.parametrize("accept", [True, False])
def test_save_as(app, tmp_path, monkeypatch, accept):
    tab = app.cpa
    run(tab)
    suggested = tab.results_path.value
    picked = suggested if accept else str(tmp_path / "picked.h5")

    async def pick_file(mode, title, start, types, fallback=None):
        assert start == suggested
        return picked

    monkeypatch.setattr("scapyter.gui.app.pick_file", pick_file)
    asyncio.run(tab._on_save_results_as())
    assert Path(picked).exists()
    tab.leakage_function.value = "Value"
    run(tab)
    assert ("_Value_" in tab.results_path.value) == accept  # a picked name is kept
