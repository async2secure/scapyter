import json
import re

import numpy as np
import pytest

from scapyter.application import custom_targets
from scapyter.application.analysis_runner import run_cpa, run_snr
from scapyter.application.config import TARGETS, CpaConfig, SnrConfig, target_options
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.value_object import Range
from tests.application.test_notebook_export import execute
from tests.conftest import KEY

# same as the built-in SboxOutput, so CPA on aes_file must recover the key
SBOX_COPY = '''
class MySbox(Target):
    """SB(PT ^ KEY), again"""

    def calculate(self, known_data, byte_location, key_guess, meta=None):
        return SBOX[known_data[:, byte_location] ^ key_guess]
'''

OUTPUT = '''
class Output(Target):

    def calculate(self, known_data, byte_location, key_guess, meta=None):
        plaintext_byte = known_data[:, byte_location]
        return plaintext_byte ^ key_guess
'''


@pytest.fixture(autouse=True)
def _forget_custom_targets():
    yield
    for name in list(custom_targets.custom_targets()):
        custom_targets.remove_target(name, save=False)


def test_define_registers_and_lists_target():
    custom = custom_targets.define_target(SBOX_COPY)
    assert custom.name == "MySbox" and custom.formula == "SB(PT ^ KEY), again"
    assert TARGETS["MySbox"] is custom.target_class
    assert target_options()["MySbox: SB(PT ^ KEY), again"] == "MySbox"

    custom_targets.define_target(OUTPUT)
    assert target_options()["Output"] == "Output"  # no docstring: just the name

    custom_targets.remove_target("MySbox")
    assert "MySbox" not in TARGETS
    assert "MySbox" not in "".join(target_options())


@pytest.mark.parametrize(
    "source, message",
    [
        ("", "Write a class"),
        ("class A(Target)\n    pass", "Syntax error on line 1"),
        ("x = 1 / 0", "ZeroDivisionError"),
        ("x = 1", "exactly one subclass of Target (found: none)"),
        (OUTPUT + SBOX_COPY, "found: Output, MySbox"),
        (OUTPUT.replace("Output", "SboxOutput"), "built-in target"),
        (OUTPUT.replace("plaintext_byte ^ key_guess", "(plaintext_byte ^ key_guess) * 0.5"), "must return integers"),
        (OUTPUT.replace("plaintext_byte ^ key_guess", "known_data ^ key_guess"), "one value per trace"),
        (OUTPUT.replace("plaintext_byte ^ key_guess", "plaintext_byte.astype(int) + key_guess"), "0-255"),
        (OUTPUT.replace("known_data[:, byte_location]", "known_data[:, 99]"), "IndexError"),
        ("class A(Target):\n    def __init__(self, k):\n        pass\n" , "without arguments"),
    ],
)
def test_bad_definitions_are_explained_and_not_registered(source, message):
    before = dict(TARGETS)
    with pytest.raises(ValueError, match=re.escape(message)):
        custom_targets.define_target(source)
    assert TARGETS == before


def test_definitions_are_kept_between_sessions(tmp_path):
    custom_targets.define_target(OUTPUT)
    store = custom_targets._store()
    assert [e["name"] for e in json.loads(store.read_text())] == ["Output"]

    custom_targets.remove_target("Output", save=False)  # a new session
    assert "Output" not in TARGETS
    # a saved one that no longer works is reported and kept in the store
    entries = json.loads(store.read_text()) + [{"name": "Broken", "source": "class Broken("}]
    store.write_text(json.dumps(entries))
    problems = custom_targets.load_saved()
    assert "Output" in TARGETS
    assert len(problems) == 1 and problems[0].startswith("Broken: Syntax error")
    custom_targets.define_target(SBOX_COPY)
    names = [e["name"] for e in json.loads(store.read_text())]
    assert sorted(names) == ["Broken", "MySbox", "Output"]


def test_cpa_and_snr_with_custom_target(aes_file):
    custom_targets.define_target(SBOX_COPY)
    common = dict(file_path=aes_file, trace_range=Range(0, 500), byte_locations=(0, 7))
    custom = run_cpa(CpaConfig(**common, target="MySbox"))
    builtin = run_cpa(CpaConfig(**common))
    for got, want in zip(custom.results, builtin.results):
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)
    snr = run_snr(SnrConfig(**common, target="MySbox", known_key=KEY.hex()))
    assert set(snr.snr) == {0, 7}


def test_notebook_defines_custom_target(aes_file):
    custom_targets.define_target(SBOX_COPY)
    config = CpaConfig(
        file_path=aes_file, trace_range=Range(0, 500), byte_locations=(0,), target="MySbox"
    )
    notebook = config_to_notebook(config)
    sources = "\n".join(cell.source for cell in notebook.cells)
    assert "import MySbox" not in sources
    assert "class MySbox(Target):" in sources

    # runs on its own, without the target registered in this process
    custom_targets.remove_target("MySbox", save=False)
    namespace = execute(notebook)
    custom_targets.define_target(SBOX_COPY)
    np.testing.assert_allclose(
        namespace["results"][0].corr_matrix, run_cpa(config).results[0].corr_matrix
    )


def test_gui_tab_adds_target_to_cpa_and_snr(aes_file):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    app = ScapyterApp(aes_file)
    app.__panel__()
    tab = app.custom_targets
    tab.editor.value = "class Bad(Target):\n    pass"
    tab._on_check()
    assert tab.message.alert_type == "danger"
    assert "Bad" not in app.cpa.target.options.values()

    tab.editor.value = OUTPUT
    tab._on_add()
    assert tab.message.alert_type == "success" and "Added target `Output`" in tab.message.object
    assert "Output" in app.cpa.target.options.values()
    assert "Output" in app.snr.target.options.values()
    assert tab.targets.options == ["Output"]

    app.cpa.target.value = "Output"
    tab._on_new()
    tab.targets.value = "Output"
    tab._on_edit()
    assert tab.editor.value == OUTPUT
    tab._on_add()
    assert "Updated target" in tab.message.object

    tab._on_remove()
    assert "Output" not in app.cpa.target.options.values()
    assert app.cpa.target.value == "SboxOutput"
    assert tab.remove_button.disabled

    # a new session (browser tab) defines the saved targets again
    tab.editor.value = SBOX_COPY
    tab._on_add()
    custom_targets.remove_target("MySbox", save=False)
    again = ScapyterApp()
    assert "MySbox" in again.cpa.target.options.values()
