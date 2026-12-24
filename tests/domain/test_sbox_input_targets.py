"""SboxInput (PT ^ KEY) and InvSboxInput (CT ^ KEY)."""

import numpy as np
import pytest

from scapyter.application.analysis_runner import run_cpa
from scapyter.application.config import TARGETS, CpaConfig, target_options
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from tests.application.test_notebook_export import execute
from tests.conftest import KEY, _write

K = np.frombuffer(KEY, np.uint8)
LEAK = 12
CASES = [("SboxInput", "plaintext", "PT ^ KEY"), ("InvSboxInput", "ciphertext", "CT ^ KEY")]


@pytest.mark.parametrize("name, field, formula", CASES)
def test_formula_and_dropdown_entry(name, field, formula):
    data = np.zeros((256, 16), np.uint8)
    data[:, 3] = np.arange(256)
    for guess in range(256):
        expected = [value ^ guess for value in range(256)]
        np.testing.assert_array_equal(TARGETS[name]().calculate(data, 3, guess), expected)
    assert target_options()[f"{name}: {formula}"] == name


@pytest.mark.parametrize("name, field, formula", CASES)
def test_cpa_finds_the_key_up_to_its_complement(name, field, formula, tmp_path):
    rng = np.random.default_rng(5)
    known = rng.integers(0, 256, (1500, 16), dtype=np.uint8)
    traces = rng.normal(0, 1, (1500, 40)).astype(np.float32)
    traces[:, LEAK : LEAK + 16] += HW[known ^ K].astype(np.float32)
    config = CpaConfig(
        file_path=_write(tmp_path / "t.h5", traces, {field: known}),
        data_source=field,
        target=name,
        byte_locations=(0, 7, 15),
        known_key=KEY.hex(),
        batch_size=100,
    )
    report = run_cpa(config, on_progress=lambda done, total: None)
    for result in report.results:
        key = KEY[result.byte_index]
        at_leak = result.corr_matrix[:, LEAK + result.byte_index]
        # the complement ties in absolute value; only the sign tells them apart
        assert set(np.argsort(-np.abs(at_leak))[:2]) == {key, key ^ 0xFF}
        assert at_leak[key] > 0.7
        assert at_leak[key ^ 0xFF] == pytest.approx(-at_leak[key])
        assert report.known_key_ranks[result.byte_index] in (0, 1)
    notebook = execute(config_to_notebook(config))
    for a, b in zip(notebook["results"], report.results):
        np.testing.assert_allclose(a.corr_matrix, b.corr_matrix)
