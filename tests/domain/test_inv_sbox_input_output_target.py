"""InvSboxInputOutputHammingDistance: (CT ^ KEY) ^ ISB(CT ^ KEY)."""

import numpy as np

from scapyter.application.analysis_runner import run_cpa
from scapyter.application.config import CpaConfig, target_options
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import INV_SBOX
from scapyter.domain.targets.targets import InvSboxInputOutputHammingDistance
from tests.application.test_notebook_export import execute
from tests.conftest import KEY, _write

NAME = "InvSboxInputOutputHammingDistance"
K = np.frombuffer(KEY, np.uint8)


def test_formula_for_every_input_and_guess():
    data = np.zeros((256, 16), np.uint8)
    data[:, 3] = np.arange(256)
    target = InvSboxInputOutputHammingDistance()
    for guess in range(256):
        expected = [(ct ^ guess) ^ int(INV_SBOX[ct ^ guess]) for ct in range(256)]
        np.testing.assert_array_equal(target.calculate(data, 3, guess), expected)


def test_cpa_recovers_the_key_and_exports_a_working_notebook(tmp_path):
    rng = np.random.default_rng(5)
    ciphertext = rng.integers(0, 256, (1500, 16), dtype=np.uint8)
    state = ciphertext ^ K
    traces = rng.normal(0, 1, (1500, 40)).astype(np.float32)
    traces[:, 12:28] += HW[state ^ INV_SBOX[state]].astype(np.float32)
    config = CpaConfig(
        file_path=_write(tmp_path / "t.h5", traces, {"ciphertext": ciphertext}),
        data_source="ciphertext",
        target=NAME,
        byte_locations=(0, 7, 15),
        known_key=KEY.hex(),
        batch_size=100,
    )
    report = run_cpa(config, lambda done, total: None)
    assert report.known_key_ranks == {0: 0, 7: 0, 15: 0}
    notebook = execute(config_to_notebook(config))
    for a, b in zip(notebook["results"], report.results):
        np.testing.assert_allclose(a.corr_matrix, b.corr_matrix)


def test_selectable_with_its_formula():
    assert target_options()[f"{NAME}: (CT ^ KEY) ^ ISB(CT ^ KEY)"] == NAME
