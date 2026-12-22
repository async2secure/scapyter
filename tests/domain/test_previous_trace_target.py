"""InvSboxPreviousTraceHD: ISB(CT ^ KEY) ^ ISB(CT of the previous trace ^ KEY)."""

from dataclasses import replace

import numpy as np
import pytest

from scapyter.application import custom_targets
from scapyter.application.analysis_runner import run_cpa, run_snr
from scapyter.application.config import CpaConfig, SnrConfig, target_options
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.repository.previous_trace_reader import PreviousTraceReader
from scapyter.domain.targets.constants.sbox_values import INV_SBOX
from scapyter.domain.targets.targets import InvSboxPreviousTraceHD
from scapyter.domain.value_object import Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncAlignment,
    ResyncedReader,
)
from tests.application.test_notebook_export import execute
from tests.conftest import KEY, _write

N, SAMPLES, LEAK = 1500, 40, 12
K = np.frombuffer(KEY, np.uint8)
FIRST_PREVIOUS = np.arange(16, dtype=np.uint8)  # stands in before the file's first trace


def quiet(done, total):
    pass


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    ciphertext = rng.integers(0, 256, (N, 16), dtype=np.uint8)
    previous = np.vstack([FIRST_PREVIOUS, ciphertext[:-1]])
    delta = INV_SBOX[ciphertext ^ K] ^ INV_SBOX[previous ^ K]
    traces = rng.normal(0, 1, (N, SAMPLES)).astype(np.float32)
    traces[:, LEAK : LEAK + 16] += HW[delta].astype(np.float32)
    return traces, ciphertext, previous, delta


@pytest.fixture(scope="module")
def path(data, tmp_path_factory):
    traces, ciphertext, *_ = data
    folder = tmp_path_factory.mktemp("pipeline")
    return _write(folder / "pipeline.h5", traces, {"ciphertext": ciphertext})


@pytest.fixture
def config(path):
    return CpaConfig(
        file_path=path,
        data_source="ciphertext",
        target="InvSboxPreviousTraceHD",
        byte_locations=(0, 7, 15),
        known_key=KEY.hex(),
        batch_size=100,
    )


def legacy(hex_text, byte_position, guess):
    """The model this target was ported from, as it was."""
    s2 = INV_SBOX[hex_text[:, byte_position] ^ guess]
    shifted = np.vstack((np.array(list(range(16))), hex_text))
    shifted = np.delete(shifted, len(hex_text) - 1, 0)
    return s2 ^ INV_SBOX[shifted[:, byte_position] ^ guess]


def test_matches_the_formula_and_the_legacy_model(data):
    _, ciphertext, previous, delta = data
    target = InvSboxPreviousTraceHD()
    pairs = np.stack([ciphertext, previous], axis=-1)
    for byte in range(16):
        values = target.calculate(pairs, byte, int(K[byte]))
        np.testing.assert_array_equal(values, delta[:, byte])
        # the legacy code paired the last trace with itself, giving 0
        old = legacy(ciphertext, byte, int(K[byte]))
        np.testing.assert_array_equal(values[:-1], old[:-1])
        assert old[-1] == 0


def test_plain_known_data_is_refused(data):
    with pytest.raises(ValueError, match="PreviousTraceReader"):
        InvSboxPreviousTraceHD().calculate(data[1], 0, 0)


@pytest.mark.parametrize("trace_range", [(0, 1), (0, 5), (1, 5), (64, 65), (700, N), (3, 3)])
def test_reader_pairs_each_trace_with_the_one_before(path, data, trace_range):
    traces, ciphertext, previous, _ = data
    rows = slice(*trace_range)
    with H5ProjectFileReader(path) as h5:
        batch = PreviousTraceReader(h5, "ciphertext").get_batch(Range(*trace_range), Range(2, 9))
    np.testing.assert_array_equal(batch.traces, traces[rows, 2:9])
    np.testing.assert_array_equal(batch.metadata["ciphertext"][..., 0], ciphertext[rows])
    np.testing.assert_array_equal(batch.metadata["ciphertext"][..., 1], previous[rows])


def test_dropped_traces_still_count_as_previous(path, data):
    _, ciphertext, previous, _ = data
    kept = np.array([0, 1, 4, 5, 9, 20])
    alignment = ResyncAlignment(
        source_trace=kept,
        shift=np.zeros(len(kept), int),
        score=np.ones(len(kept)),
        pad_mode="edge",
        source_trace_count=N,
        source_sample_count=SAMPLES,
        fingerprint="",
    )
    with ResyncedReader(alignment, H5ProjectFileReader(path)) as aligned:
        reader = PreviousTraceReader(aligned, "ciphertext")
        pairs = reader.get_batch(Range(1, 6)).metadata["ciphertext"]
    np.testing.assert_array_equal(pairs[..., 0], ciphertext[kept[1:]])
    np.testing.assert_array_equal(pairs[..., 1], previous[kept[1:]])


def test_cpa_recovers_the_key_for_any_batch_size(config):
    report = run_cpa(config, on_progress=quiet)
    assert report.known_key_ranks == {0: 0, 7: 0, 15: 0}
    for result in report.results:
        best = np.abs(result.corr_matrix[KEY[result.byte_index]])
        assert best.argmax() == LEAK + result.byte_index
    other = run_cpa(replace(config, batch_size=37), on_progress=quiet)
    for a, b in zip(report.results, other.results):
        np.testing.assert_allclose(a.corr_matrix, b.corr_matrix, atol=1e-10)


def test_snr_and_notebooks(config):
    cpa = execute(config_to_notebook(config))
    for a, b in zip(cpa["results"], run_cpa(config, on_progress=quiet).results):
        np.testing.assert_allclose(a.corr_matrix, b.corr_matrix)

    snr_config = SnrConfig(
        file_path=config.file_path,
        data_source="ciphertext",
        target="InvSboxPreviousTraceHD",
        leakage_function="HammingWeight",
        byte_locations=(0, 7),
        known_key=KEY.hex(),
    )
    report = run_snr(snr_config, on_progress=quiet)
    assert [report.peak(b)[0] for b in (0, 7)] == [LEAK, LEAK + 7]
    namespace = execute(config_to_notebook(snr_config))
    for byte, accumulator in namespace["accumulators"].items():
        np.testing.assert_allclose(accumulator.snr(), report.snr[byte])


def test_gui_lists_the_target():
    assert "InvSboxPreviousTraceHD" in target_options().values()


def test_custom_targets_can_use_the_previous_trace(config):
    custom_targets.define_target(
        "class MyPrevious(Target):\n"
        "    uses_previous_trace = True\n"
        "    def calculate(self, known_data, byte_location, key_guess, meta=None):\n"
        "        out = INV_SBOX[known_data[:, byte_location] ^ key_guess]\n"
        "        return out[:, 0] ^ out[:, 1]\n",
        save=False,
    )
    try:
        ours = run_cpa(replace(config, target="MyPrevious"), on_progress=quiet)
    finally:
        custom_targets.TARGETS.pop("MyPrevious", None)
        custom_targets.TARGET_FORMULAS.pop("MyPrevious", None)
    assert ours.known_key_ranks == {0: 0, 7: 0, 15: 0}
