import h5py
import nbformat
import numpy as np
import pytest

from scapyter.application.analysis_runner import run_cpa, run_snr
from scapyter.application.config import CpaConfig, SnrConfig
from scapyter.application.metadata_inspection import (
    check_known_data,
    describe_columns,
    format_values,
    inspect_metadata,
    layout_problem,
    field_layout,
)
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import SBOX
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.resync_alignment import open_project_file
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.conftest import KEY

N = 500


@pytest.fixture(scope="module")
def custom_file(tmp_path_factory):
    """Leakage depends on ``block2`` (int16, values 0-255), not the plaintext."""
    rng = np.random.default_rng(9)
    plaintext = rng.integers(0, 256, (N, 16), dtype=np.uint8)
    block2 = rng.integers(0, 256, (N, 16)).astype(np.int16)
    key = np.frombuffer(KEY, np.uint8)
    traces = rng.normal(0, 1, (N, 40)).astype(np.float32)
    traces[:, 10:26] += HW[SBOX[block2.astype(np.uint8) ^ key]]
    nonce = np.zeros((N, 8), np.uint8)
    nonce[:, 2] = rng.integers(0, 256, N)
    metadata = {
        "plain_text": plaintext,  # stored under an alias of "plaintext"
        "block2": block2,
        "trace_id": np.arange(N, dtype=np.int32),
        "nonce": nonce,
        "wide": np.full((N, 16), 300, np.int16),
        "temperature": rng.normal(25, 1, N).astype(np.float32),
    }
    path = tmp_path_factory.mktemp("custom") / "custom.h5"
    H5ProjectFileWriter(str(path), N).save_batch(Batch(range(N), traces, metadata))
    return str(path)


def info_by_name(path, trace_range=None):
    with open_project_file(path) as reader:
        return {i.name: i for i in inspect_metadata(reader, trace_range)}


def test_inspect_reports_layout_ranges_and_varying_columns(custom_file, monkeypatch):
    infos = info_by_name(custom_file)
    assert set(infos) == {"plaintext", "block2", "trace_id", "nonce", "wide", "temperature"}

    plaintext = infos["plaintext"]
    assert plaintext.layout.stored_name == "plain_text"
    assert plaintext.layout.shape == (16,) and plaintext.layout.dtype == np.uint8
    assert plaintext.varying_columns == list(range(16))
    assert plaintext.distinct == N

    assert infos["nonce"].varying_columns == [2]
    assert infos["trace_id"].layout.width == 1
    assert (infos["trace_id"].minimum, infos["trace_id"].maximum) == (0, N - 1)
    assert infos["wide"].varying_columns == [] and infos["wide"].distinct == 1

    # chunked scanning gives the same answer
    monkeypatch.setattr("scapyter.application.metadata_inspection.SCAN_CHUNK", 37)
    again = info_by_name(custom_file, Range(3, 450))["nonce"]
    assert again.varying_columns == [2] and again.scanned == Range(3, 450)
    assert again.distinct == len(np.unique(h5py.File(custom_file)["metadata/nonce"][3:450], axis=0))


@pytest.mark.parametrize(
    "field, target, byte_locations, message",
    [
        ("trace_id", "SboxOutput", (0,), "one value per trace"),
        ("temperature", "SboxOutput", (0,), "float32"),
        ("nonce", "SboxOutput", (8,), "needs 9 for byte 8"),
        ("nonce", "ShiftRowsInvSboxXor", (0,), "needs 16 for the whole block"),
        ("wide", "SboxOutput", (0,), "300"),
        ("missing", "SboxOutput", (0,), "no 'missing' metadata"),
    ],
)
def test_check_known_data_explains(custom_file, field, target, byte_locations, message):
    with open_project_file(custom_file) as reader:
        with pytest.raises(ValueError, match=message):
            check_known_data(reader, field, target, byte_locations)


def test_usable_fields(custom_file):
    with open_project_file(custom_file) as reader:
        check_known_data(reader, "nonce", "SboxOutput", (0, 7))  # 8 columns is enough
        check_known_data(reader, "block2", "SboxOutput", tuple(range(16)))  # int16 in 0-255
        assert layout_problem(field_layout(reader, "block2"), "SboxOutput", (15,)) is None


def test_cpa_and_snr_on_a_custom_field(custom_file):
    leak = Range(10, 26)
    on_block2 = run_cpa(CpaConfig(file_path=custom_file, data_source="block2", sample_range=leak))
    assert bytes(on_block2.recovered_bytes[b] for b in range(16)) == KEY
    on_plaintext = run_cpa(CpaConfig(file_path=custom_file, sample_range=leak))
    assert bytes(on_plaintext.recovered_bytes[b] for b in range(16)) != KEY

    snr = run_snr(
        SnrConfig(
            file_path=custom_file, data_source="block2", known_key=KEY.hex(),
            leakage_function="HammingWeight", byte_locations=(0, 9),
        )
    )
    assert snr.peak(0)[0] == 10 and snr.peak(9)[0] == 19

    with pytest.raises(ValueError, match="can't be the known data"):
        run_cpa(CpaConfig(file_path=custom_file, data_source="wide"))


def test_cpa_notebook_with_a_custom_field(custom_file):
    config = CpaConfig(file_path=custom_file, data_source="block2", byte_locations=(3,), sample_range=(10, 26))
    notebook = config_to_notebook(config)
    nbformat.validate(notebook)
    results = execute(notebook)["results"]
    np.testing.assert_allclose(results[0].corr_matrix, run_cpa(config).results[0].corr_matrix)


def test_formatting():
    assert format_values(np.array([[0, 255], [16, 1]], np.uint8)) == ["00 ff", "10 01"]
    assert format_values(np.array([3, 4])) == ["3", "4"]
    assert format_values(np.array([[300, 1]], np.int16)) == ["300 1"]
    assert format_values(np.array([[255, 1]], np.int16)) == ["ff 01"]  # byte values
    assert describe_columns([0, 1, 2, 5], 16) == "0-2, 5"
    assert describe_columns(list(range(16)), 16) == "all"
    assert describe_columns([], 16) == "none"
