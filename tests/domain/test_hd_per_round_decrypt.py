"""HD-per-round (hardware) AES decryption targets.

A round-based hardware implementation of the AES inverse cipher updates one
128-bit register once per round; the trace leaks the Hamming distance between
consecutive round outputs. Only the rounds with no InvMixColumns between the
register and a known value can be attacked one key byte at a time:

  * the last inverse-cipher round recovers K0 (``DecryptLastRoundHD``);
  * with K0 known, round 13 recovers K1 (``DecryptRound13HD``).

For AES-256 the master key is K0 || K1, so the two stages recover all 32 bytes.
"""

import nbformat
import numpy as np
import pytest

from scapyter.application.analysis_runner import run_cpa
from scapyter.application.config import CpaConfig, SnrConfig, TARGETS, load_config, target_options
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import SBOX
from scapyter.domain.targets.targets import DecryptLastRoundHD, DecryptRound13HD
from scapyter.domain.targets.utils import inverse_shift_rows, mix_columns, shift_rows
from tests.application.test_notebook_export import execute
from tests.conftest import _write

FIPS_256 = bytes.fromhex(
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
)
# where InvShiftRows reads each output byte from
ISR = inverse_shift_rows(np.arange(16, dtype=np.uint8)[None])[0]


def decryption_registers(block_output, k0, k1):
    """Round registers R14=block_output, R13 and R12 of the AES inverse cipher,
    reconstructed from the AES core output and the two round keys."""
    r14 = np.asarray(block_output, np.uint8)
    r13 = shift_rows(SBOX[r14 ^ k0])  # invert the last (no-MixColumns) round
    r12 = shift_rows(SBOX[mix_columns(r13) ^ k1])  # invert round 13
    return r14, r13, r12


def test_last_round_target_is_the_round14_register_delta():
    rng = np.random.default_rng(0)
    bo = rng.integers(0, 256, (200, 16), dtype=np.uint8)
    k0 = np.frombuffer(FIPS_256[:16], np.uint8)
    r14, r13, _ = decryption_registers(bo, k0, np.frombuffer(FIPS_256[16:], np.uint8))

    target = DecryptLastRoundHD()
    for b in range(16):
        delta = r13[:, ISR[b]] ^ r14[:, ISR[b]]  # register byte that varies with K0[b]
        np.testing.assert_array_equal(target.calculate(bo, b, int(k0[b])), delta)


def test_round13_target_is_the_round13_register_delta():
    rng = np.random.default_rng(1)
    bo = rng.integers(0, 256, (200, 16), dtype=np.uint8)
    k0 = np.frombuffer(FIPS_256[:16], np.uint8)
    k1 = np.frombuffer(FIPS_256[16:], np.uint8)
    _, r13, r12 = decryption_registers(bo, k0, k1)

    target = DecryptRound13HD(k0)
    for b in range(16):
        delta = r12[:, ISR[b]] ^ r13[:, ISR[b]]
        np.testing.assert_array_equal(target.calculate(bo, b, int(k1[b])), delta)


def test_round13_target_rejects_a_bad_key_length():
    with pytest.raises(ValueError, match="16 bytes"):
        DecryptRound13HD(np.zeros(32, np.uint8))


def test_last_round_target_is_selectable_by_name():
    assert TARGETS["DecryptLastRoundHD"] is DecryptLastRoundHD
    assert "DecryptLastRoundHD" in target_options().values()


def _hd_decrypt_file(path, master_key, seed, n=1500, samples=40, s14=12, s13=25):
    """Synthetic HD-per-round AES-256 decryption capture.

    One sample leaks the whole register's Hamming distance for the last round,
    another for round 13; the rest is noise. ``block_output`` is the AES core
    output, the field both targets read.
    """
    rng = np.random.default_rng(seed)
    k0 = np.frombuffer(master_key[:16], np.uint8)
    k1 = np.frombuffer(master_key[16:], np.uint8)
    block_output = rng.integers(0, 256, (n, 16), dtype=np.uint8)
    r14, r13, r12 = decryption_registers(block_output, k0, k1)

    traces = rng.normal(0, 1.0, (n, samples)).astype(np.float32)
    traces[:, s14] += HW[r13 ^ r14].sum(axis=1).astype(np.float32)
    traces[:, s13] += HW[r12 ^ r13].sum(axis=1).astype(np.float32)
    metadata = {
        "block_output": block_output,
        "key": np.tile(np.frombuffer(master_key, np.uint8), (n, 1)),
    }
    return _write(path, traces, metadata), (s14, s13)


@pytest.fixture(scope="module")
def hd_decrypt_file(tmp_path_factory):
    return _hd_decrypt_file(tmp_path_factory.mktemp("hd") / "decrypt.h5", FIPS_256, seed=7)


def test_cpa_recovers_the_full_aes256_key_in_two_stages(hd_decrypt_file):
    path, (s14, s13) = hd_decrypt_file
    k0_true, k1_true = FIPS_256[:16], FIPS_256[16:]

    # Stage 1: last round -> K0, using the by-name registered target.
    stage1 = run_cpa(
        CpaConfig(
            file_path=path,
            data_source="block_output",
            target="DecryptLastRoundHD",
            known_key=k0_true.hex(),
            batch_size=500,
        )
    )
    k0 = bytes(stage1.recovered_bytes[b] for b in range(16))
    assert k0 == k0_true
    assert set(stage1.known_key_ranks.values()) == {0}
    assert np.argmax(np.abs(stage1.result_for(5).corr_matrix[k0_true[5]])) == s14

    # Stage 2: round 13 -> K1, with the K0 just recovered as the round key.
    stage2 = run_cpa(
        CpaConfig(
            file_path=path,
            data_source="block_output",
            target="DecryptRound13HD",
            round_key=k0.hex(),
            known_key=k1_true.hex(),
            batch_size=500,
        )
    )
    k1 = bytes(stage2.recovered_bytes[b] for b in range(16))
    assert k1 == k1_true
    assert set(stage2.known_key_ranks.values()) == {0}
    assert np.argmax(np.abs(stage2.result_for(5).corr_matrix[k1_true[5]])) == s13

    assert (k0 + k1).hex() == FIPS_256.hex()


# ---------------------------------------------------------------------------
# Selecting the round-13 target by name: CpaConfig.round_key
# ---------------------------------------------------------------------------
K0_HEX = FIPS_256[:16].hex()


def test_round13_target_is_built_from_the_config_round_key():
    config = CpaConfig(file_path="x.h5", target="DecryptRound13HD", round_key=K0_HEX)
    target = config.build_target()
    assert isinstance(target, DecryptRound13HD)
    assert config.round_key_bytes == FIPS_256[:16]


def test_round13_target_needs_a_16_byte_round_key():
    with pytest.raises(ValueError, match="needs the round key K0"):
        CpaConfig(file_path="x.h5", target="DecryptRound13HD")
    with pytest.raises(ValueError, match="needs the round key K0"):
        CpaConfig(file_path="x.h5", target="DecryptRound13HD", round_key="  ")
    with pytest.raises(ValueError, match="16 bytes"):
        CpaConfig(file_path="x.h5", target="DecryptRound13HD", round_key=FIPS_256.hex())


def test_other_targets_take_no_round_key():
    with pytest.raises(ValueError, match="takes no round key"):
        CpaConfig(file_path="x.h5", target="DecryptLastRoundHD", round_key=K0_HEX)
    # an empty field (as the GUI may send) is the same as none
    assert CpaConfig(file_path="x.h5", round_key="").round_key is None


def test_round_key_survives_a_json_round_trip(tmp_path):
    config = CpaConfig(
        file_path="x.h5", data_source="block_output", target="DecryptRound13HD", round_key=K0_HEX
    )
    config.save(tmp_path / "cpa.json")
    assert load_config(tmp_path / "cpa.json") == config
    # configs saved before round_key existed still load
    assert CpaConfig.from_dict({"file_path": "x.h5"}).round_key is None


def test_keyed_target_is_offered_only_where_a_round_key_fits():
    assert "DecryptRound13HD" not in target_options().values()
    assert "DecryptRound13HD" in target_options(include_keyed=True).values()
    assert "DecryptRound13HD" not in TARGETS  # SNR and friends build targets with no key
    with pytest.raises(ValueError, match="target must be one of"):
        SnrConfig(file_path="x.h5", target="DecryptRound13HD", known_key=K0_HEX)


def test_cpa_notebook_reproduces_the_round13_run(hd_decrypt_file):
    path, _ = hd_decrypt_file
    config = CpaConfig(
        file_path=path,
        data_source="block_output",
        target="DecryptRound13HD",
        round_key=K0_HEX,
        known_key=FIPS_256[16:].hex(),
        byte_locations=(0, 9),
        batch_size=500,
    )
    notebook = config_to_notebook(config)
    nbformat.validate(notebook)
    assert f"DecryptRound13HD(round_key_0=round_key)" in notebook.cells[2].source

    namespace = execute(notebook)
    expected = run_cpa(config)
    for got, want in zip(namespace["results"], expected.results):
        assert got.byte_index == want.byte_index
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)
