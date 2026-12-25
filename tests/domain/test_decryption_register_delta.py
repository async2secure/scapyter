"""The AES decryption register model (R1 = c ^ K_last, R2 after one round)
and the chosen-ciphertext target that attacks it."""

import numpy as np
import pytest

from scapyter.application.analysis_runner import run_chosen
from scapyter.application.chosen_modes import CHOSEN_MODES
from scapyter.application.config import ChosenConfig
from scapyter.domain.key_scheduler import AesKeyScheduler
from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import INV_SBOX
from scapyter.domain.targets.targets import ChosenCiphertextDeltaByte, decryption_register_delta
from scapyter.domain.targets.utils import BMUL, IMC, inverse_mix_columns
from tests.conftest import _write

FIPS_256 = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")


def round_key(master, index):
    return np.frombuffer(AesKeyScheduler(0, index, master).schedule(), np.uint8)


def test_k14_of_the_fips197_aes256_key():
    # FIPS-197 appendix A.3: w[56..59]
    assert CHOSEN_MODES["chosen_ciphertext_round14"].expected_key(FIPS_256).hex() == (
        "24fc79ccbf0979e9371ac23c6d68de36"
    )


def test_formula_column_0_written_out():
    """Equation (1): Delta^(0,1,2,3) = c ^ k14 ^ IMC(<S^-1(c0^k0), S^-1(c13^k13),
    S^-1(c10^k10), S^-1(c7^k7)>) ^ IMC(k13)."""
    rng = np.random.default_rng(0)
    c = rng.integers(0, 256, (50, 16), dtype=np.uint8)
    k14, k13 = round_key(FIPS_256, 14), round_key(FIPS_256, 13)
    delta = decryption_register_delta(c, k14, k13)

    s = [INV_SBOX[c[:, b] ^ k14[b]] for b in (0, 13, 10, 7)]
    imc_k13 = inverse_mix_columns(k13)
    for ob in range(4):
        expected = c[:, ob] ^ k14[ob] ^ imc_k13[ob]
        for row in range(4):
            expected = expected ^ BMUL[IMC[ob][row]][s[row]]
        np.testing.assert_array_equal(delta[:, ob], expected)


@pytest.mark.parametrize("byte", range(16))
def test_target_is_the_part_of_delta_that_varies_with_one_ciphertext_byte(byte):
    rng = np.random.default_rng(byte)
    c = np.tile(rng.integers(0, 256, 16, dtype=np.uint8), (200, 1))
    c[:, byte] = rng.integers(0, 256, 200, dtype=np.uint8)
    k14, k13 = round_key(FIPS_256, 14), round_key(FIPS_256, 13)
    delta = decryption_register_delta(c, k14, k13)

    row = byte % 4
    column = (byte // 4 + row) % 4  # where InvShiftRows moves the byte
    for ob in range(4):
        part = ChosenCiphertextDeltaByte(ob).calculate(c, byte, int(k14[byte]))
        constant = delta[:, 4 * column + ob] ^ part
        assert len(np.unique(constant)) == 1, f"output byte {ob}"
    # the other columns don't move (byte's own R1 column aside)
    for other in set(range(4)) - {column, byte // 4}:
        assert len(np.unique(delta[:, 4 * other : 4 * other + 4], axis=0)) == 1


def test_attack_recovers_k14_from_full_register_leakage(tmp_path):
    """Traces leak HW of the whole 128-bit Delta from the literal formula
    (not from the target), one block of chosen ciphertexts per byte."""
    rng = np.random.default_rng(3)
    k14, k13 = round_key(FIPS_256, 14), round_key(FIPS_256, 13)
    fixed = rng.integers(0, 256, 16, dtype=np.uint8)
    blocks = []
    for byte in range(16):
        block = np.tile(fixed, (200, 1))
        block[:, byte] = rng.integers(0, 256, 200, dtype=np.uint8)
        blocks.append(block)
    ciphertext = np.vstack(blocks)
    leak = HW[decryption_register_delta(ciphertext, k14, k13)].sum(axis=1)
    traces = rng.normal(0, 1.0, (len(ciphertext), 12)).astype(np.float32)
    traces[:, 5] += leak.astype(np.float32)
    path = _write(tmp_path / "aes256_decrypt.h5", traces, {
        "ciphertext": ciphertext,
        "plaintext": rng.integers(0, 256, ciphertext.shape, dtype=np.uint8),
    })

    report = run_chosen(ChosenConfig(
        file_path=path, mode="chosen_ciphertext_round14", known_key=FIPS_256.hex(),
    ))
    assert bytes(report.recovered_bytes[b] for b in range(16)) == bytes(k14)
    assert set(report.known_key_ranks.values()) == {0}
    assert report.expected_key == bytes(k14)
