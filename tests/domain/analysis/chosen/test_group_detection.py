import numpy as np
import pytest

from scapyter.domain.analysis.chosen.group_detection import (
    Block,
    attackable_bytes,
    detect_blocks,
)
from scapyter.domain.targets.targets import (
    ChosenCiphertextDeltaByte,
    ChosenPlaintextRegisterDeltaByte,
    Round13RegisterDeltaByte,
    Round2RegisterDeltaByte,
)

RNG = np.random.default_rng(0)
FIXED = RNG.integers(0, 256, 16, dtype=np.uint8)


def chosen_blocks(varying_sets, per_block=50):
    blocks = []
    for columns in varying_sets:
        block = np.tile(FIXED, (per_block, 1))
        for c in columns:
            block[:, c] = RNG.integers(0, 256, per_block, dtype=np.uint8)
        blocks.append(block)
    return np.vstack(blocks)


def test_one_block_per_varying_byte():
    data = chosen_blocks([[b] for b in range(16)])
    blocks = detect_blocks(data)
    assert [(b.start, b.end) for b in blocks] == [(i * 50, i * 50 + 50) for i in range(16)]
    assert [b.varying_columns for b in blocks] == [frozenset([i]) for i in range(16)]


def test_varying_byte_hitting_fixed_value_does_not_split_block():
    data = chosen_blocks([[3], [7]])
    data[10, 3] = FIXED[3]  # inside block 0, looks fixed for one trace
    data[50, 7] = FIXED[7]  # first trace of block 1 looks fixed
    blocks = detect_blocks(data)
    assert len(blocks) == 2
    assert blocks[0].varying_columns == frozenset([3])
    assert blocks[1].end == 100


def test_column_blocks():
    data = chosen_blocks([[0, 1, 2, 3], [4, 5, 6, 7]])
    blocks = detect_blocks(data)
    assert [b.varying_columns for b in blocks] == [frozenset(range(4)), frozenset(range(4, 8))]


def test_short_blocks_are_merged():
    data = chosen_blocks([[0], [1], [2]], per_block=3)
    assert len(detect_blocks(data, min_traces=5)) == 1
    assert len(detect_blocks(data, min_traces=1)) == 3


def test_random_data_is_one_block():
    data = RNG.integers(0, 256, size=(300, 16), dtype=np.uint8)
    blocks = detect_blocks(data)
    assert blocks == [Block(0, 300, frozenset(range(16)))]


def test_invalid_input():
    with pytest.raises(ValueError):
        detect_blocks(np.empty((0, 16)))


@pytest.mark.parametrize("byte", [0, 5, 15])
@pytest.mark.parametrize("factory", [ChosenPlaintextRegisterDeltaByte, ChosenCiphertextDeltaByte])
def test_round1_targets_attack_the_varying_byte(factory, byte):
    data = chosen_blocks([[byte]])
    assert attackable_bytes(factory, data) == [byte]


@pytest.mark.parametrize("column", range(4))
def test_round13_attacks_whole_column_from_row0_byte(column):
    data = chosen_blocks([[4 * column]])
    factory = lambda ob: Round13RegisterDeltaByte(ob, round_key_14=np.zeros(16, np.uint8))
    assert attackable_bytes(factory, data) == [4 * column + r for r in range(4)]


@pytest.mark.parametrize("plaintext_byte", [0, 1, 2, 3, 6, 13])
def test_round2_attacks_the_column_shiftrows_moves_the_byte_to(plaintext_byte):
    data = chosen_blocks([[plaintext_byte]])
    factory = lambda ob: Round2RegisterDeltaByte(ob, round_key_0=FIXED)
    column = (plaintext_byte // 4 - plaintext_byte % 4) % 4
    assert attackable_bytes(factory, data) == [4 * column + r for r in range(4)]


def test_fixed_data_attacks_nothing():
    assert attackable_bytes(ChosenPlaintextRegisterDeltaByte, np.tile(FIXED, (20, 1))) == []
