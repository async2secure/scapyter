"""Find the trace blocks of a chosen-plaintext/ciphertext data set.

Chosen-input captures are recorded in blocks: within a block only a few input
bytes vary (e.g. plaintext byte 3) while the rest stay fixed. Each key byte
must be attacked with the block whose inputs make its intermediate value vary.

Detection has two steps:

1. ``detect_blocks`` splits the traces into contiguous blocks by which input
   columns differ from the file's fixed (most common) value.
2. ``attackable_bytes`` asks the attack's target which key bytes it can attack
   with a block: a key byte is attackable when the key-dependent part of the
   prediction varies across the block. This needs no knowledge of how a given
   target maps input bytes to key bytes, so it works for every target.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scapyter.domain.targets.targets import Target

# Key-guess pairs whose prediction difference must vary for a byte to count as
# attackable. Several pairs avoid rare blind spots of a single pair.
_PROBE_GUESSES = ((0, 1), (0, 2), (0, 0x55))


@dataclass(frozen=True)
class Block:
    start: int  # first trace, relative to the data passed in
    end: int  # one past the last trace
    varying_columns: frozenset[int]


def _column_modes(data: np.ndarray) -> np.ndarray:
    modes = np.empty(data.shape[1], dtype=data.dtype)
    for column in range(data.shape[1]):
        values, counts = np.unique(data[:, column], return_counts=True)
        modes[column] = values[counts.argmax()]
    return modes


def detect_blocks(known_data: np.ndarray, min_traces: int = 5) -> list[Block]:
    """Split traces into contiguous blocks that vary the same input columns.

    A trace's signature is the set of columns that differ from the most
    common value of that column. Consecutive traces join the current block
    while their signature is a subset of what the block already varies (a
    varying byte occasionally hits the fixed value). Blocks shorter than
    ``min_traces`` are merged into the previous one.
    """
    data = np.asarray(known_data)
    if data.ndim != 2 or len(data) == 0:
        raise ValueError("known_data must be a non-empty (traces, bytes) array")

    differs = data != _column_modes(data)

    blocks: list[list] = []  # [start, end, varying mask]
    for index, row in enumerate(differs):
        if blocks and not (row & ~blocks[-1][2]).any():
            blocks[-1][1] = index + 1
            blocks[-1][2] |= row
        else:
            blocks.append([index, index + 1, row.copy()])

    merged: list[list] = []
    for block in blocks:
        if merged and block[1] - block[0] < min_traces:
            merged[-1][1] = block[1]
            merged[-1][2] |= block[2]
        else:
            merged.append(block)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_traces:
        first = merged.pop(0)
        merged[0][0] = first[0]
        merged[0][2] |= first[2]

    return [
        Block(start, end, frozenset(int(c) for c in np.flatnonzero(mask)))
        for start, end, mask in merged
    ]


def attackable_bytes(
    target_factory: Callable[[int], Target],
    known_data: np.ndarray,
    byte_locations: range = range(16),
) -> list[int]:
    """Key bytes whose key-dependent prediction varies across ``known_data``."""
    data = np.asarray(known_data)
    targets = [target_factory(output_byte) for output_byte in range(4)]
    found = []
    for byte_location in byte_locations:
        for target in targets:
            if any(
                len(
                    np.unique(
                        target.calculate(data, byte_location, g0)
                        ^ target.calculate(data, byte_location, g1)
                    )
                )
                > 1
                for g0, g1 in _PROBE_GUESSES
            ):
                found.append(byte_location)
                break
    return found
