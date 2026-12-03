import random
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterator

import numpy as np


from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Batch:
    indices: range
    traces: np.ndarray  # Shape: (N, Samples)
    metadata: dict[str, np.ndarray]  # Values are Shape: (N, Bytes)

    def __len__(self) -> int:
        return self.traces.shape[0]

    @property
    def plaintexts(self) -> np.ndarray | None:
        return self.metadata.get("plaintext")

    @property
    def ciphertexts(self) -> np.ndarray | None:
        return self.metadata.get("ciphertext")

    @property
    def keys(self) -> np.ndarray | None:
        return self.metadata.get("key")

    @property
    def plaintext(self) -> np.ndarray:
        if len(self) != 1:
            raise ValueError("plaintext is only available for a single-trace batch")
        return self.plaintexts[0]

    @property
    def ciphertext(self) -> np.ndarray:
        if len(self) != 1:
            raise ValueError("ciphertext is only available for a single-trace batch")
        return self.ciphertexts[0]

    @property
    def key(self) -> np.ndarray:
        if len(self) != 1:
            raise ValueError("key is only available for a single-trace batch")
        return self.keys[0]

    @property
    def trace(self) -> np.ndarray:
        if len(self) != 1:
            raise ValueError("trace is only available for a single-trace batch")
        return self.traces[0]

    def with_metadata(self, **metadata: np.ndarray) -> "Batch":
        return replace(
            self,
            metadata={**self.metadata, **metadata},
        )

    def copy_with(self, **changes) -> "Batch":
        return replace(self, **changes)


@dataclass(frozen=True)
class KeyByteGuesses:
    values: list[int]

    def __post_init__(self) -> None:
        """must be within 0 to 255"""
        for v in self.values:
            assert 0 <= v < 256
        """must not have duplication"""
        assert len(set(self.values)) == len(self.values)

    @property
    def to_dict(self) -> dict[str, list[int]]:
        return {"guess_range": self.values}

    @classmethod
    def from_dict(cls, value: dict[str, any]) -> "KeyByteGuesses":
        return KeyByteGuesses(value["guess_range"])

    @property
    def number_of_guesses(self) -> int:
        return len(self.values)

    @classmethod
    def from_full256_range(cls) -> "KeyByteGuesses":
        return cls(list(range(256)))

    def difference(self, other: "KeyByteGuesses") -> "KeyByteGuesses":
        """Returns a new GuessRange with the difference of the values."""
        new_values = sorted(set(self.values).difference(other.values))
        return KeyByteGuesses(new_values)

    @classmethod
    def with_correct_and_random_key_bytes(
        cls, *, correct_key_byte: int, num_random_key_bytes: int
    ) -> "KeyByteGuesses":
        numbers = random.sample(
            [i for i in range(256) if i != correct_key_byte], num_random_key_bytes
        )
        result = [correct_key_byte] + numbers
        random.shuffle(result)
        return KeyByteGuesses(result)

    def __iter__(self) -> Iterator[int]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class TraceAndModeledLeakage:
    traces: np.ndarray  # Shape: (num_traces, num_samples)
    modeled_leakage: np.ndarray  # Shape: (num_traces, num_guesses)

    def __post_init__(self) -> None:
        # Check for None/Empty
        if self.traces.size == 0 or self.modeled_leakage.size == 0:
            raise ValueError("Traces and Power Model cannot be empty.")

        # Ensure trace counts match (Dimension N)
        if self.traces.shape[0] != self.modeled_leakage.shape[0]:
            raise ValueError(
                f"Batch size mismatch: Traces have {self.traces.shape[0]} rows, "
                f"but Power Model has {self.modeled_leakage.shape[0]} rows."
            )

        # Validate Guess Count (Dimension G)
        num_guesses = self.modeled_leakage.shape[1]
        if not (0 < num_guesses <= 256):
            raise ValueError(
                f"Guess count {num_guesses} is out of valid byte range (1-256)."
            )

    @property
    def trace_count(self) -> int:
        return self.traces.shape[0]

    @property
    def sample_count(self) -> int:
        return self.traces.shape[1]

    @property
    def guess_count(self) -> int:
        return self.modeled_leakage.shape[1]


@dataclass(frozen=True)
class Range:
    start: int
    end: int

    @property
    def as_tuple(self) -> tuple[int, int]:
        return self.start, self.end

    @property
    def to_slice(self) -> slice:
        return slice(self.start, self.end)

    @property
    def count(self) -> int:
        return self.end - self.start

    @property
    def is_valid(self) -> bool:
        if self.start == self.end:
            return False
        elif self.count == 0:
            return False
        elif self.start >= self.end:
            return False
        return True

    @classmethod
    def from_tuple(cls, value: tuple[int, int]) -> "Range":
        return cls(start=value[0], end=value[1])

    @classmethod
    def from_built_in_range(cls, r: range) -> "Range":
        return cls(start=r.start, end=r.stop)

    @classmethod
    def from_zero_start(cls, end: int) -> "Range":
        return cls(start=0, end=end)


@dataclass(frozen=True)
class RangeParameters:
    trace_range: Range
    sample_range: Range

    @property
    def trace_count(self) -> int:
        return self.trace_range.count

    @property
    def sample_count(self) -> int:
        return self.sample_range.count


class DataSource(Enum):
    PLAINTEXT = "plaintext"
    CIPHERTEXT = "ciphertext"


def field_name(source: "DataSource | str") -> str:
    """The metadata field to read: a DataSource, or any field name."""
    return source.value if isinstance(source, DataSource) else str(source)


@dataclass(frozen=True)
class CpaByteResult:
    byte_index: int
    key_candidates: KeyByteGuesses
    corr_matrix: np.ndarray
