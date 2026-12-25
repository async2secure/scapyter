"""Which key-byte values to test, written as a short text spec.

    all             every value 0x00-0xFF (default)
    known           only the correct key byte (needs a known key)
    known+20        the correct byte plus 20 other values (fixed per byte,
                    so runs are reproducible)
    0x00-0x0F, 0x2B explicit values and inclusive ranges, hex or decimal

Restricting the guesses is mostly for known-key analysis (e.g. locating
leakage or measuring how many traces the correct key needs). It also cuts
CPA memory and time in proportion to the number of guesses.
"""

import re
from dataclasses import dataclass

import numpy as np

from scapyter.domain.value_object import KeyByteGuesses

_KNOWN = re.compile(r"^known(?:\s*\+\s*(\d+))?$")


@dataclass(frozen=True)
class KeyGuessSpec:
    kind: str  # "all", "known" or "values"
    extra: int = 0  # random wrong guesses added to "known"
    values: tuple[int, ...] = ()

    @classmethod
    def parse(cls, text: str | None) -> "KeyGuessSpec":
        text = (text or "").strip().lower()
        if text in ("", "all", "0-255", "0x00-0xff"):
            return cls("all")

        match = _KNOWN.match(text)
        if match:
            extra = int(match.group(1) or 0)
            if extra > 255:
                raise ValueError("known+N: N must be at most 255")
            return cls("known", extra=extra)

        values: list[int] = []
        for item in re.split(r"[,\s]+", text):
            if not item:
                continue
            try:
                if "-" in item.lstrip("-"):
                    low, high = item.split("-", 1)
                    low, high = int(low, 0), int(high, 0)
                    if low > high:
                        raise ValueError
                    values.extend(range(low, high + 1))
                else:
                    values.append(int(item, 0))
            except ValueError:
                raise ValueError(
                    f"Cannot read key guess {item!r}. Use 'all', 'known', 'known+N' "
                    "or values/ranges such as '0x00-0x0F, 0x2B'."
                ) from None
        if not values:
            raise ValueError("No key guesses given")
        if any(not 0 <= v <= 255 for v in values):
            raise ValueError("Key guesses must be between 0x00 and 0xFF")
        return cls("values", values=tuple(sorted(set(values))))

    @property
    def needs_known_key(self) -> bool:
        return self.kind == "known"

    @property
    def count(self) -> int:
        if self.kind == "all":
            return 256
        if self.kind == "known":
            return 1 + self.extra
        return len(self.values)

    def for_byte(self, byte_location: int, known_key: bytes | None) -> KeyByteGuesses:
        if self.kind == "all":
            return KeyByteGuesses.from_full256_range()
        if self.kind == "values":
            return KeyByteGuesses(list(self.values))

        if known_key is None:
            raise ValueError("Key guesses 'known' need a known key")
        correct = known_key[byte_location]
        others = [v for v in range(256) if v != correct]
        rng = np.random.default_rng(byte_location)  # fixed per byte: reproducible
        extra = rng.choice(others, size=self.extra, replace=False).tolist() if self.extra else []
        return KeyByteGuesses(sorted([correct, *extra]))


def describe(text: str | None) -> str:
    spec = KeyGuessSpec.parse(text)
    if spec.kind == "all":
        return "all 256 guesses"
    if spec.kind == "known":
        return "the correct key byte" + (f" + {spec.extra} others" if spec.extra else "")
    return f"{spec.count} guesses"
