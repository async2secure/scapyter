"""The chosen-input register attacks the GUI and configs can run by name.

Each mode fixes the known data (plaintext or ciphertext), the target, which
extra round key the target needs, and how to derive the key it recovers from
the master key (to report ranks when the key is known).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from scapyter.domain.key_scheduler import AesKeyScheduler
from scapyter.domain.targets.targets import (
    ChosenCiphertextDeltaByte,
    ChosenPlaintextRegisterDeltaByte,
    Round13RegisterDeltaByte,
    Round13RegisterDeltaByteR1,
    Round2RegisterDeltaByte,
    Target,
)
from scapyter.domain.targets.utils import inverse_mix_columns
from scapyter.domain.value_object import DataSource


def _round_key(master: bytes, round_index: int) -> bytes:
    return AesKeyScheduler(initial_round=0, desired_round=round_index, key=master).schedule()


@dataclass(frozen=True)
class ChosenMode:
    name: str
    label: str
    data_source: DataSource
    recovers: str  # which key the attack recovers, for display
    master_key_length: int  # 16 = AES-128, 32 = AES-256
    round_key_name: str | None  # extra key the target needs, e.g. "K0"
    _factory: Callable[[bytes | None], Callable[[int], Target]]
    _expected: Callable[[bytes], bytes]

    @property
    def needs_round_key(self) -> bool:
        return self.round_key_name is not None

    def target_factory(self, round_key: bytes | None = None) -> Callable[[int], Target]:
        if self.needs_round_key and round_key is None:
            raise ValueError(f"{self.label} needs the round key {self.round_key_name}")
        return self._factory(round_key)

    def expected_key(self, master_key: bytes) -> bytes:
        """The key this attack recovers, derived from the master key."""
        if len(master_key) != self.master_key_length:
            raise ValueError(
                f"{self.label} expects a {self.master_key_length}-byte master key"
            )
        return self._expected(master_key)


CHOSEN_MODES: dict[str, ChosenMode] = {
    mode.name: mode
    for mode in (
        ChosenMode(
            name="chosen_plaintext",
            label="Chosen plaintext, round 1 (AES-128)",
            data_source=DataSource.PLAINTEXT,
            recovers="K0 (the master key)",
            master_key_length=16,
            round_key_name=None,
            _factory=lambda _: ChosenPlaintextRegisterDeltaByte,
            _expected=lambda master: master,
        ),
        ChosenMode(
            name="chosen_ciphertext",
            label="Chosen ciphertext, last round (AES-128)",
            data_source=DataSource.CIPHERTEXT,
            recovers="K10 (last round key)",
            master_key_length=16,
            round_key_name=None,
            _factory=lambda _: ChosenCiphertextDeltaByte,
            _expected=lambda master: _round_key(master, 10),
        ),
        ChosenMode(
            name="chosen_plaintext_round2",
            label="Chosen plaintext, round 2 (AES-128, K0 known)",
            data_source=DataSource.PLAINTEXT,
            recovers="K1 (round 1 key)",
            master_key_length=16,
            round_key_name="K0",
            _factory=lambda k0: (
                lambda ob: Round2RegisterDeltaByte(ob, round_key_0=np.frombuffer(k0, np.uint8))
            ),
            _expected=lambda master: _round_key(master, 1),
        ),
        ChosenMode(
            name="chosen_ciphertext_round14",
            label="Chosen ciphertext, round 14 (AES-256)",
            data_source=DataSource.CIPHERTEXT,
            recovers="K14 (last round key)",
            master_key_length=32,
            round_key_name=None,
            _factory=lambda _: ChosenCiphertextDeltaByte,
            _expected=lambda master: _round_key(master, 14),
        ),
        ChosenMode(
            name="chosen_ciphertext_round13",
            label="Chosen ciphertext, round 13 (AES-256, K14 known)",
            data_source=DataSource.CIPHERTEXT,
            recovers="IMC(K13) (equivalent round 13 key)",
            master_key_length=32,
            round_key_name="K14",
            _factory=lambda k14: (
                lambda ob: Round13RegisterDeltaByte(ob, round_key_14=np.frombuffer(k14, np.uint8))
            ),
            _expected=lambda master: bytes(
                inverse_mix_columns(np.frombuffer(_round_key(master, 13), np.uint8))
            ),
        ),
        ChosenMode(
            name="chosen_ciphertext_round13_r1",
            label="Chosen ciphertext, round 13, HD(R1,R3) (AES-256, K14 known, Xilinx)",
            data_source=DataSource.CIPHERTEXT,
            recovers="IMC(K13) (equivalent round 13 key)",
            master_key_length=32,
            round_key_name="K14",
            _factory=lambda k14: (
                lambda ob: Round13RegisterDeltaByteR1(ob, round_key_14=np.frombuffer(k14, np.uint8))
            ),
            _expected=lambda master: bytes(
                inverse_mix_columns(np.frombuffer(_round_key(master, 13), np.uint8))
            ),
        ),
    )
}
