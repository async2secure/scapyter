from abc import abstractmethod, ABC

import numpy as np
from scapyter.domain.targets.constants.sbox_values import SBOX, INV_SBOX
from scapyter.domain.targets.utils import (
    inverse_shift_rows,
    shift_rows,
    mix_columns,
    FMUL,
    MC,
    BMUL,
    IMC,
    inverse_mix_columns,
)


class _KnownPartCache:
    """Caches a key-independent transform of the last ``known_data`` seen.

    LeakageModel calls ``calculate`` once per key guess with the same batch
    array, so the transform only needs computing once per batch. The array is
    held by reference, so an identity check cannot match a different array.
    """

    def __init__(self, transform):
        self._transform = transform
        self._input = None
        self._output = None

    def __call__(self, known_data: np.ndarray) -> np.ndarray:
        if known_data is not self._input:
            self._output = self._transform(known_data)
            self._input = known_data
        return self._output


class Target(ABC):

    # True if the target also needs the known data of the trace captured just
    # before. ``known_data`` then has shape (traces, bytes, 2), see
    # ``PreviousTraceReader``: [..., 0] is the trace's own, [..., 1] the previous.
    uses_previous_trace = False

    @abstractmethod
    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        raise NotImplementedError


class SboxInput(Target):
    """The S-box input, PT ^ KEY.

    There is no S-box in it, so with the Hamming weight a guess and its
    complement (guess ^ 0xFF) give the same correlation with opposite signs:
    a ranking by absolute correlation cannot tell the two apart.
    """

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        return known_data[:, byte_location] ^ key_guess


class InvSboxInput(Target):
    """The inverse S-box input, CT ^ KEY.

    Like ``SboxInput``, it cannot tell a guess from its complement when ranked
    by absolute correlation.
    """

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        return known_data[:, byte_location] ^ key_guess


class InvSboxOutput(Target):

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        sliced_data = known_data[:, byte_location]
        state = sliced_data ^ key_guess
        return INV_SBOX[state]


class InvSboxPreviousTraceHD(Target):
    """Distance between the inverse S-box outputs of two consecutive traces:

        ISB(CT ^ KEY) ^ ISB(CT_previous ^ KEY)

    For (pipelined) AES hardware whose register still holds the value of the
    previous ciphertext when the current one overwrites it. The traces must be
    in the order they were captured, one encryption per trace.
    """

    uses_previous_trace = True

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        if known_data.ndim != 3:
            raise ValueError(
                "InvSboxPreviousTraceHD needs the previous trace's data too: "
                "read the traces through a PreviousTraceReader"
            )
        outputs = INV_SBOX[known_data[:, byte_location] ^ key_guess]
        return outputs[:, 0] ^ outputs[:, 1]


class InverseShiftRowInvSboxOutput(Target):

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        state = inverse_shift_rows(known_data)

        sliced_data = state[:, byte_location]

        state = sliced_data ^ key_guess

        return INV_SBOX[state]


class ShiftRowsInvSboxXor(Target):

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        # SR(CT)
        shifted_ct = shift_rows(known_data)

        # Select the targets byte of SR(CT)
        sr_byte = shifted_ct[:, byte_location]

        # CT ^ KEY
        ct_key = known_data[:, byte_location] ^ key_guess

        # ISB(CT ^ KEY)
        inv_sbox_out = INV_SBOX[ct_key]

        # SR(CT) ^ ISB(CT ^ KEY)
        return sr_byte ^ inv_sbox_out


class SboxOutput(Target):

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        plaintext_byte = known_data[:, byte_location]
        state = plaintext_byte ^ key_guess
        return SBOX[state]


class DecryptLastRoundHD(Target):
    """Hamming-distance leakage of the LAST decryption round (AES-128 or -256).

    The decryption counterpart of ``ShiftRowsInvSboxXor``: use it on a trace
    set captured while *decrypting*, where a round-based hardware register leaks
    the Hamming distance between consecutive round outputs.

    The last inverse-cipher round has no InvMixColumns, so its register goes
    from R = ShiftRows(SBOX(out ^ K0)) to the round output ``out`` byte by byte,
    where ``out`` is the AES core output (the ``block_output`` metadata field:
    plaintext ^ previous ciphertext/IV in CBC). The per-byte distance is

        SBOX(out[b] ^ K0[b]) ^ InvShiftRows(out)[b].

    ``known_data`` is ``block_output``; the recovered key is K0, which for
    AES-256 is the first 16 bytes of the master key.
    """

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        s = SBOX[known_data[:, byte_location] ^ np.uint8(key_guess)]
        return s ^ inverse_shift_rows(known_data)[:, byte_location]


class DecryptRound13HD(Target):
    """Hamming-distance leakage of AES-256 decryption round 13, with K0 known.

    The second stage of the HD-per-round AES-256 decryption attack. Once
    ``DecryptLastRoundHD`` has recovered K0, the round-13 register

        R13 = ShiftRows(SBOX(block_output ^ K0))

    is known, and round 13's register transition R12 -> R13 leaks, byte by byte,

        SBOX(MixColumns(R13)[b] ^ K1[b]) ^ InvShiftRows(R13)[b].

    ``known_data`` is ``block_output``; the recovered key is K1, the AES-256
    master key's second 16 bytes, so K0 || K1 is the whole 256-bit key. Unlike
    the last-round target this one needs K0, so construct it directly rather
    than selecting it by name.
    """

    def __init__(self, round_key_0: np.ndarray) -> None:
        k0 = np.asarray(round_key_0, dtype=np.uint8)
        if k0.shape != (16,):
            raise ValueError(f"round_key_0 must be 16 bytes, got shape {k0.shape}")
        self._register13 = _KnownPartCache(
            lambda block_output: shift_rows(SBOX[block_output ^ k0])
        )
        self._mixed = _KnownPartCache(mix_columns)
        self._shifted = _KnownPartCache(inverse_shift_rows)

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        register13 = self._register13(known_data)
        s = SBOX[self._mixed(register13)[:, byte_location] ^ np.uint8(key_guess)]
        return s ^ self._shifted(register13)[:, byte_location]


class SboxInputOutputHammingDistance(Target):

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        plaintext_byte = known_data[:, byte_location]

        # PT ^ K
        state = plaintext_byte ^ key_guess

        # SBOX(PT ^ K)
        sbox_out = SBOX[state]

        # (PT ^ K) ^ SBOX(PT ^ K)
        return state ^ sbox_out


class InvSboxInputOutputHammingDistance(Target):
    """Distance between the input and output of the inverse S-box:

        (CT ^ KEY) ^ ISB(CT ^ KEY)

    The ciphertext-side counterpart of ``SboxInputOutputHammingDistance``.
    """

    def calculate(
        self,
        known_data: np.ndarray,
        byte_location: int,
        key_guess: int,
        meta: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        state = known_data[:, byte_location] ^ key_guess
        return state ^ INV_SBOX[state]


def decryption_register_delta(
    ciphertext: np.ndarray, round_key: np.ndarray, next_round_key: np.ndarray
) -> np.ndarray:
    """Hamming-distance value of a hardware AES decryption's state register
    over its first round, for every byte (shape (..., 16)).

    The register holds R1 = c ^ k_last after the initial AddRoundKey, then
    R2 = InvMixColumns(InvSubBytes(InvShiftRows(R1)) ^ k_next). Since
    InvMixColumns is linear::

        Delta = R1 ^ R2
              = c ^ k_last ^ IMC(<S^-1(c[0] ^ k[0]), S^-1(c[13] ^ k[13]),
                                  S^-1(c[10] ^ k[10]), S^-1(c[7] ^ k[7])>) ^ IMC(k_next)

    for column 0 (other columns likewise). For AES-256, k_last = K14 and
    k_next = K13; for AES-128, K10 and K9.

    This is the full model, needing every key byte; the chosen-ciphertext
    attack uses ``ChosenCiphertextDeltaByte``, the one part of a Delta byte
    that changes when a single ciphertext byte varies.
    """
    ciphertext = np.asarray(ciphertext, dtype=np.uint8)
    round_key = np.asarray(round_key, dtype=np.uint8)
    r1 = ciphertext ^ round_key
    r2 = inverse_mix_columns(INV_SBOX[inverse_shift_rows(r1)]) ^ inverse_mix_columns(
        np.asarray(next_round_key, dtype=np.uint8)
    )
    return r1 ^ r2


class ChosenCiphertextDeltaByte(Target):
    """One byte of the decryption register's Delta (see
    ``decryption_register_delta``) that depends on key byte
    ``byte_location``, for chosen ciphertexts varying ``c[byte_location]``.

    Output byte ``output_byte`` of the column that ciphertext byte reaches
    after InvShiftRows is ``c ^ IMC row term ^ constants``: the constants
    (the round keys, and the S-box terms of the fixed ciphertext bytes) only
    flip bits, which the 32 single-bit CPAs of the register attack ignore.
    Recovers the last round key: K10 of AES-128, K14 of AES-256.
    """

    def __init__(self, output_byte: int) -> None:
        if output_byte not in (0, 1, 2, 3):
            raise ValueError(f"output_byte must be 0..3, not {output_byte}")
        self.output_byte = output_byte

    def calculate(self, known_data, byte_location, key_guess, meta=None) -> np.ndarray:
        row = byte_location % 4
        col = (byte_location // 4 + row) % 4
        s = INV_SBOX[known_data[:, byte_location] ^ key_guess]
        return (
            BMUL[IMC[self.output_byte][row]][s]
            ^ known_data[:, 4 * col + self.output_byte]
        )


class ChosenPlaintextRegisterDeltaByte(Target):
    def __init__(self, output_byte: int) -> None:
        if output_byte not in (0, 1, 2, 3):
            raise ValueError(f"output_byte must be 0..3, not {output_byte}")
        self.output_byte = output_byte

    def calculate(self, known_data, byte_location, key_guess, meta=None) -> np.ndarray:
        row = byte_location % 4
        col = (byte_location // 4 - row) % 4
        s = SBOX[known_data[:, byte_location] ^ key_guess]
        return (
            FMUL[MC[self.output_byte][row]][s]
            ^ known_data[:, 4 * col + self.output_byte]
        )


class Round2RegisterDeltaByte(Target):
    def __init__(self, output_byte: int, round_key_0: np.ndarray) -> None:
        if output_byte not in (0, 1, 2, 3):
            raise ValueError(f"output_byte must be 0..3, not {output_byte}")
        self.output_byte = output_byte
        self.round_key_0 = np.asarray(round_key_0, dtype=np.uint8)
        # R1 without k1 depends only on the plaintext, not on the key guess
        self._known_part = _KnownPartCache(
            lambda data: mix_columns(shift_rows(SBOX[data ^ self.round_key_0]))
        )

    def calculate(self, known_data, byte_location, key_guess, meta=None) -> np.ndarray:
        """byte_location is an R1 BYTE INDEX (0..15), i.e. the k1 byte being guessed -- NOT the
        plaintext byte that varies. Pick the trace block with plaintext_byte_for(byte_location),
        but still pass byte_location (the R1 index) here."""

        known_part = self._known_part(known_data)  # R1 without k1
        s = SBOX[known_part[:, byte_location] ^ np.uint8(key_guess)]

        row = byte_location % 4
        col = (byte_location // 4 - row) % 4
        return (
            FMUL[MC[self.output_byte][row]][s]
            ^ known_part[:, 4 * col + self.output_byte]
        )


class Round13RegisterDeltaByte(Target):
    """
    AES-256, chosen ciphertext, K14 known.
    byte_location indexes the equivalent key K13' = IMC(K13), NOT K13.
    """

    def __init__(self, output_byte: int, round_key_14: np.ndarray) -> None:
        if output_byte not in (0, 1, 2, 3):
            raise ValueError(f"output_byte must be 0..3, not {output_byte}")
        self.output_byte = output_byte
        self.round_key_14 = np.asarray(round_key_14, dtype=np.uint8)
        self._known_part = _KnownPartCache(
            lambda data: inverse_mix_columns(
                INV_SBOX[inverse_shift_rows(data ^ self.round_key_14)]
            )
        )

    @staticmethod
    def ciphertext_byte_for(byte_location: int) -> int:
        # Row 0 is not moved by ISR, so varying C[4*col] makes exactly
        # column (byte_location // 4) of T vary.
        return 4 * (byte_location // 4)

    def calculate(self, known_data, byte_location, key_guess, meta=None) -> np.ndarray:
        known_part = self._known_part(known_data)
        s = INV_SBOX[known_part[:, byte_location] ^ np.uint8(key_guess)]

        row = byte_location % 4
        col = (byte_location // 4 + row) % 4
        return (
            BMUL[IMC[self.output_byte][row]][s]
            ^ known_part[:, 4 * col + self.output_byte]
        )


class Round13RegisterDeltaByteR1(Round13RegisterDeltaByte):
    """AES-256, chosen ciphertext, K14 known -- the HD(R1, R3) variant.

    For Xilinx bitstream decryption the register is effectively compared with
    the FIRST round's value R1, so the second cipher round leaks R1 ^ R3, not
    R2 ^ R3 (Moradi & Schneider, COSADE 2016, Sect. 3.3, Eqs. 6-7). That shifts
    the additive term from the transformed ciphertext c' = IMC(ISB(ISR(C ^ K14)))
    used by the R2 ^ R3 attack to the RAW ciphertext byte; the guessed, Sbox part
    (which recovers K13' = IMC(K13)) is identical. Use it against xilinx_fpga
    traces with --xilinx-ref first_round, where Round13RegisterDeltaByte fails.
    """

    def calculate(self, known_data, byte_location, key_guess, meta=None) -> np.ndarray:
        known_part = self._known_part(known_data)  # c' = R2
        s = INV_SBOX[known_part[:, byte_location] ^ np.uint8(key_guess)]
        row = byte_location % 4
        col = (byte_location // 4 + row) % 4
        return (
            BMUL[IMC[self.output_byte][row]][s]
            ^ known_data[:, 4 * col + self.output_byte]  # raw ciphertext, not c'
        )
