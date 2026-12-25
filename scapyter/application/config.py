"""Serializable analysis configurations.

A config captures everything needed to reproduce one analysis run. The GUI
fills one in, ``scapyter.application.analysis_runner`` executes it, and the
notebook exporter turns it into equivalent plain scapyter code.

Configs round-trip through JSON::

    config = CpaConfig(file_path="traces.h5", byte_locations=(0, 1))
    config.save("cpa.json")
    assert load_config("cpa.json") == config
"""

import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import ClassVar

from scapyter.domain.leakage_functions.leakage_functions import (
    HammingWeight,
    LeakageFunction,
    Value,
)
import numpy as np

from scapyter.domain.targets.targets import (
    DecryptLastRoundHD,
    DecryptRound13HD,
    InverseShiftRowInvSboxOutput,
    InvSboxInput,
    InvSboxInputOutputHammingDistance,
    InvSboxOutput,
    InvSboxPreviousTraceHD,
    SboxInput,
    SboxInputOutputHammingDistance,
    SboxOutput,
    ShiftRowsInvSboxXor,
    Target,
)
from scapyter.application.chosen_modes import CHOSEN_MODES, ChosenMode
from scapyter.domain.signal_processing.filters import FilterSpec
from scapyter.application.key_guesses import KeyGuessSpec
from scapyter.domain.value_object import DataSource, KeyByteGuesses, Range, RangeParameters

# Targets and leakage functions that need no constructor arguments, so they
# can be chosen by name from a GUI or a JSON file.
TARGETS: dict[str, type[Target]] = {
    "SboxOutput": SboxOutput,
    "SboxInput": SboxInput,
    "InvSboxOutput": InvSboxOutput,
    "InvSboxInput": InvSboxInput,
    "InvSboxPreviousTraceHD": InvSboxPreviousTraceHD,
    "InverseShiftRowInvSboxOutput": InverseShiftRowInvSboxOutput,
    "ShiftRowsInvSboxXor": ShiftRowsInvSboxXor,
    "SboxInputOutputHammingDistance": SboxInputOutputHammingDistance,
    "InvSboxInputOutputHammingDistance": InvSboxInputOutputHammingDistance,
    "DecryptLastRoundHD": DecryptLastRoundHD,
}

# the operation each target computes for one byte, for display
TARGET_FORMULAS: dict[str, str] = {
    "SboxOutput": "SB(PT ^ KEY)",
    "SboxInput": "PT ^ KEY",
    "InvSboxOutput": "ISB(CT ^ KEY)",
    "InvSboxInput": "CT ^ KEY",
    "InvSboxPreviousTraceHD": "ISB(CT ^ KEY) ^ ISB(CT_prev ^ KEY)   [CT_prev = previous trace]",
    "InverseShiftRowInvSboxOutput": "ISB(ISR(CT) ^ KEY)",
    "ShiftRowsInvSboxXor": "SR(CT) ^ ISB(CT ^ KEY)",
    "SboxInputOutputHammingDistance": "(PT ^ KEY) ^ SB(PT ^ KEY)",
    "InvSboxInputOutputHammingDistance": "(CT ^ KEY) ^ ISB(CT ^ KEY)",
    "DecryptLastRoundHD": "SB(BO ^ K0) ^ ISR(BO)   [BO = block_output]",
    "DecryptRound13HD": "SB(MC(R13) ^ K1) ^ ISR(R13), R13 = SR(SB(BO ^ K0))",
}
_BUILT_IN_TARGETS = frozenset(TARGET_FORMULAS)

# the same operation under two names, for plaintext and for ciphertext. Once the
# formula names the known data there is no difference left, so the GUI lists one;
# configs may use either name.
SAME_TARGETS: dict[str, str] = {"InvSboxInput": "SboxInput"}


def merged_target(name: str) -> str:
    """The name under which the GUI lists target ``name``."""
    return SAME_TARGETS.get(name, name)


def target_formula(name: str, data_field: str | None = None) -> str | None:
    """The operation of a target, with PT / CT replaced by the known data field.

    Formulas of custom targets are shown as their author wrote them.
    """
    formula = TARGET_FORMULAS.get(name)
    if formula is None or data_field is None or name not in _BUILT_IN_TARGETS:
        return formula
    return re.sub(r"\b(PT|CT)(?=_prev\b|\b)", lambda _: data_field, formula)


@dataclass(frozen=True)
class KeyedTarget:
    """A target that is built from one round key the attack already knows,
    e.g. a later-round attack that needs the key found by an earlier one."""

    target_class: type[Target]
    round_key_name: str  # for display, e.g. "K0"
    round_key_kwarg: str  # the constructor's keyword, e.g. "round_key_0"

    def build(self, round_key: bytes) -> Target:
        key = np.frombuffer(round_key, dtype=np.uint8)
        return self.target_class(**{self.round_key_kwarg: key})


# Targets selectable by name in CPA that also need a round key (CpaConfig.round_key).
KEYED_TARGETS: dict[str, KeyedTarget] = {
    "DecryptRound13HD": KeyedTarget(DecryptRound13HD, "K0", "round_key_0"),
}


def target_options(include_keyed: bool = False, data_field: str | None = None) -> dict[str, str]:
    """Dropdown labels (name and operation) mapped to target names.

    include_keyed adds the targets that need a round key, for analyses whose
    config can carry one (CPA).
    data_field writes the operations with that known data field instead of
    PT / CT, and lists targets that are then the same only once.
    """
    names = [*TARGETS, *(KEYED_TARGETS if include_keyed else ())]
    if data_field is not None:
        names = [name for name in names if merged_target(name) == name]
    formulas = {name: target_formula(name, data_field) for name in names}
    return {f"{name}: {formula}" if formula else name: name for name, formula in formulas.items()}


def build_target(name: str, round_key: bytes | None = None) -> Target:
    """Instantiate a target by name; keyed targets need their round key."""
    if name in KEYED_TARGETS:
        keyed = KEYED_TARGETS[name]
        if round_key is None:
            raise ValueError(f"{name} needs the round key {keyed.round_key_name}")
        return keyed.build(round_key)
    return TARGETS[name]()


LEAKAGE_FUNCTIONS: dict[str, type[LeakageFunction]] = {
    "HammingWeight": HammingWeight,
    "Value": Value,
}

# the usual known-data fields; any other metadata field can be used too
DATA_SOURCES = tuple(source.value for source in DataSource)


def _range_to_json(value: Range | None) -> list[int] | None:
    return None if value is None else [value.start, value.end]


def _range_from_json(value) -> Range | None:
    if value is None:
        return None
    if isinstance(value, Range):
        return value
    start, end = value
    return Range(int(start), int(end))


def _parse_hex(value: str, name: str) -> bytes:
    cleaned = value.replace(" ", "").replace(":", "")
    if cleaned.lower().startswith("0x"):
        cleaned = cleaned[2:]
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        raise ValueError(f"{name} must be a hex string, got {value!r}") from None


def _check_key_guesses(spec: str, known_key: str | None) -> None:
    parsed = KeyGuessSpec.parse(spec)  # raises on bad syntax
    if parsed.needs_known_key and known_key is None:
        raise ValueError(f"key_guesses {spec!r} needs a known key")


def _check_model_fields(config, allow_keyed: bool = False) -> None:
    """Validate data_source/target/leakage_function/byte_locations.

    allow_keyed: accept KEYED_TARGETS too (the config carries a round key).
    """
    object.__setattr__(
        config, "byte_locations", tuple(int(b) for b in config.byte_locations)
    )
    # any metadata field; whether it fits is checked against the file at run time
    if not isinstance(config.data_source, str) or not config.data_source.strip():
        raise ValueError("data_source must name a metadata field, e.g. 'plaintext'")
    allowed = [*TARGETS, *(KEYED_TARGETS if allow_keyed else ())]
    if config.target not in allowed:
        raise ValueError(f"target must be one of {sorted(allowed)}, got {config.target!r}")
    if config.leakage_function not in LEAKAGE_FUNCTIONS:
        raise ValueError(
            f"leakage_function must be one of {sorted(LEAKAGE_FUNCTIONS)}, "
            f"got {config.leakage_function!r}"
        )
    byte_locations = config.byte_locations
    if not byte_locations:
        raise ValueError("byte_locations must not be empty")
    if len(set(byte_locations)) != len(byte_locations):
        raise ValueError("byte_locations must not contain duplicates")
    if any(not 0 <= b < 16 for b in byte_locations):
        raise ValueError("byte_locations must be between 0 and 15")


@dataclass(frozen=True)
class AnalysisConfig:
    """Fields shared by every analysis.

    trace_range / sample_range of None mean "the whole file".
    """

    ANALYSIS: ClassVar[str] = ""

    file_path: str
    trace_range: Range | None = None
    sample_range: Range | None = None
    batch_size: int = 200

    def __post_init__(self):
        object.__setattr__(self, "file_path", str(self.file_path))
        object.__setattr__(self, "trace_range", _range_from_json(self.trace_range))
        object.__setattr__(self, "sample_range", _range_from_json(self.sample_range))

        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        for name in ("trace_range", "sample_range"):
            value = getattr(self, name)
            if value is not None and (value.start < 0 or not value.is_valid):
                raise ValueError(f"{name} {value.as_tuple} is not a valid range")

    def resolve_ranges(self, trace_count: int, sample_count: int) -> RangeParameters:
        """Fill in the defaults for a file and check the ranges fit inside it."""
        trace_range = self.trace_range or Range(0, trace_count)
        sample_range = self.sample_range or Range(0, sample_count)

        if trace_range.end > trace_count:
            raise ValueError(
                f"trace_range {trace_range.as_tuple} exceeds the file's "
                f"{trace_count} traces"
            )
        if sample_range.end > sample_count:
            raise ValueError(
                f"sample_range {sample_range.as_tuple} exceeds the file's "
                f"{sample_count} samples"
            )
        return RangeParameters(trace_range=trace_range, sample_range=sample_range)

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        data = asdict(self)
        data["trace_range"] = _range_to_json(self.trace_range)
        data["sample_range"] = _range_to_json(self.sample_range)
        for key, value in data.items():
            if isinstance(value, tuple):
                data[key] = list(value)
        return {"analysis": self.ANALYSIS, **data}

    @classmethod
    def from_dict(cls, data: dict) -> "AnalysisConfig":
        data = dict(data)
        analysis = data.pop("analysis", cls.ANALYSIS)
        if analysis != cls.ANALYSIS:
            raise ValueError(
                f"Config is for {analysis!r} analysis, not {cls.ANALYSIS!r}"
            )
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown {cls.ANALYSIS} config fields: {unknown}")
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")


@dataclass(frozen=True)
class TvlaConfig(AnalysisConfig):
    """Fixed-vs-random TVLA.

    fixed_value: hex string of the fixed group's value in ``group_field``;
    None detects it as the most common value.
    step_size: also compute the t-test after every ``step_size`` traces
    (progressive TVLA); None computes it once, over the whole range.
    """

    ANALYSIS: ClassVar[str] = "tvla"

    group_field: str = "plaintext"
    fixed_value: str | None = None
    threshold: float = 4.5
    step_size: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.fixed_value is not None:
            if self.fixed_value.strip() == "":
                object.__setattr__(self, "fixed_value", None)
            else:
                self.fixed_value_bytes  # validate
        if self.threshold <= 0:
            raise ValueError("threshold must be greater than 0")
        if self.step_size is not None and self.step_size <= 0:
            raise ValueError("step_size must be greater than 0")

    @property
    def fixed_value_bytes(self) -> bytes | None:
        if self.fixed_value is None:
            return None
        return _parse_hex(self.fixed_value, "fixed_value")


@dataclass(frozen=True)
class CpaConfig(AnalysisConfig):
    """Correlation power analysis over one or more key bytes.

    known_key: optional hex key (16 bytes) used to report the rank of the
    correct key byte, and by key_guesses "known"/"known+N". It is the key the
    target recovers (e.g. K1 for DecryptRound13HD).
    key_guesses: which key-byte values to test, see
    ``scapyter.application.key_guesses`` ("all", "known", "known+20",
    "0x00-0x0F, 0x2B").
    round_key: hex round key (16 bytes) that a KEYED_TARGETS target needs,
    e.g. K0 for DecryptRound13HD; must be None for other targets.
    order: 1 correlates with the samples; 2 with their squared distance from the
    mean (univariate second order, for masked implementations that handle both
    shares at the same time).
    second_window: with order 2, a second sample range: correlate with the
    centred product of every sample of ``sample_range`` with every sample of this
    one (bivariate, for shares handled at different times). Keep both small.
    use_gpu: for bivariate CPA, correlate on the GPU (needs PyTorch with CUDA)
        in float32; None decides by the number of sample pairs. Must be None
        without a second_window.
    """

    ANALYSIS: ClassVar[str] = "cpa"

    data_source: str = DataSource.PLAINTEXT.value
    target: str = "SboxOutput"
    leakage_function: str = "HammingWeight"
    byte_locations: tuple[int, ...] = field(default_factory=lambda: tuple(range(16)))
    known_key: str | None = None
    key_guesses: str = "all"
    round_key: str | None = None
    order: int = 1
    second_window: Range | None = None
    use_gpu: bool | None = None

    def __post_init__(self):
        super().__post_init__()
        _check_model_fields(self, allow_keyed=True)
        if self.order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, not {self.order!r}")
        window = _range_from_json(self.second_window)
        object.__setattr__(self, "second_window", window)
        if window is not None:
            if self.order != 2:
                raise ValueError("second_window needs order 2")
            if window.start < 0 or not window.is_valid:
                raise ValueError(f"second_window {window.as_tuple} is not a valid range")
        if self.use_gpu is not None and window is None:
            raise ValueError("use_gpu applies to bivariate CPA; set a second_window")

        if self.round_key is not None and self.round_key.strip() == "":
            object.__setattr__(self, "round_key", None)
        keyed = KEYED_TARGETS.get(self.target)
        if keyed is not None:
            if self.round_key is None:
                raise ValueError(f"target {self.target} needs the round key {keyed.round_key_name}")
            if len(self.round_key_bytes) != 16:
                raise ValueError(
                    f"round_key {keyed.round_key_name} must be 16 bytes (32 hex characters)"
                )
        elif self.round_key is not None:
            raise ValueError(f"target {self.target} takes no round key")

        if self.known_key is not None:
            if self.known_key.strip() == "":
                object.__setattr__(self, "known_key", None)
            elif len(self.known_key_bytes) != 16:
                raise ValueError("known_key must be 16 bytes (32 hex characters)")
        _check_key_guesses(self.key_guesses, self.known_key)

    @property
    def known_key_bytes(self) -> bytes | None:
        if self.known_key is None:
            return None
        return _parse_hex(self.known_key, "known_key")

    @property
    def round_key_bytes(self) -> bytes | None:
        if self.round_key is None:
            return None
        return _parse_hex(self.round_key, "round_key")

    def resolve_ranges(self, trace_count: int, sample_count: int) -> RangeParameters:
        if self.second_window is not None and self.second_window.end > sample_count:
            raise ValueError(
                f"second_window {self.second_window.as_tuple} exceeds the file's "
                f"{sample_count} samples"
            )
        return super().resolve_ranges(trace_count, sample_count)

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "second_window": _range_to_json(self.second_window),
            "use_gpu": self.use_gpu,
        }

    def build_target(self) -> Target:
        return build_target(self.target, self.round_key_bytes)

    def guesses_for(self, byte_location: int) -> KeyByteGuesses:
        return KeyGuessSpec.parse(self.key_guesses).for_byte(byte_location, self.known_key_bytes)



@dataclass(frozen=True)
class ChosenGroup:
    """Key bytes attacked together with one block of traces."""

    byte_locations: tuple[int, ...]
    trace_range: Range

    def __post_init__(self):
        object.__setattr__(
            self, "byte_locations", tuple(int(b) for b in self.byte_locations)
        )
        object.__setattr__(self, "trace_range", _range_from_json(self.trace_range))
        if not self.byte_locations:
            raise ValueError("a group must attack at least one byte")
        if any(not 0 <= b < 16 for b in self.byte_locations):
            raise ValueError("group byte locations must be between 0 and 15")
        if self.trace_range.start < 0 or not self.trace_range.is_valid:
            raise ValueError(f"group trace range {self.trace_range.as_tuple} is not valid")

    def to_dict(self) -> dict:
        return {
            "byte_locations": list(self.byte_locations),
            "trace_range": _range_to_json(self.trace_range),
        }

    @classmethod
    def coerce(cls, value) -> "ChosenGroup":
        if isinstance(value, ChosenGroup):
            return value
        return cls(**value)


@dataclass(frozen=True)
class ChosenConfig(AnalysisConfig):
    """Chosen-plaintext/ciphertext register attack (sum of 32 bit-CPAs).

    groups: which key bytes to attack with which block of traces. Empty means
        detect the blocks automatically within ``trace_range`` at run time.
    round_key: hex key the mode's target needs (K0 or K14), if any.
    known_key: optional hex *master* key, used to report ranks; the key the
        mode actually recovers is derived from it (and used by key_guesses
        "known"/"known+N").
    key_guesses: which key-byte values to test (see CpaConfig).
    data_source: metadata field with the known data. None means the mode's
        own field (plaintext or ciphertext); any other field of 16 bytes per
        trace can be used instead, e.g. a second ciphertext field.
    use_gpu: correlate on the GPU, in float32; needs PyTorch with CUDA. None
        uses it for long traces only. The CPU is used if there is no usable GPU.
    """

    ANALYSIS: ClassVar[str] = "chosen"

    mode: str = "chosen_plaintext"
    groups: tuple[ChosenGroup, ...] = ()
    round_key: str | None = None
    known_key: str | None = None
    key_guesses: str = "all"
    data_source: str | None = None
    use_gpu: bool | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.mode not in CHOSEN_MODES:
            raise ValueError(
                f"mode must be one of {sorted(CHOSEN_MODES)}, got {self.mode!r}"
            )
        object.__setattr__(
            self, "groups", tuple(ChosenGroup.coerce(g) for g in self.groups)
        )

        attacked = [b for group in self.groups for b in group.byte_locations]
        duplicates = sorted({b for b in attacked if attacked.count(b) > 1})
        if duplicates:
            raise ValueError(f"key bytes {duplicates} appear in more than one group")

        for name in ("round_key", "known_key", "data_source"):
            value = getattr(self, name)
            if value is not None and value.strip() == "":
                object.__setattr__(self, name, None)

        if self.mode_info.needs_round_key:
            if self.round_key is None:
                raise ValueError(
                    f"{self.mode_info.label} needs round_key ({self.mode_info.round_key_name})"
                )
            if len(self.round_key_bytes) != 16:
                raise ValueError("round_key must be 16 bytes (32 hex characters)")
        elif self.round_key is not None:
            raise ValueError(f"{self.mode_info.label} does not use a round_key")

        if self.known_key is not None:
            length = self.mode_info.master_key_length
            if len(self.known_key_bytes) != length:
                raise ValueError(
                    f"known_key must be the {length}-byte master key "
                    f"({2 * length} hex characters)"
                )
        _check_key_guesses(self.key_guesses, self.known_key)

    @property
    def mode_info(self) -> ChosenMode:
        return CHOSEN_MODES[self.mode]

    @property
    def data_field(self) -> str:
        """The metadata field read as the known data."""
        return self.data_source or self.mode_info.data_source.value

    @property
    def round_key_bytes(self) -> bytes | None:
        return None if self.round_key is None else _parse_hex(self.round_key, "round_key")

    @property
    def known_key_bytes(self) -> bytes | None:
        return None if self.known_key is None else _parse_hex(self.known_key, "known_key")

    @property
    def expected_key(self) -> bytes | None:
        """The key this attack recovers, derived from known_key."""
        key = self.known_key_bytes
        return None if key is None else self.mode_info.expected_key(key)

    def check_groups_fit(self, trace_count: int) -> None:
        for group in self.groups:
            if group.trace_range.end > trace_count:
                raise ValueError(
                    f"group {list(group.byte_locations)} trace range "
                    f"{group.trace_range.as_tuple} exceeds the file's {trace_count} traces"
                )

    def guesses_for(self, byte_location: int) -> KeyByteGuesses:
        return KeyGuessSpec.parse(self.key_guesses).for_byte(byte_location, self.expected_key)


    def to_dict(self) -> dict:
        data = super().to_dict()
        data["groups"] = [group.to_dict() for group in self.groups]
        return data


@dataclass(frozen=True)
class SnrConfig(AnalysisConfig):
    """Signal-to-noise ratio of each key byte's intermediate value.

    Traces are grouped by ``leakage_function(target(data, key byte))`` with
    the correct key, so ``known_key`` is required. "Value" groups by the
    full byte (256 classes); "HammingWeight" by its weight (9 classes).
    """

    ANALYSIS: ClassVar[str] = "snr"

    data_source: str = DataSource.PLAINTEXT.value
    target: str = "SboxOutput"
    leakage_function: str = "Value"
    byte_locations: tuple[int, ...] = field(default_factory=lambda: tuple(range(16)))
    known_key: str | None = None

    def __post_init__(self):
        super().__post_init__()
        _check_model_fields(self)
        if self.known_key is not None and self.known_key.strip() == "":
            object.__setattr__(self, "known_key", None)
        if self.known_key is None:
            raise ValueError(
                "SNR needs the known key (traces are grouped by the correct key's values)"
            )
        if len(self.known_key_bytes) != 16:
            raise ValueError("known_key must be 16 bytes (32 hex characters)")

    @property
    def known_key_bytes(self) -> bytes:
        return _parse_hex(self.known_key, "known_key")


RESYNC_PAD_MODES = ("edge", "zero")
MAX_REFINE_ITERATIONS = 10
# alignment: a small file of shifts, applied when traces are read
# copy: a new trace file with the aligned traces
RESYNC_OUTPUT_MODES = ("alignment", "copy")


@dataclass(frozen=True)
class ResyncConfig(AnalysisConfig):
    """Align traces by normalized cross-correlation and write a new file.

    The window ``reference_window`` of trace ``reference_trace`` is searched
    for within ``max_shift`` samples either side in every trace of
    ``trace_range``; each trace is shifted so the best match lines up with
    the reference. Every sample of the trace is kept, so ``sample_range``
    must stay None.

    min_score: drop traces whose best match has a correlation below this
        (-1..1); None keeps every trace.
    max_runner_up: drop traces whose runner-up match (the best position
        outside the best peak) scores at least this share of the best
        (0..1], e.g. 0.95: their shift is uncertain, often by a whole clock
        period. None keeps them.
    output_mode: "alignment" writes a small file of per-trace shifts that is
        opened like a trace file (the traces are shifted as they are read);
        "copy" writes the aligned traces to a new trace file.
    output_path: file to write; empty means ``<input>.resync.h5``
        (alignment) or ``<input>_resync.h5`` (copy) next to the input.
    subsample: find shifts between samples (parabolic fit of the
        correlation peak) and interpolate traces when shifting them. Aligned
        traces are then floats (volts), even from a raw file.
    refine_iterations: replace the single reference trace's window by the
        mean of the aligned windows of ``refine_traces`` traces, this many
        times (0: use the reference trace as is). Averaging removes the
        reference's own noise, so every trace matches more reliably.
    refine_traces: how many traces (from the start of ``trace_range``)
        build the refined reference.
    """

    ANALYSIS: ClassVar[str] = "resync"

    reference_trace: int = 0
    reference_window: Range | None = None
    max_shift: int = 50
    min_score: float | None = None
    max_runner_up: float | None = None
    pad_mode: str = "edge"
    output_mode: str = "alignment"
    output_path: str = ""
    subsample: bool = False
    refine_iterations: int = 0
    refine_traces: int = 500

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "reference_window", _range_from_json(self.reference_window))
        if not 0 <= self.refine_iterations <= MAX_REFINE_ITERATIONS:
            raise ValueError(f"refine_iterations must be between 0 and {MAX_REFINE_ITERATIONS}")
        if self.refine_traces < 2:
            raise ValueError("refine_traces must be at least 2")
        object.__setattr__(self, "output_path", str(self.output_path or ""))
        if self.sample_range is not None:
            raise ValueError("resync keeps every sample; leave sample_range empty")
        if self.reference_window is None:
            raise ValueError("reference_window is required (the feature to align on)")
        window = self.reference_window
        if window.start < 0 or not window.is_valid or window.count < 2:
            raise ValueError(f"reference_window {window.as_tuple} is not a valid range")
        if self.reference_trace < 0:
            raise ValueError("reference_trace must not be negative")
        if self.max_shift < 0:
            raise ValueError("max_shift must not be negative")
        if self.min_score is not None and not -1.0 <= self.min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1")
        if self.max_runner_up is not None and not 0.0 < self.max_runner_up <= 1.0:
            raise ValueError("max_runner_up must be above 0 and at most 1")
        if self.pad_mode not in RESYNC_PAD_MODES:
            raise ValueError(f"pad_mode must be one of {RESYNC_PAD_MODES}, got {self.pad_mode!r}")
        if self.output_mode not in RESYNC_OUTPUT_MODES:
            raise ValueError(
                f"output_mode must be one of {RESYNC_OUTPUT_MODES}, got {self.output_mode!r}"
            )
        if Path(self.resolved_output_path).resolve() == Path(self.file_path).resolve():
            raise ValueError("output_path must differ from the input trace file")

    @property
    def resolved_output_path(self) -> str:
        if self.output_path:
            return str(Path(self.output_path).expanduser())
        return str(default_resync_output(self.file_path, self.output_mode))

    def search_range(self, sample_count: int) -> Range:
        """The window widened by max_shift on both sides, clipped to the trace."""
        window = self.reference_window
        return Range(
            max(0, window.start - self.max_shift),
            min(sample_count, window.end + self.max_shift),
        )

    def check_fits(self, trace_count: int, sample_count: int) -> None:
        if self.reference_trace >= trace_count:
            raise ValueError(
                f"reference_trace {self.reference_trace} is beyond the file's {trace_count} traces"
            )
        if self.reference_window.end > sample_count:
            raise ValueError(
                f"reference_window {self.reference_window.as_tuple} exceeds the "
                f"file's {sample_count} samples"
            )

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["reference_window"] = _range_to_json(self.reference_window)
        return data


def default_resync_output(file_path: str | Path, output_mode: str = "alignment") -> Path:
    path = Path(file_path).expanduser()
    if output_mode == "copy":
        return path.with_name(f"{path.stem}_resync.h5")
    return path.with_name(f"{path.stem}.resync.h5")


@dataclass(frozen=True)
class SliceConfig(AnalysisConfig):
    """Copy part of a trace file to a new trace file.

    Keeps the traces of ``trace_range`` and the samples of ``sample_range``
    (None: all), every ``step``-th sample, with every metadata field. Raw
    files stay raw (int16 codes and their scaling); the sample period is
    multiplied by ``step``. A step above 1 drops samples without filtering:
    low-pass the traces first (Frequency tab) if they hold frequencies above
    the new Nyquist frequency.

    output_path: file to write; empty means ``<input>_slice.h5``.
    """

    ANALYSIS: ClassVar[str] = "slice"

    step: int = 1
    output_path: str = ""

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "output_path", str(self.output_path or ""))
        if self.step < 1:
            raise ValueError("step must be at least 1")
        if Path(self.resolved_output_path).resolve() == Path(self.file_path).resolve():
            raise ValueError("output_path must differ from the input trace file")

    @property
    def resolved_output_path(self) -> str:
        if self.output_path:
            return str(Path(self.output_path).expanduser())
        return str(_derived_output(self.file_path, "slice"))


@dataclass(frozen=True)
class ElasticConfig(AnalysisConfig):
    """Elastic alignment (DTW) of a region of every trace, written to a new
    trace file.

    ``sample_range`` is the region to align (None: whole traces); the output
    holds only those samples, as float32 volts with every metadata field.
    Each trace is warped onto the reference (trace ``reference_trace`` over
    the region, refined ``refine_iterations`` times into the mean of the
    first ``refine_traces`` warped traces). See
    ``scapyter.domain.signal_processing.resync.elastic`` for band, smooth
    and penalty. Remove large global shifts first (resync), so ``band`` only
    has to cover the local drift.

    output_path: file to write; empty means ``<input>_elastic.h5``.
    """

    ANALYSIS: ClassVar[str] = "elastic"

    reference_trace: int = 0
    band: int = 20
    smooth: int = 3
    penalty: float = 1.0
    refine_iterations: int = 2
    refine_traces: int = 200
    output_path: str = ""

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "output_path", str(self.output_path or ""))
        if self.reference_trace < 0:
            raise ValueError("reference_trace must not be negative")
        if self.band < 1:
            raise ValueError("band must be at least 1 sample")
        if self.smooth < 0:
            raise ValueError("smooth must not be negative")
        if self.penalty < 0:
            raise ValueError("penalty must not be negative")
        if not 0 <= self.refine_iterations <= MAX_REFINE_ITERATIONS:
            raise ValueError(f"refine_iterations must be between 0 and {MAX_REFINE_ITERATIONS}")
        if self.refine_traces < 2:
            raise ValueError("refine_traces must be at least 2")
        if Path(self.resolved_output_path).resolve() == Path(self.file_path).resolve():
            raise ValueError("output_path must differ from the input trace file")

    @property
    def resolved_output_path(self) -> str:
        if self.output_path:
            return str(Path(self.output_path).expanduser())
        return str(_derived_output(self.file_path, "elastic"))

    def check_fits(self, trace_count: int, sample_count: int) -> None:
        region = self.resolve_ranges(trace_count, sample_count).sample_range
        if self.reference_trace >= trace_count:
            raise ValueError(
                f"reference_trace {self.reference_trace} is beyond the file's {trace_count} traces"
            )
        if self.band >= region.count:
            raise ValueError(
                f"band {self.band} must be smaller than the region ({region.count} samples)"
            )


@dataclass(frozen=True)
class FilterConfig(AnalysisConfig):
    """Filter every trace and write the result to a new trace file.

    The traces of ``trace_range`` are read over ``sample_range`` (None: every
    sample), filtered one by one, and written as float32 volts with all their
    metadata. Open the output like any trace file to analyse filtered traces.

    The filter fields are those of ``FilterSpec``; frequencies are in Hz for
    ``sample_rate`` (use 1.0 when the file has no sample period: frequencies
    are then in cycles per sample).

    output_path: file to write; empty means ``<input>_filtered.h5``.
    """

    ANALYSIS: ClassVar[str] = "filter"

    kind: str = "lowpass"
    design: str = "butter"
    order: int = 4
    cutoff: float = 0.1
    cutoff_high: float | None = None
    sample_rate: float = 1.0
    ripple_db: float = 1.0
    attenuation_db: float = 40.0
    notch_q: float = 30.0
    zero_phase: bool = True
    output_path: str = ""

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "output_path", str(self.output_path or ""))
        self.filter_spec  # validate
        if Path(self.resolved_output_path).resolve() == Path(self.file_path).resolve():
            raise ValueError("output_path must differ from the input trace file")

    @property
    def filter_spec(self) -> FilterSpec:
        return FilterSpec(
            kind=self.kind,
            design=self.design,
            order=self.order,
            cutoff=self.cutoff,
            cutoff_high=self.cutoff_high,
            sample_rate=self.sample_rate,
            ripple_db=self.ripple_db,
            attenuation_db=self.attenuation_db,
            notch_q=self.notch_q,
            zero_phase=self.zero_phase,
        )

    @property
    def resolved_output_path(self) -> str:
        if self.output_path:
            return str(Path(self.output_path).expanduser())
        return str(default_filter_output(self.file_path))


def _derived_output(file_path: str | Path, suffix: str) -> Path:
    path = Path(file_path).expanduser()
    # an alignment file is named <traces>.resync.h5: keep it readable
    stem = path.name[: -len(".h5")] if path.name.endswith(".h5") else path.stem
    return path.with_name(f"{stem.replace('.', '_')}_{suffix}.h5")


def default_filter_output(file_path: str | Path) -> Path:
    return _derived_output(file_path, "filtered")


def default_slice_output(file_path: str | Path) -> Path:
    return _derived_output(file_path, "slice")


def default_elastic_output(file_path: str | Path) -> Path:
    return _derived_output(file_path, "elastic")


CONFIG_TYPES: dict[str, type[AnalysisConfig]] = {
    TvlaConfig.ANALYSIS: TvlaConfig,
    CpaConfig.ANALYSIS: CpaConfig,
    ChosenConfig.ANALYSIS: ChosenConfig,
    ResyncConfig.ANALYSIS: ResyncConfig,
    SnrConfig.ANALYSIS: SnrConfig,
    FilterConfig.ANALYSIS: FilterConfig,
    ElasticConfig.ANALYSIS: ElasticConfig,
    SliceConfig.ANALYSIS: SliceConfig,
}


def config_from_dict(data: dict) -> AnalysisConfig:
    analysis = data.get("analysis")
    if analysis not in CONFIG_TYPES:
        raise ValueError(
            f"Unknown analysis {analysis!r}; expected one of {sorted(CONFIG_TYPES)}"
        )
    return CONFIG_TYPES[analysis].from_dict(data)


def config_from_json(text: str) -> AnalysisConfig:
    return config_from_dict(json.loads(text))


def load_config(path: str | Path) -> AnalysisConfig:
    return config_from_json(Path(path).read_text())
