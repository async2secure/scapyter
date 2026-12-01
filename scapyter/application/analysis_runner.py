"""Run an analysis from its config.

This is the single entry point used by the GUI. The notebook exporter writes
out the same steps as plain code, and the tests check both give identical
results.
"""

from dataclasses import dataclass

import numpy as np

from scapyter.application.analysis.correlation.chosen_analysis.chosen_analysis_service import (
    ChosenRegisterAttack,
)
from scapyter.application.analysis.correlation.multiple_correlation_service import (
    MultiCorrelationService,
)
from scapyter.application.analysis.models.attack_group import AttackGroup
from scapyter.application.chosen_modes import ChosenMode
from scapyter.application.config import (
    LEAKAGE_FUNCTIONS,
    TARGETS,
    AnalysisConfig,
    ChosenConfig,
    ChosenGroup,
    CpaConfig,
    TvlaConfig,
)
from scapyter.application.key_guesses import KeyGuessSpec
from scapyter.application.memory import (
    MemoryEstimate,
    estimate_cpa,
    estimate_tvla,
    fit_batch_size,
    format_bytes,
)
from scapyter.application import memory as _memory
from scapyter.application.trace.trace_batch_service import TraceBatchService
from scapyter.domain.analysis.correlation.cpa import CpaCorrelation
from scapyter.domain.analysis.correlation.key_ranking import (
    best_guess,
    key_rank,
    peak_correlations,
)
from scapyter.domain.analysis.correlation.value_objects.correlation_functions import (
    CorrelationFunction,
)
from scapyter.domain.analysis.chosen.group_detection import attackable_bytes, detect_blocks
from scapyter.domain.analysis.tvla.service import TvlaService
from scapyter.domain.leakage_model.leakage_model import LeakageModel
from scapyter.domain.progress import ProgressCallback
from scapyter.domain.tvla.value_objects import TvlaResult
from scapyter.domain.value_object import (
    CpaByteResult,
    DataSource,
    KeyByteGuesses,
    Range,
    RangeParameters,
)
from scapyter.infrastructure.h5.readers.h5_project_file_reader import (
    H5ProjectFileReader,
)


# ---------------------------------------------------------------------- #
# TVLA
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class TvlaReport:
    config: TvlaConfig
    result: TvlaResult

    @property
    def max_abs_t(self) -> float:
        return float(np.max(np.abs(self.result.t_scores)))

    @property
    def leaking_samples(self) -> np.ndarray:
        """Absolute sample indices where |t| exceeds the threshold."""
        mask = np.abs(self.result.t_scores) > self.config.threshold
        return np.flatnonzero(mask) + self.result.sample_start

    @property
    def passed(self) -> bool:
        return len(self.leaking_samples) == 0


def run_tvla(
    config: TvlaConfig,
    on_progress: ProgressCallback | None = None,
    check_memory: bool = True,
) -> TvlaReport:
    with H5ProjectFileReader(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        if check_memory:
            ensure_fits(config, reader.trace_count, reader.sample_count)

        fixed_value = config.fixed_value_bytes
        service = TvlaService(
            project_file_reader=reader,
            range_parameters=range_parameters,
            group_field=config.group_field,
            fixed_value=None if fixed_value is None else np.frombuffer(fixed_value, np.uint8),
        )
        result = service.calculate(
            batch_size=fit_batch_size(config.batch_size, range_parameters.sample_count),
            on_progress=on_progress,
        )

    return TvlaReport(config=config, result=result)


# ---------------------------------------------------------------------- #
# Key recovery reports (CPA and chosen-input attacks)
# ---------------------------------------------------------------------- #
class KeyRecoveryReport:
    """Shared queries over per-byte results. Subclasses provide ``results``,
    ``sample_start``, ``expected_key`` and ``score_label``."""

    results: list[CpaByteResult]
    score_label = "Correlation"

    @property
    def sample_start(self) -> int:
        raise NotImplementedError

    @property
    def expected_key(self) -> bytes | None:
        """The correct key for the attacked bytes, if known."""
        raise NotImplementedError

    def result_for(self, byte_index: int) -> CpaByteResult:
        for result in self.results:
            if result.byte_index == byte_index:
                return result
        raise KeyError(f"Byte {byte_index} was not attacked")

    @property
    def recovered_bytes(self) -> dict[int, int]:
        return {r.byte_index: best_guess(r) for r in self.results}

    @property
    def known_key_ranks(self) -> dict[int, int | None] | None:
        """Rank of the correct key byte for each attacked byte (0 = recovered)."""
        key = self.expected_key
        if key is None:
            return None
        return {r.byte_index: key_rank(r, key[r.byte_index]) for r in self.results}

    def peak_correlations(self, byte_index: int) -> np.ndarray:
        return peak_correlations(self.result_for(byte_index))


# ---------------------------------------------------------------------- #
# CPA
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class CpaReport(KeyRecoveryReport):
    config: CpaConfig
    range_parameters: RangeParameters
    results: list[CpaByteResult]

    @property
    def sample_start(self) -> int:
        return self.range_parameters.sample_range.start

    @property
    def expected_key(self) -> bytes | None:
        return self.config.known_key_bytes


def build_correlation_functions(config: CpaConfig) -> list[CorrelationFunction]:
    target = TARGETS[config.target]()
    leakage_function = LEAKAGE_FUNCTIONS[config.leakage_function]()
    return [
        CorrelationFunction(
            correlation=CpaCorrelation(),
            leakage_model=LeakageModel(
                target=target,
                leakage_function=leakage_function,
                byte_location=byte_location,
                key_byte_guesses=config.guesses_for(byte_location),
            ),
        )
        for byte_location in config.byte_locations
    ]


def run_cpa(
    config: CpaConfig,
    on_progress: ProgressCallback | None = None,
    check_memory: bool = True,
) -> CpaReport:
    with H5ProjectFileReader(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        if check_memory:
            ensure_fits(config, reader.trace_count, reader.sample_count)

        service = MultiCorrelationService(
            trace_batch_service=TraceBatchService(range_parameters, reader),
            data_source=DataSource(config.data_source),
        )
        results = service.run(
            build_correlation_functions(config),
            batch_size=fit_batch_size(config.batch_size, range_parameters.sample_count),
            on_progress=on_progress,
        )

    return CpaReport(config=config, range_parameters=range_parameters, results=results)


# ---------------------------------------------------------------------- #
# Chosen plaintext / ciphertext register attack
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChosenReport(KeyRecoveryReport):
    config: ChosenConfig
    groups: tuple[ChosenGroup, ...]  # the groups actually attacked
    range_parameters: RangeParameters  # sample range used; trace range = detection scope
    results: list[CpaByteResult]

    score_label = "Σ|correlation|"

    @property
    def sample_start(self) -> int:
        return self.range_parameters.sample_range.start

    @property
    def expected_key(self) -> bytes | None:
        return self.config.expected_key


def detect_chosen_groups(
    reader,
    mode: ChosenMode,
    trace_range: Range,
    round_key: bytes | None = None,
    min_traces: int = 5,
) -> list[ChosenGroup]:
    """Find the trace blocks of a chosen-input capture and the key bytes each
    one can attack with ``mode``'s target.

    The round key only affects *which* bytes vary, not whether they do, so a
    placeholder is used when it is not known yet.
    """
    known = np.asarray(reader.get_metadata(mode.data_source.value, trace_range))
    factory = mode.target_factory(round_key or bytes(16) if mode.needs_round_key else None)

    groups = []
    taken: set[int] = set()
    for block in detect_blocks(known, min_traces=min_traces):
        if block.end - block.start < 2:
            continue
        found = attackable_bytes(factory, known[block.start : block.end])
        new = [b for b in found if b not in taken]
        if not new:
            continue
        taken.update(new)
        groups.append(
            ChosenGroup(
                byte_locations=tuple(new),
                trace_range=Range(trace_range.start + block.start, trace_range.start + block.end),
            )
        )

    if not groups:
        raise ValueError(
            f"No trace block lets {mode.label} attack any key byte. "
            f"Is this a chosen-{mode.data_source.value} data set?"
        )
    return groups


def run_chosen(
    config: ChosenConfig,
    on_progress: ProgressCallback | None = None,
    check_memory: bool = True,
) -> ChosenReport:
    mode = config.mode_info
    with H5ProjectFileReader(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        config.check_groups_fit(reader.trace_count)
        if check_memory:
            ensure_fits(config, reader.trace_count, reader.sample_count)

        groups = config.groups or tuple(
            detect_chosen_groups(
                reader, mode, range_parameters.trace_range, config.round_key_bytes
            )
        )

        attack = ChosenRegisterAttack(
            project_file_reader=reader,
            data_source=mode.data_source,
            target_factory=mode.target_factory(config.round_key_bytes),
            key_guesses=config.guesses_for,
        )
        results = attack.attack_groups(
            [
                AttackGroup(
                    byte_locations=list(group.byte_locations),
                    range_parameters=RangeParameters(
                        trace_range=group.trace_range,
                        sample_range=range_parameters.sample_range,
                    ),
                )
                for group in groups
            ],
            batch_size=fit_batch_size(config.batch_size, range_parameters.sample_count),
            on_progress=on_progress,
        )

    return ChosenReport(
        config=config,
        groups=tuple(groups),
        range_parameters=range_parameters,
        results=results,
    )


# ---------------------------------------------------------------------- #
# Memory planning
# ---------------------------------------------------------------------- #
def estimate_memory(config: AnalysisConfig, trace_count: int, sample_count: int) -> MemoryEstimate:
    """Expected peak memory of running ``config`` on a file of this shape.

    Batches are shrunk automatically for long records (see
    ``scapyter.application.memory``); the accumulators are not, so this is
    what decides whether a run fits.
    """
    samples = config.resolve_ranges(trace_count, sample_count).sample_count
    if isinstance(config, TvlaConfig):
        return estimate_tvla(samples, config.batch_size)
    guesses = KeyGuessSpec.parse(config.key_guesses).count
    if isinstance(config, CpaConfig):
        return estimate_cpa(len(config.byte_locations), guesses, samples, config.batch_size)
    if isinstance(config, ChosenConfig):
        # groups run one after another; auto-detected groups may hold all 16
        largest = max((len(g.byte_locations) for g in config.groups), default=16)
        return estimate_cpa(largest, guesses, samples, config.batch_size, functions_per_byte=32)
    raise TypeError(f"No memory estimate for {type(config).__name__}")


class NotEnoughMemory(ValueError):
    """A run would need more memory than is available."""


def ensure_fits(config: AnalysisConfig, trace_count: int, sample_count: int) -> None:
    """Raise NotEnoughMemory if ``config`` would not fit in available RAM.

    Pass ``check_memory=False`` to the run_* functions to skip this (e.g.
    when swap or a later free-up is expected).
    """
    needed = estimate_memory(config, trace_count, sample_count).total
    limit = _memory.memory_limit()
    if needed > limit:
        raise NotEnoughMemory(
            f"This run needs about {format_bytes(needed)} of memory but only "
            f"{format_bytes(limit)} can be used. Narrow the sample range"
            + ("" if isinstance(config, TvlaConfig) else ", attack fewer bytes or test fewer key guesses")
            + "."
        )
