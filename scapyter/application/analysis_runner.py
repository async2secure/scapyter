"""Run an analysis from its config.

This is the single entry point used by the GUI. The notebook exporter writes
out the same steps as plain code, and the tests check both give identical
results.
"""

import os
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numba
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
    ElasticConfig,
    FilterConfig,
    ResyncConfig,
    SliceConfig,
    SnrConfig,
    TvlaConfig,
    config_from_json,
)
from scapyter.application.key_guesses import KeyGuessSpec
from scapyter.application.metadata_inspection import check_known_data
from scapyter.application.memory import (
    MemoryEstimate,
    estimate_bivariate_cpa,
    estimate_chosen,
    estimate_cpa,
    estimate_elastic,
    estimate_filter,
    estimate_resync,
    estimate_snr,
    estimate_tvla,
)
from scapyter.application.trace.trace_batch_service import TraceBatchService
from scapyter.domain.analysis.correlation.bivariate_cpa import BivariateCpaService, noise_level
from scapyter.domain.analysis.correlation.cpa import CpaCorrelation
from scapyter.domain.analysis.correlation.key_ranking import (
    best_guess,
    key_rank,
    peak_correlations,
)
from scapyter.domain.analysis.correlation.second_order_cpa import SecondOrderCpaCorrelation
from scapyter.domain.analysis.correlation.value_objects.correlation_functions import (
    CorrelationFunction,
)
from scapyter.domain.analysis.snr.accumulator import SnrAccumulator
from scapyter.domain.analysis.chosen.group_detection import attackable_bytes, detect_blocks
from scapyter.domain.analysis.tvla.service import TvlaService
from scapyter.domain.leakage_model.leakage_model import LeakageModel
from scapyter.domain.progress import ProgressCallback, track
from scapyter.domain.progress_range.progress_range import get_progress_batch
from scapyter.domain.repository.previous_trace_reader import PreviousTraceReader
from scapyter.domain.signal_processing.filters import (
    FilterSpec,
    SpectrumAccumulator,
    spectrogram,
)
from scapyter.domain.signal_processing.resync.elastic import (
    ElasticAligner,
    ElasticResult,
    refine_elastic_reference,
)
from scapyter.domain.signal_processing.resync.normalized_cross_correlation import (
    Matches,
    NCCResyncProcessor,
    refine_reference,
)
from scapyter.domain.tvla.value_objects import TvlaResult
from scapyter.domain.value_object import (
    Batch,
    CpaByteResult,
    KeyByteGuesses,
    Range,
    RangeParameters,
)
from scapyter.infrastructure.h5.readers.h5_project_file_reader import (
    H5ProjectFileReader,
    time_origin_at,
)
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncAlignment,
    ResyncedReader,
    fingerprint,
    is_resync_file,
    open_for_export,
    open_project_file,
)
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter


# ---------------------------------------------------------------------- #
# TVLA
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class TvlaReport:
    config: TvlaConfig
    result: TvlaResult  # over the whole trace range
    # one result per step of a progressive run, the last one being ``result``;
    # steps with fewer than two traces in a group are left out
    progression: tuple[TvlaResult, ...] = ()

    @property
    def max_abs_t(self) -> float:
        return self.result.max_abs_t

    @property
    def first_leaking_step(self) -> TvlaResult | None:
        """First progressive step whose max |t| exceeds the threshold."""
        return next(
            (step for step in self.progression if step.max_abs_t > self.config.threshold), None
        )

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
) -> TvlaReport:
    with open_project_file(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)

        fixed_value = config.fixed_value_bytes
        service = TvlaService(
            project_file_reader=reader,
            range_parameters=range_parameters,
            group_field=config.group_field,
            fixed_value=None if fixed_value is None else np.frombuffer(fixed_value, np.uint8),
        )
        if config.step_size is None:
            result = service.calculate(
                batch_size=config.batch_size,
                on_progress=on_progress,
            )
            return TvlaReport(config=config, result=result)

        progression = service.calculate_trace_progression(
            step_size=config.step_size,
            batch_size=config.batch_size,
            on_progress=on_progress,
        )
        if not progression:
            service.get_results()  # raises: explains that a group is too small

    return TvlaReport(config=config, result=progression[-1], progression=tuple(progression))


# ---------------------------------------------------------------------- #
# SNR
# ---------------------------------------------------------------------- #
# label values each leakage function can produce (for memory estimates)
SNR_CLASSES = {"Value": 256, "HammingWeight": 9}


@dataclass(frozen=True)
class SnrReport:
    config: SnrConfig
    range_parameters: RangeParameters
    snr: dict[int, np.ndarray]  # byte -> SNR per sample of sample_range
    class_counts: dict[int, int]  # byte -> label values seen

    @property
    def sample_start(self) -> int:
        return self.range_parameters.sample_range.start

    @property
    def trace_count(self) -> int:
        return self.range_parameters.trace_range.count

    def peak(self, byte_index: int) -> tuple[int, float]:
        """(absolute sample, SNR) of the highest SNR for a byte."""
        values = self.snr[byte_index]
        i = int(np.argmax(values))
        return self.sample_start + i, float(values[i])

    def noise_floor(self, byte_index: int) -> float:
        """SNR that noise alone gives with this many traces and classes."""
        return (self.class_counts[byte_index] - 1) / self.trace_count


def snr_labels(config: SnrConfig, known_data: np.ndarray, byte_location: int) -> np.ndarray:
    """The class of every trace for one key byte, with the known key."""
    target = TARGETS[config.target]()
    leakage = LEAKAGE_FUNCTIONS[config.leakage_function]()
    key_byte = config.known_key_bytes[byte_location]
    values = target.calculate(
        known_data=known_data, byte_location=byte_location, key_guess=key_byte
    )
    return np.asarray(leakage.calculate(values)).astype(np.int64)


def _reader_for_target(reader, config: "CpaConfig | SnrConfig"):
    """``reader``, adding the previous trace's known data if the target needs it."""
    target_class = TARGETS.get(config.target)
    if target_class is not None and target_class.uses_previous_trace:
        return PreviousTraceReader(reader, config.data_source)
    return reader


def run_snr(
    config: SnrConfig,
    on_progress: ProgressCallback | None = None,
) -> SnrReport:
    """SNR of every byte in one pass: each batch is read once for all bytes."""
    with open_project_file(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        check_known_data(
            reader, config.data_source, config.target, config.byte_locations,
            range_parameters.trace_range,
        )
        _, batches = get_progress_batch(
            batch_size=config.batch_size,
            progress_steps=range_parameters.trace_range.count,
            trace_range=range_parameters.trace_range,
        )
        reader = _reader_for_target(reader, config)
        accumulators = {b: SnrAccumulator() for b in config.byte_locations}
        for batch_range in track(batches, desc="SNR", on_progress=on_progress):
            batch = reader.get_batch(batch_range, sample_range=range_parameters.sample_range)
            known = np.asarray(batch.metadata[config.data_source])
            for byte, accumulator in accumulators.items():
                accumulator.update(batch.traces, snr_labels(config, known, byte))

    return SnrReport(
        config=config,
        range_parameters=range_parameters,
        snr={b: acc.snr() for b, acc in accumulators.items()},
        class_counts={b: acc.class_count for b, acc in accumulators.items()},
    )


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
    # how a bivariate run went; not saved in results files
    gpu_problem: str | None = None  # why it fell back to the CPU
    used_gpu: bool = False

    @property
    def score_label(self) -> str:
        return "Second-order correlation" if self.config.order == 2 else "Correlation"

    @property
    def pair_count(self) -> int | None:
        """Sample pairs tried by a bivariate run; None for the others."""
        window = self.config.second_window
        return None if window is None else self.range_parameters.sample_range.count * window.count

    @property
    def bivariate_noise_level(self) -> float:
        """About the highest |correlation| noise alone gives over all pairs and guesses."""
        guesses = max(len(r.corr_matrix) for r in self.results)
        return noise_level(self.range_parameters.trace_range.count, self.pair_count * guesses)

    @property
    def sample_start(self) -> int:
        return self.range_parameters.sample_range.start

    @property
    def expected_key(self) -> bytes | None:
        return self.config.known_key_bytes


def build_leakage_models(config: CpaConfig) -> list[LeakageModel]:
    target = config.build_target()  # keyed targets get config.round_key
    leakage_function = LEAKAGE_FUNCTIONS[config.leakage_function]()
    return [
        LeakageModel(
            target=target,
            leakage_function=leakage_function,
            byte_location=byte_location,
            key_byte_guesses=config.guesses_for(byte_location),
        )
        for byte_location in config.byte_locations
    ]


def build_correlation_functions(config: CpaConfig) -> list[CorrelationFunction]:
    correlation_class = SecondOrderCpaCorrelation if config.order == 2 else CpaCorrelation
    return [
        CorrelationFunction(correlation=correlation_class(), leakage_model=model)
        for model in build_leakage_models(config)
    ]


def run_cpa(
    config: CpaConfig,
    on_progress: ProgressCallback | None = None,
) -> CpaReport:
    with open_project_file(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        check_known_data(
            reader, config.data_source, config.target, config.byte_locations,
            range_parameters.trace_range,
        )
        reader = _reader_for_target(reader, config)

        if config.second_window is not None:
            service = BivariateCpaService(
                reader, range_parameters, config.second_window, config.data_source,
                use_gpu=config.use_gpu,
            )
            models = build_leakage_models(config)
        else:
            service = MultiCorrelationService(
                trace_batch_service=TraceBatchService(range_parameters, reader),
                data_source=config.data_source,  # any metadata field
            )
            models = build_correlation_functions(config)
        results = service.run(models, batch_size=config.batch_size, on_progress=on_progress)

    return CpaReport(
        config=config,
        range_parameters=range_parameters,
        results=results,
        gpu_problem=getattr(service, "gpu_problem", None),
        used_gpu=getattr(service, "used_gpu", False),
    )


# ---------------------------------------------------------------------- #
# Chosen plaintext / ciphertext register attack
# ---------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChosenReport(KeyRecoveryReport):
    config: ChosenConfig
    groups: tuple[ChosenGroup, ...]  # the groups actually attacked
    range_parameters: RangeParameters  # sample range used; trace range = detection scope
    results: list[CpaByteResult]
    # how the run went; not saved in results files
    gpu_problem: str | None = None  # why it fell back to the CPU
    used_gpu: bool = False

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
    data_source: str | None = None,
) -> list[ChosenGroup]:
    """Find the trace blocks of a chosen-input capture and the key bytes each
    one can attack with ``mode``'s target.

    The round key only affects *which* bytes vary, not whether they do, so a
    placeholder is used when it is not known yet. ``data_source`` names the
    metadata field with the known data; None means the mode's own field.
    """
    field = data_source or mode.data_source.value
    known = np.asarray(reader.get_metadata(field, trace_range))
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
            f"Does `{field}` hold chosen inputs?"
        )
    return groups


def run_chosen(
    config: ChosenConfig,
    on_progress: ProgressCallback | None = None,
) -> ChosenReport:
    mode = config.mode_info
    with open_project_file(config.file_path) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        config.check_groups_fit(reader.trace_count)

        groups = config.groups or tuple(
            detect_chosen_groups(
                reader, mode, range_parameters.trace_range, config.round_key_bytes,
                data_source=config.data_field,
            )
        )

        attack = ChosenRegisterAttack(
            project_file_reader=reader,
            data_source=config.data_field,
            target_factory=mode.target_factory(config.round_key_bytes),
            key_guesses=config.guesses_for,
            use_gpu=config.use_gpu,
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
            batch_size=config.batch_size,
            on_progress=on_progress,
        )

    return ChosenReport(
        config=config,
        groups=tuple(groups),
        range_parameters=range_parameters,
        results=results,
        gpu_problem=attack.gpu_problem,
        used_gpu=attack.used_gpu,
    )


# ---------------------------------------------------------------------- #
# Resync (cross-correlation alignment)
# ---------------------------------------------------------------------- #
RESYNC_GROUP = "resync"  # per-trace shifts/scores stored in an aligned copy

# a runner-up match scoring at least this share of the best one makes the
# shift ambiguous: the window fits about as well elsewhere
AMBIGUOUS_RATIO = 0.95


class RunnerUpSummary:
    """For results with per-trace ``shifts``, ``scores``, ``runner_up_shifts``
    and ``runner_up_scores``: how clearly each best match beat the next one."""

    @property
    def runner_up_ratio(self) -> np.ndarray:
        """Runner-up score / best score per trace (nan: no runner-up)."""
        return Matches(
            self.shifts, self.scores, self.runner_up_shifts, self.runner_up_scores
        ).runner_up_ratio

    @property
    def ambiguous(self) -> np.ndarray:
        """Traces whose runner-up scores within 5% of the best match."""
        with np.errstate(invalid="ignore"):
            return self.runner_up_ratio >= AMBIGUOUS_RATIO

    @property
    def ambiguous_count(self) -> int:
        return int(self.ambiguous.sum())

    @property
    def runner_up_distance(self) -> int | None:
        """The typical distance (samples) from an ambiguous trace's best match
        to its runner-up, e.g. the clock period; None if none are. Runner-ups
        often sit at several multiples of the period, so this is the shortest
        distance shared by at least a quarter as many traces as the commonest."""
        ambiguous = self.ambiguous
        if not ambiguous.any():
            return None
        distance = np.abs(
            self.runner_up_shifts[ambiguous] - np.round(self.shifts[ambiguous])
        ).astype(np.int64)
        values, counts = np.unique(distance, return_counts=True)
        return int(values[counts >= counts.max() / 4][0])


@dataclass(frozen=True)
class ResyncReport(RunnerUpSummary):
    config: ResyncConfig
    trace_range: Range
    shifts: np.ndarray  # per processed trace, samples moved left (float if subsample)
    scores: np.ndarray  # per processed trace, NCC of the best match
    kept: np.ndarray  # bool per processed trace
    output_path: str
    runner_up_shifts: np.ndarray  # per processed trace: the best match outside the best peak
    runner_up_scores: np.ndarray  # nan where there was no room for one

    @property
    def kept_count(self) -> int:
        return int(self.kept.sum())

    @property
    def dropped_count(self) -> int:
        return len(self.kept) - self.kept_count

    @property
    def dropped_poor(self) -> int:
        """Traces dropped for a best-match correlation below ``min_score``."""
        if self.config.min_score is None:
            return 0
        return int(np.sum(self.scores < self.config.min_score))

    @property
    def dropped_uncertain(self) -> int:
        """Traces with a good enough score dropped for a runner-up match
        reaching ``max_runner_up`` times the best."""
        return self.dropped_count - self.dropped_poor

    @property
    def at_search_limit(self) -> int:
        """Traces whose match is at the edge of the search range; these may
        have moved further than ``max_shift`` (widen it if there are many)."""
        return int(np.sum(np.abs(self.shifts) >= self.config.max_shift)) if self.config.max_shift else 0


def _check_resync_input(config: ResyncConfig) -> None:
    if is_resync_file(config.file_path):
        raise ValueError(
            "This is already an aligned view (an alignment file). Open the original "
            "trace file to resync again, or use 'Write aligned copy' to export it."
        )


# the refined reference is built from at most this many values (traces x samples)
REFINE_MAX_VALUES = 20_000_000


def resync_reference(config: ResyncConfig, reader) -> np.ndarray:
    """The reference window: the reference trace's samples, or their
    refinement (see ``ResyncConfig.refine_iterations``). Reads only the
    reference window, and the search range of the refining traces."""
    config.check_fits(reader.trace_count, reader.sample_count)
    window = config.reference_window
    reference = np.asarray(
        reader.get_single_batch(config.reference_trace, sample_range=window).traces[0]
    )
    if not config.refine_iterations:
        return reference
    trace_range = config.resolve_ranges(reader.trace_count, reader.sample_count).trace_range
    search = config.search_range(reader.sample_count)
    count = min(config.refine_traces, trace_range.count, max(2, REFINE_MAX_VALUES // search.count))
    traces = reader.get_batch(
        Range(trace_range.start, trace_range.start + count), sample_range=search
    ).traces
    return refine_reference(
        reference, window, search, traces,
        iterations=config.refine_iterations,
        subsample=config.subsample,
        min_score=config.min_score,
        max_runner_up=config.max_runner_up,
    )


def resync_processor(config: ResyncConfig, reader) -> NCCResyncProcessor:
    """The NCC processor for ``config``."""
    return NCCResyncProcessor(
        reference_trace=resync_reference(config, reader),
        reference_range=config.reference_window,
        search_range=config.search_range(reader.sample_count),
        pad_mode=config.pad_mode,
        reference_is_window=True,
        subsample=config.subsample,
    )


def compute_alignment(
    config: ResyncConfig,
    on_progress: ProgressCallback | None = None,
) -> tuple[ResyncAlignment, ResyncReport]:
    """Find every trace's shift. Only the search range of each trace is read."""
    _check_resync_input(config)
    source = config.file_path
    with H5ProjectFileReader(source) as reader:
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        trace_range = range_parameters.trace_range
        processor = resync_processor(config, reader)
        search = processor.search_range
        _, batches = get_progress_batch(
            batch_size=config.batch_size,
            progress_steps=trace_range.count,
            trace_range=trace_range,
        )
        parts = []
        for batch_range in track(batches, desc="Resync", on_progress=on_progress):
            window = reader.get_batch(batch_range, sample_range=search).traces
            parts.append(processor.match_window(window))
        trace_count, sample_count = reader.trace_count, reader.sample_count

    matches = Matches.concat(parts)
    shifts, scores = matches.shifts, matches.scores
    kept = matches.keep(config.min_score, config.max_runner_up)
    if not kept.any():
        raise ValueError(
            "No trace passed the match filters (*Drop poor matches* / *Drop uncertain "
            "matches*); loosen them or pick another window."
        )
    alignment = ResyncAlignment(
        source_trace=np.flatnonzero(kept) + trace_range.start,
        shift=shifts[kept],
        score=scores[kept],
        pad_mode=config.pad_mode,
        source_trace_count=trace_count,
        source_sample_count=sample_count,
        fingerprint=fingerprint(source),
        config_json=config.to_json(),
    )
    report = ResyncReport(
        config=config,
        trace_range=trace_range,
        shifts=shifts,
        scores=scores,
        kept=kept,
        output_path=config.resolved_output_path,
        runner_up_shifts=matches.runner_up_shifts,
        runner_up_scores=matches.runner_up_scores,
    )
    return alignment, report


def export_aligned(
    reader,
    output_path: str | Path,
    batch_size: int = 200,
    on_progress: ProgressCallback | None = None,
) -> Path:
    """Write the traces of ``reader`` (e.g. a ``ResyncedReader``) to a new
    trace file. Open the reader with ``as_volts=False`` to keep raw files raw.
    If the reader is an aligned view, its shifts and scores are stored too."""
    output = Path(output_path).expanduser()
    for being_read in (getattr(reader, "source_path", None), getattr(reader, "file_path", None)):
        if being_read and output.resolve() == Path(being_read).resolve():
            raise ValueError("The output must be a new file, not a file being read")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    partial.unlink(missing_ok=True)
    try:
        writer = H5ProjectFileWriter(
            file_path=str(partial),
            total_traces=reader.trace_count,
            scaling=reader.scaling if not reader.as_volts else None,
            horiz_interval=reader.horiz_interval,
            time_origin=time_origin_at(reader),
        )
        _, batches = get_progress_batch(
            batch_size=batch_size,
            progress_steps=reader.trace_count,
            trace_range=Range(0, reader.trace_count),
        )
        for batch_range in track(batches, desc="Writing", on_progress=on_progress):
            writer.save_batch(reader.get_batch(batch_range))
        alignment = getattr(reader, "alignment", None)
        if alignment is not None:
            with h5py.File(partial, "a") as hf:
                group = hf.create_group(RESYNC_GROUP)
                group.attrs["config"] = alignment.config_json
                group.create_dataset("source_trace", data=alignment.source_trace)
                group.create_dataset("shift", data=alignment.shift)
                group.create_dataset("score", data=alignment.score)
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    return output


def run_resync(
    config: ResyncConfig,
    on_progress: ProgressCallback | None = None,
) -> ResyncReport:
    """Align the traces and write an alignment file, or an aligned copy."""
    if config.output_mode == "copy":
        # find the shifts (first 30% of the progress), then write the copy
        def align_progress(done, total):
            if on_progress is not None:
                on_progress(3 * done, 10 * total)

        def write_progress(done, total):
            if on_progress is not None:
                on_progress(3 * total + 7 * done, 10 * total)

        alignment, report = compute_alignment(config, align_progress if on_progress else None)
        # raw files stay raw: whole-sample shifts don't change values (sub-
        # sample shifts interpolate, so those traces are written as volts)
        source = H5ProjectFileReader(config.file_path, as_volts=alignment.fractional)
        with ResyncedReader(alignment, source, config.file_path) as reader:
            export_aligned(
                reader,
                config.resolved_output_path,
                config.batch_size,
                write_progress if on_progress else None,
            )
    else:
        alignment, report = compute_alignment(config, on_progress)
        alignment.save(config.resolved_output_path, config.file_path)
    return report


@dataclass(frozen=True)
class ResyncPreview(RunnerUpSummary):
    indices: list[int]
    sample_start: int  # of the arrays below
    before: np.ndarray  # (traces, samples) around the search range, as read
    after: np.ndarray  # the same samples after shifting
    shifts: np.ndarray
    scores: np.ndarray
    runner_up_shifts: np.ndarray
    runner_up_scores: np.ndarray


def preview_resync(config: ResyncConfig, first: int, count: int) -> ResyncPreview:
    """Align ``count`` traces from ``first`` in memory (nothing is written).

    Only the search range (plus room for the largest shift) is read, so this
    is quick even for very long records.
    """
    _check_resync_input(config)
    with H5ProjectFileReader(config.file_path) as reader:
        processor = resync_processor(config, reader)
        last = min(first + count, reader.trace_count)
        if first >= last:
            raise ValueError(f"First trace must be below {reader.trace_count}.")
        search = processor.search_range
        margin = config.max_shift
        read = Range(max(0, search.start - margin), min(reader.sample_count, search.end + margin))
        traces = reader.get_batch(Range(first, last), sample_range=read).traces

    show = Range(search.start - read.start, search.end - read.start)
    matches = processor.match_window(traces[:, show.start : show.end])
    after = processor.shift_traces(traces, matches.shifts)
    return ResyncPreview(
        indices=list(range(first, last)),
        sample_start=search.start,
        before=traces[:, show.start : show.end],
        after=after[:, show.start : show.end],
        shifts=matches.shifts,
        scores=matches.scores,
        runner_up_shifts=matches.runner_up_shifts,
        runner_up_scores=matches.runner_up_scores,
    )


# ---------------------------------------------------------------------- #
# Alignment check
# ---------------------------------------------------------------------- #
CHECK_TOLERANCE = 1.0  # samples: a trace within this of the median shift is in sync
IN_SYNC_FRACTION = 0.95
MOSTLY_IN_SYNC_FRACTION = 0.80
WEAK_MATCH_SCORE = 0.5  # median correlation below this: the shifts are unreliable


@dataclass(frozen=True)
class AlignmentCheck(RunnerUpSummary):
    """How well traces already line up, measured without changing them.

    Every checked trace is matched to the reference window by
    cross-correlation (to a fraction of a sample); if the traces are in sync,
    they all match at the same shift. ``jitter`` is an independent estimate
    that needs no reference: misalignment adds spread across traces where
    the mean trace is steep, var(t) ~ noise + jitter^2 * slope(t)^2, so the
    fitted factor gives the RMS misalignment. It is accurate to about 10%
    up to ~1 sample and overestimates beyond, where the mean is smeared.
    """

    config: ResyncConfig
    trace_range: Range  # the traces checked
    shifts: np.ndarray  # float, samples (relative to the reference)
    scores: np.ndarray  # correlation of each trace's best match
    jitter: float  # RMS misalignment from the spread across traces, samples
    runner_up_shifts: np.ndarray  # each trace's best match outside its best peak
    runner_up_scores: np.ndarray  # nan where there was no room for one

    @property
    def median_shift(self) -> float:
        return float(np.median(self.shifts))

    @property
    def residual(self) -> np.ndarray:
        """Each trace's shift from the median: how far it is out of line."""
        return self.shifts - self.median_shift

    @property
    def spread(self) -> float:
        """Standard deviation of the shifts (samples)."""
        return float(np.std(self.shifts))

    @property
    def in_line_fraction(self) -> float:
        """Share of traces within ``CHECK_TOLERANCE`` samples of the median."""
        return float(np.mean(np.abs(self.residual) <= CHECK_TOLERANCE))

    @property
    def median_score(self) -> float:
        return float(np.median(self.scores))

    @property
    def at_search_limit(self) -> int:
        limit = self.config.max_shift
        return int(np.sum(np.abs(self.shifts) >= limit - 0.5)) if limit else 0

    @property
    def weak_matches(self) -> bool:
        return self.median_score < WEAK_MATCH_SCORE

    @property
    def verdict(self) -> str:
        """"in sync", "mostly in sync" or "not in sync"."""
        fraction = self.in_line_fraction
        if fraction >= IN_SYNC_FRACTION:
            return "in sync"
        if fraction >= MOSTLY_IN_SYNC_FRACTION:
            return "mostly in sync"
        return "not in sync"


def estimate_jitter(total: np.ndarray, total_sq: np.ndarray, count: int) -> float:
    """RMS misalignment (samples) from per-sample sums of the traces and of
    their squares: fit var = a + jitter^2 * slope(mean)^2 over the samples."""
    if count < 2 or len(total) < 3:
        return 0.0
    mean = total / count
    variance = np.maximum(total_sq / count - mean**2, 0.0)
    slope_sq = np.gradient(mean) ** 2
    if np.ptp(slope_sq) == 0:
        return 0.0
    design = np.column_stack([np.ones_like(slope_sq), slope_sq])
    _, factor = np.linalg.lstsq(design, variance, rcond=None)[0]
    return float(np.sqrt(max(factor, 0.0)))


def alignment_check_config(path: str | Path) -> ResyncConfig:
    """The resync settings an alignment file was made with, pointed at the
    aligned view itself, to check how well it lines up."""
    alignment, _ = ResyncAlignment.load(path)
    if not alignment.config_json:
        raise ValueError(
            f"{Path(path).name} does not record its resync settings; open the "
            "original traces and check with the reference window there."
        )
    config = config_from_json(alignment.config_json)
    # trace numbers of the aligned view count only the kept traces
    position = int(np.searchsorted(alignment.source_trace, config.reference_trace))
    found = position < alignment.trace_count and alignment.source_trace[position] == config.reference_trace
    return replace(
        config,
        file_path=str(path),
        trace_range=None,
        reference_trace=position if found else 0,
        output_path="",
    )


def check_alignment(
    config: ResyncConfig,
    max_traces: int = 1000,
    on_progress: ProgressCallback | None = None,
) -> AlignmentCheck:
    """Measure how well the first ``max_traces`` traces of ``config``'s
    trace range line up on its reference window (nothing is written). Works
    on trace files and on aligned views (alignment files) alike."""
    if max_traces < 2:
        raise ValueError("Check at least 2 traces.")
    config = replace(config, subsample=True)  # measure to a fraction of a sample
    with open_project_file(config.file_path) as reader:
        processor = resync_processor(config, reader)
        search = processor.search_range
        full = config.resolve_ranges(reader.trace_count, reader.sample_count).trace_range
        trace_range = Range(full.start, min(full.end, full.start + max_traces))
        if trace_range.count < 2:
            raise ValueError("Check at least 2 traces.")
        _, batches = get_progress_batch(
            batch_size=config.batch_size,
            progress_steps=trace_range.count,
            trace_range=trace_range,
        )
        parts = []
        total = np.zeros(search.count)
        total_sq = np.zeros(search.count)
        for batch_range in track(batches, desc="Check", on_progress=on_progress):
            window = np.asarray(
                reader.get_batch(batch_range, sample_range=search).traces, dtype=np.float64
            )
            parts.append(processor.match_window(window))
            total += window.sum(axis=0)
            total_sq += (window * window).sum(axis=0)
    matches = Matches.concat(parts)
    return AlignmentCheck(
        config=config,
        trace_range=trace_range,
        shifts=matches.shifts.astype(np.float64),
        scores=matches.scores,
        jitter=estimate_jitter(total, total_sq, trace_range.count),
        runner_up_shifts=matches.runner_up_shifts,
        runner_up_scores=matches.runner_up_scores,
    )


# ---------------------------------------------------------------------- #
# Frequency analysis and filtering
# ---------------------------------------------------------------------- #
FILTER_ATTR = "scapyter_filter"  # the FilterConfig JSON, on a filtered file
# previews read at most this many values (traces x samples) into memory
PREVIEW_MAX_VALUES = 20_000_000


@dataclass(frozen=True)
class FilterReport:
    config: FilterConfig
    trace_range: Range
    sample_range: Range
    output_path: str

    @property
    def trace_count(self) -> int:
        return self.trace_range.count


def _check_new_output(output: Path, reader, input_path: str) -> None:
    being_read = [input_path, getattr(reader, "source_path", None)]
    for path in being_read:
        if path and output.resolve() == Path(path).expanduser().resolve():
            raise ValueError("The output must be a new file, not a file being read")


def run_filter(
    config: FilterConfig,
    on_progress: ProgressCallback | None = None,
) -> FilterReport:
    """Filter the traces of ``config`` and write them to a new trace file
    (float32 volts, with every metadata field and the sample period)."""
    spec = config.filter_spec
    output = Path(config.resolved_output_path)
    with open_project_file(config.file_path) as reader:
        _check_new_output(output, reader, config.file_path)
        range_parameters = config.resolve_ranges(reader.trace_count, reader.sample_count)
        trace_range, sample_range = range_parameters.trace_range, range_parameters.sample_range
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.name + ".part")
        partial.unlink(missing_ok=True)
        try:
            writer = H5ProjectFileWriter(
                file_path=str(partial),
                total_traces=trace_range.count,
                horiz_interval=reader.horiz_interval,
                time_origin=time_origin_at(reader, sample_range.start),
            )
            _, batches = get_progress_batch(
                batch_size=config.batch_size,
                progress_steps=trace_range.count,
                trace_range=trace_range,
            )
            for batch_range in track(batches, desc="Filter", on_progress=on_progress):
                batch = reader.get_batch(batch_range, sample_range=sample_range)
                filtered = spec.apply(batch.traces).astype(np.float32)
                writer.save_batch(Batch(batch.indices, filtered, batch.metadata))
            with h5py.File(partial, "a") as hf:
                hf.attrs[FILTER_ATTR] = config.to_json()
            os.replace(partial, output)
        finally:
            partial.unlink(missing_ok=True)
    return FilterReport(
        config=config,
        trace_range=trace_range,
        sample_range=sample_range,
        output_path=str(output),
    )


@dataclass(frozen=True)
class SpectrumResult:
    freqs: np.ndarray  # Hz (cycles/sample when sample_rate is 1)
    power: np.ndarray  # mean power spectral density per frequency
    filtered: np.ndarray | None  # the same after the filter, if one was given
    trace_count: int
    sample_range: Range
    sample_rate: float
    segment: int | None  # Welch segment length; None = whole window


def compute_spectrum(
    file_path: str,
    trace_range: Range,
    sample_range: Range,
    sample_rate: float = 1.0,
    segment: int | None = None,
    filter_spec: FilterSpec | None = None,
    batch_size: int = 200,
    on_progress: ProgressCallback | None = None,
) -> SpectrumResult:
    """Mean power spectrum of the traces over ``sample_range``, and of the
    same traces after ``filter_spec`` when given (one pass over the file)."""
    if trace_range.count <= 0 or sample_range.count < 2:
        raise ValueError("Select at least one trace and two samples.")
    raw = SpectrumAccumulator(sample_rate, segment)
    filtered = SpectrumAccumulator(sample_rate, segment) if filter_spec is not None else None
    with open_project_file(file_path) as reader:
        if trace_range.end > reader.trace_count or sample_range.end > reader.sample_count:
            raise ValueError("The selected traces or samples are outside the file.")
        _, batches = get_progress_batch(
            batch_size=batch_size,
            progress_steps=trace_range.count,
            trace_range=trace_range,
        )
        for batch_range in track(batches, desc="Spectrum", on_progress=on_progress):
            traces = reader.get_batch(batch_range, sample_range=sample_range).traces
            raw.update(traces)
            if filtered is not None:
                filtered.update(filter_spec.apply(traces))
    return SpectrumResult(
        freqs=raw.freqs,
        power=raw.mean(),
        filtered=None if filtered is None else filtered.mean(),
        trace_count=raw.count,
        sample_range=sample_range,
        sample_rate=float(sample_rate),
        segment=segment,
    )


@dataclass(frozen=True)
class FilterPreview:
    indices: list[int]
    sample_start: int
    before: np.ndarray  # (traces, samples) as read
    after: np.ndarray  # the same traces filtered


def preview_filter(config: FilterConfig, first: int, count: int) -> FilterPreview:
    """Filter ``count`` traces from ``first`` in memory (nothing is written).
    Fewer traces are used if the sample window is very long."""
    spec = config.filter_spec
    with open_project_file(config.file_path) as reader:
        sample_range = config.resolve_ranges(reader.trace_count, reader.sample_count).sample_range
        count = max(1, min(count, PREVIEW_MAX_VALUES // max(sample_range.count, 1)))
        last = min(first + count, reader.trace_count)
        if first >= last:
            raise ValueError(f"First trace must be below {reader.trace_count}.")
        traces = np.asarray(reader.get_batch(Range(first, last), sample_range=sample_range).traces)
    return FilterPreview(
        indices=list(range(first, last)),
        sample_start=sample_range.start,
        before=traces,
        after=spec.apply(traces),
    )


@dataclass(frozen=True)
class SpectrogramResult:
    freqs: np.ndarray
    samples: np.ndarray  # centre of each time step, in samples of the file
    power: np.ndarray  # (len(freqs), len(samples))
    trace_index: int


def trace_spectrogram(
    file_path: str,
    trace_index: int,
    sample_range: Range,
    sample_rate: float = 1.0,
    segment: int = 256,
    filter_spec: FilterSpec | None = None,
) -> SpectrogramResult:
    """Spectrogram of one trace over ``sample_range`` (filtered first when
    ``filter_spec`` is given)."""
    with open_project_file(file_path) as reader:
        if not 0 <= trace_index < reader.trace_count:
            raise ValueError(f"Trace {trace_index} is not in the file.")
        trace = np.asarray(reader.get_single_batch(trace_index, sample_range=sample_range).traces)
    if filter_spec is not None:
        trace = filter_spec.apply(trace)
    freqs, samples, power = spectrogram(trace[0], sample_rate, segment)
    return SpectrogramResult(freqs, samples + sample_range.start, power, trace_index)


# ---------------------------------------------------------------------- #
# Slicing
# ---------------------------------------------------------------------- #
SLICE_ATTR = "scapyter_slice"  # the SliceConfig JSON, on a sliced file


@dataclass(frozen=True)
class SliceReport:
    config: SliceConfig
    trace_range: Range
    sample_range: Range
    sample_count: int  # samples per trace in the new file
    raw: bool  # int16 codes kept
    output_path: str

    @property
    def trace_count(self) -> int:
        return self.trace_range.count


def run_slice(
    config: SliceConfig,
    on_progress: ProgressCallback | None = None,
) -> SliceReport:
    """Write the selected traces and samples to a new trace file."""
    output = Path(config.resolved_output_path)
    with open_for_export(config.file_path) as reader:
        _check_new_output(output, reader, config.file_path)
        ranges = config.resolve_ranges(reader.trace_count, reader.sample_count)
        trace_range, sample_range = ranges.trace_range, ranges.sample_range
        raw = not reader.as_volts and reader.is_raw
        interval = reader.horiz_interval
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.name + ".part")
        partial.unlink(missing_ok=True)
        try:
            writer = H5ProjectFileWriter(
                file_path=str(partial),
                total_traces=trace_range.count,
                scaling=reader.scaling if raw else None,
                horiz_interval=None if interval is None else interval * config.step,
                time_origin=time_origin_at(reader, sample_range.start),
            )
            _, batches = get_progress_batch(
                batch_size=config.batch_size,
                progress_steps=trace_range.count,
                trace_range=trace_range,
            )
            for batch_range in track(batches, desc="Slice", on_progress=on_progress):
                batch = reader.get_batch(batch_range, sample_range=sample_range)
                traces = np.ascontiguousarray(batch.traces[:, :: config.step])
                if not raw:
                    traces = traces.astype(np.float32, copy=False)
                writer.save_batch(Batch(batch.indices, traces, batch.metadata))
            with h5py.File(partial, "a") as hf:
                hf.attrs[SLICE_ATTR] = config.to_json()
            os.replace(partial, output)
        finally:
            partial.unlink(missing_ok=True)
    return SliceReport(
        config=config,
        trace_range=trace_range,
        sample_range=sample_range,
        sample_count=-(-sample_range.count // config.step),
        raw=raw,
        output_path=str(output),
    )


# ---------------------------------------------------------------------- #
# Elastic alignment (DTW)
# ---------------------------------------------------------------------- #
ELASTIC_ATTR = "scapyter_elastic"  # the ElasticConfig JSON, on an aligned file
ELASTIC_GROUP = "elastic"  # per-trace path statistics in the aligned file


@dataclass(frozen=True)
class ElasticReport:
    config: ElasticConfig
    trace_range: Range
    sample_range: Range
    cost: np.ndarray  # per trace, mean squared difference along the path
    deviation: np.ndarray  # per trace, mean samples moved
    max_deviation: np.ndarray  # per trace, most samples moved
    output_path: str

    @property
    def trace_count(self) -> int:
        return self.trace_range.count

    @property
    def at_band(self) -> int:
        """Traces whose path reached the edge of the band (may need a wider one)."""
        return int(np.sum(self.max_deviation >= self.config.band))


def elastic_aligner(config: ElasticConfig, reader) -> ElasticAligner:
    """The aligner for ``config``, with its reference refined if asked."""
    config.check_fits(reader.trace_count, reader.sample_count)
    ranges = config.resolve_ranges(reader.trace_count, reader.sample_count)
    region = ranges.sample_range
    reference = np.asarray(
        reader.get_single_batch(config.reference_trace, sample_range=region).traces[0]
    )
    if config.refine_iterations:
        trace_range = ranges.trace_range
        count = min(config.refine_traces, trace_range.count, max(2, REFINE_MAX_VALUES // region.count))
        traces = reader.get_batch(
            Range(trace_range.start, trace_range.start + count), sample_range=region
        ).traces
        reference = refine_elastic_reference(
            reference, traces, config.band, config.smooth, config.penalty,
            config.refine_iterations,
        )
    return ElasticAligner(reference, config.band, config.smooth, config.penalty)


def run_elastic(
    config: ElasticConfig,
    on_progress: ProgressCallback | None = None,
) -> ElasticReport:
    """Warp every trace's region onto the reference and write the result to
    a new trace file (float32 volts, metadata, sample period, and per-trace
    path statistics in the ``elastic`` group)."""
    output = Path(config.resolved_output_path)
    with open_project_file(config.file_path) as reader:
        _check_new_output(output, reader, config.file_path)
        ranges = config.resolve_ranges(reader.trace_count, reader.sample_count)
        trace_range, region = ranges.trace_range, ranges.sample_range
        aligner = elastic_aligner(config, reader)
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.name + ".part")
        partial.unlink(missing_ok=True)
        costs, deviations, maxima = [], [], []
        try:
            writer = H5ProjectFileWriter(
                file_path=str(partial),
                total_traces=trace_range.count,
                horiz_interval=reader.horiz_interval,
                time_origin=time_origin_at(reader, region.start),
            )
            _, batches = get_progress_batch(
                batch_size=config.batch_size,
                progress_steps=trace_range.count,
                trace_range=trace_range,
            )
            for batch_range in track(batches, desc="Elastic", on_progress=on_progress):
                batch = reader.get_batch(batch_range, sample_range=region)
                result = aligner.align(batch.traces)
                writer.save_batch(Batch(batch.indices, result.warped.astype(np.float32), batch.metadata))
                costs.append(result.cost)
                deviations.append(result.deviation)
                maxima.append(result.max_deviation)
            cost, deviation, max_deviation = (np.concatenate(v) for v in (costs, deviations, maxima))
            with h5py.File(partial, "a") as hf:
                hf.attrs[ELASTIC_ATTR] = config.to_json()
                group = hf.create_group(ELASTIC_GROUP)
                group.create_dataset("reference", data=aligner.reference)
                group.create_dataset("cost", data=cost)
                group.create_dataset("deviation", data=deviation)
                group.create_dataset("max_deviation", data=max_deviation)
            os.replace(partial, output)
        finally:
            partial.unlink(missing_ok=True)
    return ElasticReport(
        config=config,
        trace_range=trace_range,
        sample_range=region,
        cost=cost,
        deviation=deviation,
        max_deviation=max_deviation,
        output_path=str(output),
    )


@dataclass(frozen=True)
class ElasticPreview:
    indices: list[int]
    sample_start: int
    before: np.ndarray
    after: ElasticResult
    reference: np.ndarray


def preview_elastic(config: ElasticConfig, first: int, count: int) -> ElasticPreview:
    """Warp ``count`` traces from ``first`` in memory (nothing is written)."""
    with open_project_file(config.file_path) as reader:
        aligner = elastic_aligner(config, reader)
        region = config.resolve_ranges(reader.trace_count, reader.sample_count).sample_range
        count = max(1, min(count, PREVIEW_MAX_VALUES // max(region.count, 1)))
        last = min(first + count, reader.trace_count)
        if first >= last:
            raise ValueError(f"First trace must be below {reader.trace_count}.")
        traces = np.asarray(reader.get_batch(Range(first, last), sample_range=region).traces)
    return ElasticPreview(
        indices=list(range(first, last)),
        sample_start=region.start,
        before=traces,
        after=aligner.align(traces),
        reference=aligner.reference,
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
    if isinstance(config, ResyncConfig):
        traces = config.resolve_ranges(trace_count, sample_count).trace_range.count
        return estimate_resync(traces, sample_count, config.batch_size)
    samples = config.resolve_ranges(trace_count, sample_count).sample_count
    if isinstance(config, SliceConfig):
        return estimate_filter(samples, config.batch_size)  # read, copy, write
    if isinstance(config, ElasticConfig):
        threads = numba.get_num_threads()
        return estimate_elastic(samples, config.band, config.batch_size, threads)
    if isinstance(config, FilterConfig):
        return estimate_filter(samples, config.batch_size)
    if isinstance(config, TvlaConfig):
        steps = 1
        if config.step_size is not None:
            traces = config.resolve_ranges(trace_count, sample_count).trace_range.count
            steps = -(-traces // config.step_size)  # rounded up: a partial last step
        return estimate_tvla(samples, config.batch_size, steps)
    if isinstance(config, SnrConfig):
        classes = SNR_CLASSES.get(config.leakage_function, 256)
        return estimate_snr(len(config.byte_locations), classes, samples, config.batch_size)
    guesses = KeyGuessSpec.parse(config.key_guesses).count
    if isinstance(config, CpaConfig) and config.second_window is not None:
        traces = config.resolve_ranges(trace_count, sample_count).trace_range.count
        return estimate_bivariate_cpa(
            len(config.byte_locations), guesses, traces, samples, config.second_window.count
        )
    if isinstance(config, CpaConfig):
        return estimate_cpa(
            len(config.byte_locations), guesses, samples, config.batch_size, config.order
        )
    if isinstance(config, ChosenConfig):
        # groups run one after another, but every byte's result is kept;
        # auto-detected groups may hold all 16 bytes
        byte_count = sum(len(g.byte_locations) for g in config.groups) or 16
        # one input byte varies per block: at most 256 distinct inputs
        inputs = min(256, max((g.trace_range.count for g in config.groups), default=256))
        return estimate_chosen(byte_count, guesses, inputs, samples, config.batch_size)
    raise TypeError(f"No memory estimate for {type(config).__name__}")


