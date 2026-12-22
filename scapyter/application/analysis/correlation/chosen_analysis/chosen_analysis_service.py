"""
ChosenRegisterAttack: one class for both the chosen-plaintext and chosen-ciphertext 32-CPA
register attack (4 output bytes of Delta' x Monobit(0..7), combined via the sum-|rho| service).
Plaintext vs ciphertext is just a choice of DataSource and default target class -- the attack
logic and result handling are identical either way. Which target to use is fully pluggable via
target_factory, so this also covers deeper targets such as Round2RegisterDeltaByte (which needs
extra fixed state beyond output_byte).

The only public entry points are attack_groups() and attack_groups_progressive(): a single byte
against a single range is just a one-group call.

SHARED READS: within one AttackGroup, every byte_location is attacked from the SAME
range_parameters, so each batch of traces is read ONCE and used for every byte's 32 leakage
models. The traces are summed per distinct input and only correlated at the end (see
InputSumCorrelation), which is what makes blocks that vary a single input byte fast.
"""

from typing import Callable

from tqdm import tqdm

from scapyter.application.analysis.models.attack_group import AttackGroup
from scapyter.domain.analysis.correlation.gpu import GpuUnavailable, usable_gpu
from scapyter.domain.analysis.correlation.input_sum_correlation import (
    InputSumCorrelation,
)
from scapyter.domain.analysis.correlation.value_objects.progressive_cpa_result import (
    ProgressiveCpaResult,
)
from scapyter.domain.leakage_functions.leakage_functions import Monobit
from scapyter.domain.leakage_model.leakage_model import LeakageModel
from scapyter.domain.progress import ProgressCallback
from scapyter.domain.progress_range.progress_range import get_progress_batch
from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.targets.targets import (
    ChosenCiphertextDeltaByte,
    ChosenPlaintextRegisterDeltaByte,
    Target,
)
from scapyter.domain.value_object import (
    field_name,
    CpaByteResult,
    DataSource,
    KeyByteGuesses,
)

# With use_gpu=None, the GPU is used from this many samples per trace. Below
# it the CPU needs a few seconds at most, about as long as starting PyTorch.
AUTO_GPU_SAMPLES = 100_000


class ChosenRegisterAttack:
    """Runs the 32-CPA register attack over the traces selected by each AttackGroup's
    range_parameters. One instance targets one key (one data_source, one target_factory);
    make a second instance for a different round or direction."""

    def __init__(
        self,
        project_file_reader: ProjectFileReader,
        data_source: DataSource | str,
        target_factory: Callable[[int], Target],
        key_guesses: Callable[[int], KeyByteGuesses] | None = None,
        use_gpu: bool | None = None,
    ):
        """use_gpu: correlate on the GPU (needs PyTorch with CUDA) in float32.
        None decides by the number of samples, see AUTO_GPU_SAMPLES. Without a
        usable GPU the CPU is used; ``gpu_problem`` says why if the GPU was
        asked for, or failed during the run."""
        self._project_file_reader = project_file_reader
        self._data_source = data_source
        # key_guesses(byte_location) -> KeyByteGuesses; default: all 256 values
        self._key_guesses = key_guesses or (lambda _: KeyByteGuesses.from_full256_range())
        # target_factory(output_byte) -> Target, called once per output byte (0..3) inside
        # build_models. For a target that needs extra fixed state (e.g.
        # Round2RegisterDeltaByte's round_key_0), bind it ahead of time:
        #     ChosenRegisterAttack(
        #         trace_repo, DataSource.PLAINTEXT,
        #         target_factory=lambda ob: Round2RegisterDeltaByte(ob, round_key_0=recovered_k0),
        #     )
        self._target_factory = target_factory
        self._use_gpu = use_gpu
        self.gpu_problem: str | None = None  # why the last run fell back to the CPU
        self.used_gpu = False  # whether the last run got any result from the GPU

    # ------------------------------------------------------------------
    # Convenience constructors for the two common, round-1 cases
    # ------------------------------------------------------------------

    @classmethod
    def chosen_plaintext(
        cls,
        project_file_reader: ProjectFileReader,
        target_factory: Callable[[int], Target] = ChosenPlaintextRegisterDeltaByte,
    ) -> "ChosenRegisterAttack":
        return cls(project_file_reader, DataSource.PLAINTEXT, target_factory)

    @classmethod
    def chosen_ciphertext(
        cls,
        project_file_reader: ProjectFileReader,
        target_factory: Callable[[int], Target] = ChosenCiphertextDeltaByte,
    ) -> "ChosenRegisterAttack":
        return cls(project_file_reader, DataSource.CIPHERTEXT, target_factory)

    # ------------------------------------------------------------------

    def build_models(self, byte_location: int) -> list[LeakageModel]:
        """32 CPAs: 4 output bytes of Delta' x 8 single bits."""
        guesses = self._key_guesses(byte_location)
        return [
            LeakageModel(
                target=self._target_factory(output_byte),
                leakage_function=Monobit(bit),
                byte_location=byte_location,
                key_byte_guesses=guesses,
            )
            for output_byte in range(4)
            for bit in range(8)
        ]

    def _find_gpu(self, groups: list[AttackGroup]):
        """The torch module if a GPU is wanted and usable, else None."""
        self.gpu_problem, self.used_gpu = None, False
        wanted = self._use_gpu
        if wanted is None:
            samples = max((g.range_parameters.sample_count for g in groups), default=0)
            wanted = samples >= AUTO_GPU_SAMPLES
        if not wanted:
            return None
        try:
            return usable_gpu()
        except GpuUnavailable as exc:
            if self._use_gpu:  # not having a GPU is only a problem if asked for
                self.gpu_problem = str(exc)
            return None

    def _byte_result(
        self,
        correlation: InputSumCorrelation,
        models: list[LeakageModel],
        byte_location: int,
        torch,
    ) -> CpaByteResult:
        try:
            corr_matrix = correlation.compute(byte_location, torch)
            self.used_gpu |= torch is not None
        except GpuUnavailable as exc:
            self.gpu_problem = str(exc)
            corr_matrix = correlation.compute(byte_location)
        return CpaByteResult(
            byte_index=byte_location,
            key_candidates=models[0].key_byte_guesses,
            corr_matrix=corr_matrix,
        )

    def attack_groups(
        self,
        groups: list[AttackGroup],
        batch_size: int = 50,
        on_progress: ProgressCallback | None = None,
    ) -> list[CpaByteResult]:
        """Run several (byte_locations, range_parameters) pairings in one call, e.g.:

            cra = ChosenRegisterAttack.chosen_ciphertext(trace_repo)
            results = cra.attack_groups(
                AttackGroup(byte_locations=[0, 4, 8, 12], range_parameters=range_parameters1),
                AttackGroup(byte_locations=[1, 5, 9, 13], range_parameters=range_parameters2),
                batch_size=500,
            )

        A single byte against a single range is just one group:
            cra.attack_groups(AttackGroup(byte_locations=0, range_parameters=rp))

        Within one group, every byte_location's traces are read ONCE (not once per byte) -- see
        the module docstring. Returns a single flat list of CpaByteResult, in the order the
        groups and their byte_locations were given.

        on_progress(done, total) counts batches across all groups; without it
        a tqdm bar is shown per group.
        """
        torch = self._find_gpu(groups)
        batch_lists = []
        for group in groups:
            trace_range = group.range_parameters.trace_range
            _, batch_range_list = get_progress_batch(
                batch_size=batch_size,
                progress_steps=trace_range.count,
                trace_range=trace_range,
            )
            batch_lists.append(batch_range_list)

        total = sum(len(batches) for batches in batch_lists)
        done = 0
        if on_progress is not None:
            on_progress(0, total)

        results = []
        for group, batch_range_list in zip(groups, batch_lists):
            models = {b: self.build_models(b) for b in group.byte_locations}
            correlation = InputSumCorrelation(models)
            batch_iterator = batch_range_list
            if on_progress is None:
                batch_iterator = tqdm(
                    batch_range_list,
                    desc=f"Bytes {group.byte_locations} ({32 * len(models)} CPAs)",
                    unit="batch",
                )
            for batch_range in batch_iterator:
                batch = self._project_file_reader.get_batch(
                    batch_range, sample_range=group.range_parameters.sample_range
                )
                known_data = batch.metadata[field_name(self._data_source)]
                correlation.update(batch.traces, known_data)
                done += 1
                if on_progress is not None:
                    on_progress(done, total)

            results.extend(
                self._byte_result(correlation, byte_models, b, torch)
                for b, byte_models in models.items()
            )
        return results

    def attack_groups_progressive(
        self,
        groups: list[AttackGroup],
        step: int,
        batch_size: int = 50,
    ) -> list[list[ProgressiveCpaResult]]:
        """Progressive (MTD) counterpart of attack_groups(): one snapshot list per byte,
        flattened across all groups in the order given. Each snapshot list has a cumulative
        result every `step` traces; the byte is identified by snapshots[0].byte_result.byte_index.
        Shares reads across a group's byte_locations the same way attack_groups() does.
        """
        if step % batch_size != 0:
            raise ValueError(
                f"step ({step}) must be a multiple of batch_size ({batch_size}) "
                "so snapshots are evenly spaced"
            )

        torch = self._find_gpu(groups)
        all_snapshots = []
        for group in groups:
            models = {b: self.build_models(b) for b in group.byte_locations}
            correlation = InputSumCorrelation(models)
            trace_range = group.range_parameters.trace_range
            _, batch_range_list = get_progress_batch(
                batch_size=batch_size,
                progress_steps=trace_range.count,
                trace_range=trace_range,
            )
            snapshots_by_byte = {b: [] for b in group.byte_locations}
            seen = 0
            for batch_range in tqdm(
                batch_range_list,
                desc=f"Bytes {group.byte_locations} ({32 * len(models)} CPAs)",
                unit="batch",
            ):
                batch = self._project_file_reader.get_batch(
                    batch_range, sample_range=group.range_parameters.sample_range
                )
                known_data = batch.metadata[field_name(self._data_source)]
                correlation.update(batch.traces, known_data)
                seen += batch_range.count
                if seen % step == 0:
                    for b, byte_models in models.items():
                        snapshots_by_byte[b].append(
                            ProgressiveCpaResult(
                                processed_traces=seen,
                                byte_result=self._byte_result(correlation, byte_models, b, torch),
                            )
                        )
            all_snapshots.extend(snapshots_by_byte[b] for b in group.byte_locations)
        return all_snapshots
