from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.analysis.correlation.value_objects.correlation_functions import (
    CorrelationFunction,
)
from scapyter.domain.progress import ProgressCallback, track
from scapyter.domain.progress_range.progress_range import get_progress_batch
from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.value_object import (
    field_name,
    CpaByteResult,
    TraceAndModeledLeakage,
    RangeParameters,
    DataSource,
)


class CorrelationService:
    def __init__(
        self,
        range_parameters: RangeParameters,
        project_file_reader: ProjectFileReader,
        data_source: DataSource | str,
    ):
        self._project_file_reader = project_file_reader
        self._range_parameters = range_parameters
        self._data_source = data_source

    def run(
        self,
        correlation_function: CorrelationFunction,
        batch_size: int = 50,
        on_progress: ProgressCallback | None = None,
    ) -> CpaByteResult:
        trace_statistics_accumulator = TraceStatisticsAccumulator()

        trace_range = self._range_parameters.trace_range

        _, batch_range_list = get_progress_batch(
            batch_size=batch_size,
            progress_steps=trace_range.count,
            trace_range=trace_range,
        )

        for batch_range in track(
            batch_range_list,
            desc=f"Byte {correlation_function.leakage_model.byte_location}",
            on_progress=on_progress,
        ):
            batch = self._project_file_reader.get_batch(
                batch_range,
                sample_range=self._range_parameters.sample_range,
            )

            known_data = batch.metadata[field_name(self._data_source)]

            trace_statistics_accumulator.update(batch.traces)

            modeled_leakages = correlation_function.leakage_model.calculate(known_data)

            correlation_function.correlation.update(
                TraceAndModeledLeakage(
                    traces=batch.traces,
                    modeled_leakage=modeled_leakages,
                )
            )

        statistics = trace_statistics_accumulator.compute()

        return CpaByteResult(
            byte_index=correlation_function.leakage_model.byte_location,
            key_candidates=correlation_function.leakage_model.key_byte_guesses,
            corr_matrix=correlation_function.correlation.compute(statistics),
        )
