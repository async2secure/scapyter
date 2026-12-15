from tqdm import tqdm

from scapyter.domain.signal_processing.trace_processor import TraceProcessor
from scapyter.domain.value_object import Range, RangeParameters
from scapyter.infrastructure.h5.readers.h5_project_file_reader import (
    H5ProjectFileReader,
    time_origin_at,
)
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter


class TraceProcessingService:

    def __init__(
        self,
        input_path: str,
        output_path: str,
        processor: TraceProcessor,
        range_parameters: RangeParameters | None = None,
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.processor = processor
        self.range_parameters = range_parameters

    def run(self, batch_size: int = 100) -> None:

        with H5ProjectFileReader(self.input_path) as reader:

            # Resolve ranges
            if self.range_parameters is None:

                trace_range = Range(
                    start=0,
                    end=reader.trace_count,
                )

                sample_range = Range(
                    start=0,
                    end=reader.sample_count,
                )

            else:
                trace_range = self.range_parameters.trace_range
                sample_range = self.range_parameters.sample_range

            input_shape = (
                trace_range.count,
                sample_range.count,
            )

            output_shape = self.processor.output_shape(input_shape)

            # The reader hands us volts (float32), so the output is a plain
            # float file. Keep the sample period only if the processor kept
            # the time axis (e.g. resync), not if it changed it (e.g. FFT).
            keeps_time_axis = output_shape[1] == input_shape[1]

            writer = H5ProjectFileWriter(
                file_path=self.output_path,
                total_traces=output_shape[0],
                horiz_interval=reader.horiz_interval if keeps_time_axis else None,
                time_origin=(
                    time_origin_at(reader, sample_range.start) if keeps_time_axis else None
                ),
            )

            for start in tqdm(
                range(
                    trace_range.start,
                    trace_range.end,
                    batch_size,
                ),
                desc="Processing traces",
                unit="batch",
            ):
                end = min(
                    start + batch_size,
                    trace_range.end,
                )

                batch = reader.get_batch(
                    trace_range=Range(start, end),
                    sample_range=sample_range,
                )

                processed_batch = self.processor.process(batch)

                writer.save_batch(processed_batch)
