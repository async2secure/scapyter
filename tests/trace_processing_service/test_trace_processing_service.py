from scapyter.domain.signal_processing.trace_processor import TraceProcessor
from scapyter.domain.value_object import Batch


class OddTraceProcessor(TraceProcessor):

    def process(self, batch: Batch) -> Batch:
        return Batch(
            indices=range(
                batch.indices.start + 1,
                batch.indices.stop,
                2,
            ),
            traces=batch.traces[1::2],
            metadata={key: value[1::2] for key, value in batch.metadata.items()},
        )

    def output_shape(self, input_shape):
        trace_count, sample_count = input_shape

        return (
            trace_count // 2,
            sample_count,
        )


import h5py
import numpy as np

from scapyter.application.trace_processing_service import TraceProcessingService


def test_trace_processing_service_keeps_odd_traces(tmp_path):
    input_path = tmp_path / "input.h5"
    output_path = tmp_path / "output.h5"

    traces = np.array(
        [
            [0, 0, 0],  # trace 0
            [1, 1, 1],  # trace 1
            [2, 2, 2],  # trace 2
            [3, 3, 3],  # trace 3
            [4, 4, 4],  # trace 4
            [5, 5, 5],  # trace 5
        ],
        dtype=np.float32,
    )

    plaintext = np.array(
        [
            [0],
            [1],
            [2],
            [3],
            [4],
            [5],
        ],
        dtype=np.uint8,
    )

    # Create real input H5 file
    with h5py.File(input_path, "w") as hf:
        hf.create_dataset("traces", data=traces)

        metadata = hf.create_group("metadata")
        metadata.create_dataset("plaintext", data=plaintext)

    # Run the real service
    service = TraceProcessingService(
        input_path=str(input_path),
        output_path=str(output_path),
        processor=OddTraceProcessor(),
    )

    service.run()

    # Check real output H5 file
    with h5py.File(output_path, "r") as hf:
        result = hf["traces"][:]

    expected = np.array(
        [
            [1, 1, 1],
            [3, 3, 3],
            [5, 5, 5],
        ],
        dtype=np.float32,
    )

    print(result)

    np.testing.assert_array_equal(result, expected)


class IdentityProcessor(TraceProcessor):
    def process(self, batch: Batch) -> Batch:
        return batch

    def output_shape(self, input_shape):
        return input_shape


class HalveSamplesProcessor(TraceProcessor):
    def process(self, batch: Batch) -> Batch:
        return Batch(indices=batch.indices, traces=batch.traces[:, ::2], metadata=batch.metadata)

    def output_shape(self, input_shape):
        trace_count, sample_count = input_shape
        return trace_count, (sample_count + 1) // 2


def _write_raw_input(path):
    from scapyter.infrastructure.h5.trace_scaling import TraceScaling
    from scapyter.infrastructure.h5.writers.h5_project_file_writer import (
        H5ProjectFileWriter,
    )

    codes = np.arange(12, dtype=np.int16).reshape(3, 4)
    writer = H5ProjectFileWriter(
        str(path), 3, scaling=TraceScaling(gain=0.5, offset=1.0), horiz_interval=1e-9
    )
    writer.save_batch(
        Batch(indices=range(3), traces=codes, metadata={"plaintext": np.zeros((3, 16), np.uint8)})
    )
    return codes


def test_raw_input_is_written_out_as_volts_with_sample_period(tmp_path):
    input_path, output_path = tmp_path / "in.h5", tmp_path / "out.h5"
    codes = _write_raw_input(input_path)

    TraceProcessingService(str(input_path), str(output_path), IdentityProcessor()).run(batch_size=2)

    with h5py.File(output_path, "r") as hf:
        assert hf["traces"].dtype == np.float32
        np.testing.assert_allclose(hf["traces"][:], codes * 0.5 - 1.0)
        assert "trace_format" not in hf.attrs
        assert hf.attrs["horiz_interval"] == 1e-9


def test_sample_period_is_dropped_when_processor_changes_time_axis(tmp_path):
    input_path, output_path = tmp_path / "in.h5", tmp_path / "out.h5"
    _write_raw_input(input_path)

    TraceProcessingService(str(input_path), str(output_path), HalveSamplesProcessor()).run()

    with h5py.File(output_path, "r") as hf:
        assert hf["traces"].shape == (3, 2)
        assert "horiz_interval" not in hf.attrs
