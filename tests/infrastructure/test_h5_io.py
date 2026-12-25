import h5py
import numpy as np
import pytest

from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import (
    H5ProjectFileReader,
)
from scapyter.infrastructure.h5.writers.h5_project_file_writer import (
    H5ProjectFileWriter,
)
from scapyter.infrastructure.h5.trace_scaling import TraceScaling


def make_batch(start, stop, traces, metadata):
    return Batch(indices=range(start, stop), traces=traces, metadata=metadata)


def write_in_batches(writer, traces, metadata, batch_size):
    for start in range(0, len(traces), batch_size):
        stop = min(start + batch_size, len(traces))
        writer.save_batch(
            make_batch(
                start,
                stop,
                traces[start:stop],
                {k: v[start:stop] for k, v in metadata.items()},
            )
        )


@pytest.fixture
def dataset():
    rng = np.random.default_rng(0)
    n = 10
    return {
        "traces": rng.normal(size=(n, 7)).astype(np.float32),
        "metadata": {
            "plaintext": rng.integers(0, 256, size=(n, 16), dtype=np.uint8),
            "ciphertext": rng.integers(0, 256, size=(n, 16), dtype=np.uint8),
        },
    }


@pytest.mark.parametrize("batch_size", [1, 3, 10])
def test_write_then_read_round_trip(tmp_path, dataset, batch_size):
    path = tmp_path / "project.h5"
    traces, metadata = dataset["traces"], dataset["metadata"]

    write_in_batches(H5ProjectFileWriter(str(path), len(traces)), traces, metadata, batch_size)

    with H5ProjectFileReader(str(path)) as reader:
        assert reader.trace_count == len(traces)
        assert reader.sample_count == traces.shape[1]

        batch = reader.get_batch(Range(0, len(traces)))
        np.testing.assert_array_equal(batch.traces, traces)
        for key, value in metadata.items():
            np.testing.assert_array_equal(batch.metadata[key], value)


def test_read_sub_range_and_sample_window(tmp_path, dataset):
    path = tmp_path / "project.h5"
    traces, metadata = dataset["traces"], dataset["metadata"]
    write_in_batches(H5ProjectFileWriter(str(path), len(traces)), traces, metadata, 4)

    with H5ProjectFileReader(str(path)) as reader:
        batch = reader.get_batch(Range(2, 6), sample_range=Range(1, 5))
        assert batch.indices == range(2, 6)
        np.testing.assert_array_equal(batch.traces, traces[2:6, 1:5])
        np.testing.assert_array_equal(
            batch.metadata["plaintext"], metadata["plaintext"][2:6]
        )

        single = reader.get_single_batch(3)
        np.testing.assert_array_equal(single.traces, traces[3:4])

        np.testing.assert_array_equal(
            reader.get_metadata("ciphertext", Range(5, 8)),
            metadata["ciphertext"][5:8],
        )


def test_get_metadata_unknown_field_raises(tmp_path, dataset):
    path = tmp_path / "project.h5"
    write_in_batches(
        H5ProjectFileWriter(str(path), 10), dataset["traces"], dataset["metadata"], 10
    )
    with H5ProjectFileReader(str(path)) as reader:
        with pytest.raises(ValueError, match="nonce"):
            reader.get_metadata("nonce", Range(0, 1))


def test_one_dimensional_metadata_is_supported(tmp_path):
    path = tmp_path / "project.h5"
    traces = np.zeros((6, 3), dtype=np.float32)
    fixed = np.array([1, 0, 1, 1, 0, 0], dtype=np.uint8)

    write_in_batches(H5ProjectFileWriter(str(path), 6), traces, {"fixed": fixed}, 4)

    with H5ProjectFileReader(str(path)) as reader:
        np.testing.assert_array_equal(
            reader.get_batch(Range(0, 6)).metadata["fixed"], fixed
        )


def test_metadata_dtype_is_preserved(tmp_path):
    path = tmp_path / "project.h5"
    traces = np.zeros((3, 2), dtype=np.float32)
    counter = np.array([[300], [1000], [70000]], dtype=np.uint32)

    write_in_batches(H5ProjectFileWriter(str(path), 3), traces, {"counter": counter}, 2)

    with H5ProjectFileReader(str(path)) as reader:
        read = reader.get_batch(Range(0, 3)).metadata["counter"]
        assert read.dtype == np.uint32
        np.testing.assert_array_equal(read, counter)


def test_alias_maps_to_logical_name_without_duplicate(tmp_path):
    path = tmp_path / "aliased.h5"
    plaintext = np.arange(32, dtype=np.uint8).reshape(2, 16)
    with h5py.File(path, "w") as hf:
        hf["traces"] = np.zeros((2, 3), dtype=np.float32)
        hf["metadata/plain_text"] = plaintext
        hf["metadata/secret_key"] = plaintext
        hf["metadata/nonce"] = np.array([7, 8], dtype=np.uint8)

    with H5ProjectFileReader(str(path)) as reader:
        batch = reader.get_batch(Range(0, 2))
        assert set(batch.metadata) == {"plaintext", "key", "nonce"}
        np.testing.assert_array_equal(batch.plaintexts, plaintext)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        H5ProjectFileReader(str(tmp_path / "nope.h5"))


@pytest.mark.parametrize("missing", ["traces", "metadata"])
def test_invalid_structure_raises(tmp_path, missing):
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as hf:
        if missing != "traces":
            hf["traces"] = np.zeros((1, 1))
        if missing != "metadata":
            hf["metadata/plaintext"] = np.zeros((1, 16), dtype=np.uint8)

    with pytest.raises(ValueError, match="Invalid HDF5 format"):
        H5ProjectFileReader(str(path))


# --- raw int16 files with TraceScaling ---------------------------------------


@pytest.fixture
def raw_codes():
    return np.array([[-2048, 0, 2047], [100, -100, 5]], dtype=np.int16)


SCALING = TraceScaling(gain=0.25, offset=1.5, adc_bits=12)


def write_raw(path, codes, scaling=SCALING, horiz_interval=1e-9):
    writer = H5ProjectFileWriter(
        str(path), len(codes), scaling=scaling, horiz_interval=horiz_interval
    )
    writer.save_batch(
        make_batch(0, len(codes), codes, {"plaintext": np.zeros((len(codes), 16), np.uint8)})
    )


def test_raw_writer_stores_int16_and_scaling_attrs(tmp_path, raw_codes):
    path = tmp_path / "raw.h5"
    write_raw(path, raw_codes)

    with h5py.File(path, "r") as hf:
        assert hf["traces"].dtype == np.int16
        np.testing.assert_array_equal(hf["traces"][:], raw_codes)
        assert hf.attrs["trace_format"] == "int16_raw"
        assert TraceScaling.from_attrs(hf.attrs) == SCALING


def test_reader_converts_raw_file_to_volts(tmp_path, raw_codes):
    path = tmp_path / "raw.h5"
    write_raw(path, raw_codes)

    with H5ProjectFileReader(str(path)) as reader:
        assert reader.is_raw
        assert reader.scaling == SCALING
        assert reader.horiz_interval == pytest.approx(1e-9)
        traces = reader.get_batch(Range(0, 2)).traces
        assert traces.dtype == np.float32
        np.testing.assert_allclose(traces, raw_codes * 0.25 - 1.5)
        np.testing.assert_allclose(
            reader.get_single_batch(1, sample_range=Range(1, 3)).traces,
            raw_codes[1:2, 1:3] * 0.25 - 1.5,
        )


def test_reader_can_return_raw_codes(tmp_path, raw_codes):
    path = tmp_path / "raw.h5"
    write_raw(path, raw_codes)

    with H5ProjectFileReader(str(path), as_volts=False) as reader:
        assert reader.is_raw and not reader.as_volts
        traces = reader.get_batch(Range(0, 2)).traces
        assert traces.dtype == np.int16
        np.testing.assert_array_equal(traces, raw_codes)


def test_float_file_is_returned_unchanged(tmp_path, dataset):
    path = tmp_path / "project.h5"
    write_in_batches(
        H5ProjectFileWriter(str(path), 10), dataset["traces"], dataset["metadata"], 10
    )
    with H5ProjectFileReader(str(path)) as reader:
        assert not reader.is_raw
        assert not reader.as_volts
        assert reader.horiz_interval is None
        np.testing.assert_array_equal(
            reader.get_batch(Range(0, 10)).traces, dataset["traces"]
        )


def test_float_file_can_record_horiz_interval(tmp_path, dataset):
    path = tmp_path / "project.h5"
    writer = H5ProjectFileWriter(str(path), 10, horiz_interval=2e-9)
    write_in_batches(writer, dataset["traces"], dataset["metadata"], 5)
    with H5ProjectFileReader(str(path)) as reader:
        assert not reader.is_raw
        assert reader.horiz_interval == pytest.approx(2e-9)


def test_raw_writer_rejects_non_int16(tmp_path):
    writer = H5ProjectFileWriter(str(tmp_path / "raw.h5"), 1, scaling=SCALING)
    with pytest.raises(TypeError, match="int16"):
        writer.save_batch(make_batch(0, 1, np.zeros((1, 3), np.float32), {}))
    assert not (tmp_path / "raw.h5").exists()


def test_unknown_trace_format_raises(tmp_path):
    path = tmp_path / "odd.h5"
    with h5py.File(path, "w") as hf:
        hf["traces"] = np.zeros((1, 1), dtype=np.int16)
        hf["metadata/plaintext"] = np.zeros((1, 16), dtype=np.uint8)
        hf.attrs["trace_format"] = "int8_raw"

    with pytest.raises(ValueError, match="int8_raw"):
        H5ProjectFileReader(str(path))


def test_raw_format_without_gain_raises(tmp_path):
    path = tmp_path / "broken.h5"
    with h5py.File(path, "w") as hf:
        hf["traces"] = np.zeros((1, 1), dtype=np.int16)
        hf["metadata/plaintext"] = np.zeros((1, 16), dtype=np.uint8)
        hf.attrs["trace_format"] = "int16_raw"
        hf.attrs["vertical_offset"] = 0.0

    with pytest.raises(ValueError, match="vertical_gain"):
        H5ProjectFileReader(str(path))


def test_reader_reads_trace_collector_timing(tmp_path, dataset):
    from scapyter.infrastructure.h5.readers.h5_project_file_reader import time_origin_at

    path = tmp_path / "project.h5"
    writer = H5ProjectFileWriter(str(path), 10)
    write_in_batches(writer, dataset["traces"], dataset["metadata"], 10)
    with h5py.File(path, "a") as hf:
        hf.attrs["sample_interval_s"] = 4e-9  # no horiz_interval: the fallback
        hf.attrs["trigger_offset_s"] = -1e-6
    with H5ProjectFileReader(str(path)) as reader:
        assert reader.horiz_interval == pytest.approx(4e-9)
        assert reader.time_origin == pytest.approx(-1e-6)
        assert time_origin_at(reader, 100) == pytest.approx(-1e-6 + 400e-9)


def test_nan_trigger_offset_means_unknown(tmp_path, dataset):
    path = tmp_path / "project.h5"
    writer = H5ProjectFileWriter(str(path), 10, horiz_interval=1e-9)
    write_in_batches(writer, dataset["traces"], dataset["metadata"], 10)
    with h5py.File(path, "a") as hf:
        hf.attrs["trigger_offset_s"] = np.nan
    with H5ProjectFileReader(str(path)) as reader:
        assert reader.time_origin is None


def test_write_time_axis_sets_and_removes(tmp_path, dataset):
    from scapyter.infrastructure.h5.writers.h5_project_file_writer import write_time_axis

    path = tmp_path / "project.h5"
    writer = H5ProjectFileWriter(str(path), 10, time_origin=-2e-6)
    write_in_batches(writer, dataset["traces"], dataset["metadata"], 10)
    with H5ProjectFileReader(str(path)) as reader:
        assert reader.time_origin == pytest.approx(-2e-6)
    write_time_axis(str(path), 1e-9, None)
    with H5ProjectFileReader(str(path)) as reader:
        assert reader.horiz_interval == pytest.approx(1e-9)
        assert reader.time_origin is None
