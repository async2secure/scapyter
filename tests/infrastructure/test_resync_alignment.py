import shutil

import h5py
import numpy as np
import pytest

from scapyter.domain.signal_processing.resync.normalized_cross_correlation import shift_trace
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncAlignment,
    ResyncedReader,
    fingerprint,
    is_resync_file,
    open_project_file,
)
from scapyter.infrastructure.h5.trace_scaling import TraceScaling
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter

N, S = 40, 50


@pytest.fixture
def trace_file(tmp_path):
    rng = np.random.default_rng(3)
    traces = rng.normal(size=(N, S)).astype(np.float32)
    metadata = {
        "plaintext": rng.integers(0, 256, (N, 16), dtype=np.uint8),
        "flag": np.arange(N, dtype=np.int32),
    }
    path = tmp_path / "traces" / "t.h5"
    path.parent.mkdir()
    H5ProjectFileWriter(str(path), N).save_batch(Batch(range(N), traces, metadata))
    return path, traces, metadata


def make_alignment(path, keep=None, pad_mode="edge", seed=0):
    rng = np.random.default_rng(seed)
    # include shifts larger than the whole trace
    shifts = rng.integers(-60, 61, N)
    keep = np.ones(N, bool) if keep is None else keep
    return ResyncAlignment(
        source_trace=np.flatnonzero(keep),
        shift=shifts[keep],
        score=np.linspace(0, 1, N)[keep],
        pad_mode=pad_mode,
        source_trace_count=N,
        source_sample_count=S,
        fingerprint=fingerprint(path),
    )


def expected(traces, alignment):
    return np.stack(
        [
            shift_trace(traces[row], int(s), alignment.pad_mode)
            for row, s in zip(alignment.source_trace, alignment.shift)
        ]
    )


@pytest.mark.parametrize("pad_mode", ["edge", "zero"])
def test_every_window_matches_shifting_whole_traces(trace_file, tmp_path, pad_mode):
    path, traces, _ = trace_file
    alignment = make_alignment(path, pad_mode=pad_mode)
    full = expected(traces, alignment)
    side = alignment.save(tmp_path / "t.resync.h5", path)

    with open_project_file(side) as reader:
        assert isinstance(reader, ResyncedReader)
        assert (reader.trace_count, reader.sample_count) == (N, S)
        for a, b in [(0, S), (0, 1), (S - 1, S), (10, 30), (0, 7), (44, S), (20, 20)]:
            for t0, t1 in [(0, N), (5, 6), (13, 29)]:
                got = reader.get_batch(Range(t0, t1), Range(a, b)).traces
                np.testing.assert_array_equal(got, full[t0:t1, a:b], err_msg=f"{a}:{b} {t0}:{t1}")


def test_dropped_traces_and_metadata(trace_file, tmp_path):
    path, traces, metadata = trace_file
    keep = np.arange(N) % 3 != 1
    alignment = make_alignment(path, keep=keep)
    side = alignment.save(tmp_path / "t.resync.h5", path)

    with open_project_file(side) as reader:
        assert reader.trace_count == keep.sum()
        batch = reader.get_batch(Range(2, 9))
        np.testing.assert_array_equal(batch.traces, expected(traces, alignment)[2:9])
        np.testing.assert_array_equal(batch.metadata["flag"], np.flatnonzero(keep)[2:9])
        np.testing.assert_array_equal(
            reader.get_metadata("plaintext", Range(0, reader.trace_count)),
            metadata["plaintext"][keep],
        )
        assert batch.indices == range(2, 9)
        assert reader.metadata_names == ["flag", "plaintext"]
        with pytest.raises(ValueError, match="outside"):
            reader.get_batch(Range(0, N))


def test_raw_files_give_volts_or_codes(tmp_path):
    rng = np.random.default_rng(1)
    codes = rng.integers(-2000, 2000, (N, S), dtype=np.int16)
    scaling = TraceScaling(gain=0.001, offset=0.5)
    path = tmp_path / "raw.h5"
    H5ProjectFileWriter(str(path), N, scaling=scaling, horiz_interval=2e-9).save_batch(
        Batch(range(N), codes, {"plaintext": np.zeros((N, 16), np.uint8)})
    )
    side = make_alignment(path).save(tmp_path / "raw.resync.h5", path)

    with open_project_file(side) as reader:
        assert reader.is_raw and reader.horiz_interval == 2e-9
        volts = reader.get_batch(Range(0, 3)).traces
        assert volts.dtype == np.float32
    with open_project_file(side, as_volts=False) as reader:
        raw = reader.get_batch(Range(0, 3)).traces
        assert raw.dtype == np.int16
    np.testing.assert_allclose(volts, scaling.to_volts(raw))


def test_folder_can_be_moved(trace_file, tmp_path):
    path, traces, _ = trace_file
    alignment = make_alignment(path)
    alignment.save(path.parent / "t.resync.h5", path)
    moved = tmp_path / "moved"
    shutil.move(path.parent, moved)

    with open_project_file(moved / "t.resync.h5") as reader:
        assert reader.source_path == str((moved / "t.h5").resolve())
        np.testing.assert_array_equal(reader.get_batch(Range(0, N)).traces, expected(traces, alignment))


def test_missing_or_different_trace_file_is_refused(trace_file, tmp_path):
    path, traces, metadata = trace_file
    side = make_alignment(path).save(tmp_path / "t.resync.h5", path)

    with h5py.File(path, "a") as hf:
        hf["traces"][0, 0] += 1.0  # the trace file changed since
    with pytest.raises(ValueError, match="not the trace file"):
        open_project_file(side)

    path.unlink()
    with pytest.raises(FileNotFoundError, match="Trace file for t.resync.h5 not found"):
        open_project_file(side)


def test_detects_alignment_files(trace_file, tmp_path):
    path, _, _ = trace_file
    side = make_alignment(path).save(tmp_path / "t.resync.h5", path)
    assert is_resync_file(side)
    assert not is_resync_file(path)
    assert not is_resync_file(tmp_path / "missing.h5")
    assert isinstance(open_project_file(path), H5ProjectFileReader)
    assert list(tmp_path.glob("*.part")) == []


def test_alignment_validates(trace_file):
    path, _, _ = trace_file
    with pytest.raises(ValueError, match="increasing"):
        ResyncAlignment([3, 1], [0, 0], [1, 1], "edge", N, S, "x")
    with pytest.raises(ValueError, match="same length"):
        ResyncAlignment([0, 1], [0], [1, 1], "edge", N, S, "x")
    source = H5ProjectFileReader(str(path))
    with pytest.raises(ValueError, match="not 40 x 50"):
        ResyncedReader(ResyncAlignment([0], [0], [1], "edge", N + 1, S, "x"), source)
