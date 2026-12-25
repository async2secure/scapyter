from dataclasses import replace

import h5py
import numpy as np
import pytest

from scapyter.application.analysis_runner import (
    RESYNC_GROUP,
    estimate_memory,
    export_aligned,
    preview_resync,
    run_cpa,
    run_resync,
)
from scapyter.application.config import CpaConfig, ResyncConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.application.results_io import load_report, save_report
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncAlignment,
    ResyncedReader,
    is_resync_file,
    open_project_file,
)
from scapyter.infrastructure.h5.trace_scaling import TraceScaling
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.conftest import JITTER_LEAK, JITTER_WINDOW, KEY, make_jittered_traces


def quiet(done, total):
    pass


def resync_config(path, tmp_path, name="aligned.h5", **kwargs):
    kwargs.setdefault("output_path", str(tmp_path / name))
    return ResyncConfig(
        file_path=path, reference_window=JITTER_WINDOW, max_shift=20, batch_size=64, **kwargs
    )


def read_all(path, as_volts=True):
    with open_project_file(path, as_volts=as_volts) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
        return batch.traces, batch.metadata


# -- config -------------------------------------------------------------- #
def test_config_round_trips_and_validates():
    config = ResyncConfig(file_path="/data/a.h5", reference_window=(10, 30), min_score=0.6)
    assert config_from_json(config.to_json()) == config
    assert config.output_mode == "alignment"
    assert config.resolved_output_path == "/data/a.resync.h5"
    assert replace(config, output_mode="copy").resolved_output_path == "/data/a_resync.h5"
    assert config.search_range(1000) == Range(0, 80)

    with pytest.raises(ValueError, match="reference_window is required"):
        ResyncConfig(file_path="a.h5")
    with pytest.raises(ValueError, match="sample_range"):
        ResyncConfig(file_path="a.h5", reference_window=(1, 5), sample_range=(0, 10))
    with pytest.raises(ValueError, match="differ"):
        ResyncConfig(file_path="a.h5", reference_window=(1, 5), output_path="a.h5")
    with pytest.raises(ValueError, match="min_score"):
        ResyncConfig(file_path="a.h5", reference_window=(1, 5), min_score=1.5)
    with pytest.raises(ValueError, match="output_mode"):
        ResyncConfig(file_path="a.h5", reference_window=(1, 5), output_mode="inplace")


# -- alignment files (default) ------------------------------------------ #
def test_alignment_file_gives_aligned_traces(jitter_file, tmp_path):
    path, shifts = jitter_file
    report = run_resync(resync_config(path, tmp_path), on_progress=quiet)

    np.testing.assert_array_equal(report.shifts, shifts)
    assert report.kept_count == len(shifts) and report.at_search_limit == 0
    assert is_resync_file(report.output_path)
    # tiny next to the traces
    assert (tmp_path / "aligned.h5").stat().st_size < 0.2 * (
        len(shifts) * 200 * 4
    )

    traces, metadata = read_all(report.output_path)
    original, original_metadata = read_all(path)
    assert traces.shape == original.shape
    np.testing.assert_array_equal(metadata["plaintext"], original_metadata["plaintext"])
    assert np.std(traces[:, slice(*JITTER_WINDOW)], axis=0).max() < 1.0
    for i in (1, 7, 100):
        np.testing.assert_array_equal(
            traces[i, 30:170], original[i, 30 + shifts[i] : 170 + shifts[i]]
        )


def test_cpa_on_the_alignment_file_and_saved_results(jitter_file, tmp_path):
    path, _ = jitter_file
    leak = Range(JITTER_LEAK, JITTER_LEAK + 16)
    before = run_cpa(CpaConfig(file_path=path, sample_range=leak), on_progress=quiet)
    aligned = run_resync(resync_config(path, tmp_path), on_progress=quiet).output_path
    after = run_cpa(CpaConfig(file_path=aligned, sample_range=leak), on_progress=quiet)

    assert bytes(after.recovered_bytes[b] for b in range(16)) == KEY
    assert bytes(before.recovered_bytes[b] for b in range(16)) != KEY

    # saved results point at the aligned view
    loaded = load_report(save_report(after, tmp_path / "cpa.h5"))
    assert loaded.config.file_path == aligned


def test_min_score_drops_poor_matches(jitter_file, tmp_path):
    path, shifts = jitter_file
    # a narrow search range: traces shifted further can't match well
    config = replace(resync_config(path, tmp_path, min_score=0.8), max_shift=5)
    report = run_resync(config, on_progress=quiet)

    reachable = np.abs(shifts) <= 5
    np.testing.assert_array_equal(report.kept, reachable)
    traces, metadata = read_all(report.output_path)
    _, original_metadata = read_all(path)
    assert len(traces) == reachable.sum()
    np.testing.assert_array_equal(metadata["plaintext"], original_metadata["plaintext"][reachable])
    with open_project_file(report.output_path) as reader:
        np.testing.assert_array_equal(reader.alignment.source_trace, np.flatnonzero(reachable))


def test_resyncing_an_alignment_file_is_refused(jitter_file, tmp_path):
    path, _ = jitter_file
    aligned = run_resync(resync_config(path, tmp_path), on_progress=quiet).output_path
    again = ResyncConfig(file_path=aligned, reference_window=JITTER_WINDOW, output_path=str(tmp_path / "x.h5"))
    with pytest.raises(ValueError, match="already an aligned view"):
        run_resync(again, on_progress=quiet)
    with pytest.raises(ValueError, match="already an aligned view"):
        preview_resync(again, 0, 5)


# -- aligned copies ------------------------------------------------------ #
def test_copy_matches_the_alignment_file(jitter_file, tmp_path):
    path, shifts = jitter_file
    side = run_resync(resync_config(path, tmp_path, "side.h5", min_score=0.9), on_progress=quiet)
    progress = []
    copy = run_resync(
        resync_config(path, tmp_path, "copy.h5", min_score=0.9, output_mode="copy"),
        on_progress=lambda d, t: progress.append(d / t),
    )
    np.testing.assert_array_equal(copy.shifts, side.shifts)
    assert progress == sorted(progress) and progress[-1] == 1.0

    with H5ProjectFileReader(copy.output_path) as reader:
        assert not isinstance(reader, ResyncedReader)
    side_traces, side_meta = read_all(side.output_path)
    copy_traces, copy_meta = read_all(copy.output_path)
    np.testing.assert_array_equal(copy_traces, side_traces)
    np.testing.assert_array_equal(copy_meta["plaintext"], side_meta["plaintext"])
    with h5py.File(copy.output_path) as hf:
        np.testing.assert_array_equal(hf[RESYNC_GROUP]["shift"][()], side.shifts[side.kept])
        assert config_from_json(hf[RESYNC_GROUP].attrs["config"]).output_mode == "copy"


def test_export_an_existing_alignment(jitter_file, tmp_path):
    path, _ = jitter_file
    side = run_resync(resync_config(path, tmp_path), on_progress=quiet).output_path
    with open_project_file(side, as_volts=False) as reader:
        out = export_aligned(reader, tmp_path / "exported.h5", batch_size=50, on_progress=quiet)
        with pytest.raises(ValueError, match="new file"):
            export_aligned(reader, side, on_progress=quiet)
    np.testing.assert_array_equal(read_all(out)[0], read_all(side)[0])


def test_raw_files_stay_raw_and_trace_range(tmp_path):
    traces, metadata, shifts = make_jittered_traces(n=120)
    scaling = TraceScaling(gain=0.01, offset=0.0)
    codes = np.round(traces / scaling.gain).astype(np.int16)
    path = str(tmp_path / "raw.h5")
    writer = H5ProjectFileWriter(path, len(codes), scaling=scaling, horiz_interval=1e-9)
    writer.save_batch(Batch(range(len(codes)), codes, metadata))

    for mode in ("alignment", "copy"):
        config = ResyncConfig(
            file_path=path, trace_range=(20, 100), reference_window=JITTER_WINDOW,
            max_shift=20, output_mode=mode, output_path=str(tmp_path / f"{mode}.h5"),
        )
        report = run_resync(config, on_progress=quiet)
        np.testing.assert_array_equal(report.shifts, shifts[20:100])
        with open_project_file(report.output_path, as_volts=False) as reader:
            assert reader.is_raw and reader.horiz_interval == 1e-9
            assert reader.trace_count == 80
            assert reader.get_batch(Range(0, 1)).traces.dtype == np.int16


@pytest.mark.parametrize("mode", ["alignment", "copy"])
def test_cancel_leaves_no_output(jitter_file, tmp_path, mode):
    path, _ = jitter_file
    config = resync_config(path, tmp_path, output_mode=mode)

    def cancel(done, total):
        if done / total > 0.5:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        run_resync(config, on_progress=cancel)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", ["alignment", "copy"])
def test_replaces_an_existing_output(jitter_file, tmp_path, mode):
    path, shifts = jitter_file
    config = resync_config(path, tmp_path, output_mode=mode)
    run_resync(replace(config, min_score=0.99), on_progress=quiet)
    run_resync(config, on_progress=quiet)
    assert len(read_all(config.output_path)[0]) == len(shifts)


# -- preview, memory, notebook ------------------------------------------- #
def test_preview_aligns_without_writing(jitter_file, tmp_path):
    path, shifts = jitter_file
    config = resync_config(path, tmp_path)
    preview = preview_resync(config, first=5, count=10)

    np.testing.assert_array_equal(preview.shifts, shifts[5:15])
    assert preview.indices == list(range(5, 15))
    assert preview.sample_start == JITTER_WINDOW[0] - 20
    assert preview.before.shape == preview.after.shape == (10, 70)
    assert np.std(preview.after[:, 20:50], axis=0).max() < 1.0
    assert not (tmp_path / "aligned.h5").exists()


@pytest.mark.parametrize("mode", ["alignment", "copy"])
def test_notebook_reproduces_runner(jitter_file, tmp_path, mode):
    path, shifts = jitter_file
    config = resync_config(path, tmp_path, "nb.h5", min_score=0.5, output_mode=mode)
    assert estimate_memory(config, 400, 200).total > 0

    namespace = execute(config_to_notebook(config), include_plots=True)
    np.testing.assert_array_equal(namespace["shifts"], shifts)
    report = run_resync(replace(config, output_path=str(tmp_path / "runner.h5")), on_progress=quiet)
    np.testing.assert_array_equal(read_all(config.output_path)[0], read_all(report.output_path)[0])


def periodic_with_feature(tmp_path, n=80):
    """A pattern repeating every 10 samples; even traces also carry a one-off
    feature in the window (a clear match), odd traces don't (uncertain)."""
    rng = np.random.default_rng(4)
    cycle = rng.normal(0, 1, 10)
    feature = rng.normal(0, 3, 12)
    traces = np.tile(cycle, (n, 30)) + rng.normal(0, 0.05, (n, 300))
    traces[::2, 124:136] += feature
    path = tmp_path / "periodic.h5"
    writer = H5ProjectFileWriter(str(path), n)
    writer.save_batch(Batch(range(n), traces.astype(np.float32), {"plaintext": np.zeros((n, 16), np.uint8)}))
    return str(path)


def test_max_runner_up_drops_uncertain_matches(tmp_path):
    path = periodic_with_feature(tmp_path)
    config = ResyncConfig(
        file_path=path, reference_window=(100, 160), max_shift=25,
        output_path=str(tmp_path / "p.resync.h5"), max_runner_up=0.95,
    )
    report = run_resync(config, on_progress=quiet)
    np.testing.assert_array_equal(report.kept, np.arange(80) % 2 == 0)
    assert report.dropped_uncertain == 40 and report.dropped_poor == 0
    alignment, _ = ResyncAlignment.load(report.output_path)
    np.testing.assert_array_equal(alignment.source_trace, np.arange(0, 80, 2))

    # the reference trace (0) has the feature; with only odd traces nothing is clear
    with pytest.raises(ValueError, match="Drop uncertain"):
        run_resync(replace(config, trace_range=(1, 2)), on_progress=quiet)

    # the notebook keeps the same traces
    namespace = execute(config_to_notebook(replace(config, output_path=str(tmp_path / "nb.resync.h5"))))
    np.testing.assert_array_equal(namespace["keep"], report.kept)


def test_max_runner_up_validation_and_round_trip():
    config = ResyncConfig(file_path="a.h5", reference_window=(1, 5), max_runner_up=0.9)
    assert config_from_json(config.to_json()) == config
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError, match="max_runner_up"):
            ResyncConfig(file_path="a.h5", reference_window=(1, 5), max_runner_up=bad)
