import asyncio
from dataclasses import replace

import h5py
import numpy as np
import pytest

from scapyter.application.analysis_runner import SLICE_ATTR, estimate_memory, run_resync, run_slice
from scapyter.application.config import ResyncConfig, SliceConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.resync_alignment import open_project_file
from scapyter.infrastructure.h5.trace_scaling import TraceScaling
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.conftest import JITTER_WINDOW

SCALING = TraceScaling(gain=0.002, offset=0.1)


def quiet(done, total):
    pass


@pytest.fixture(scope="module")
def raw_file(tmp_path_factory):
    rng = np.random.default_rng(5)
    codes = rng.integers(-3000, 3000, (90, 500), dtype=np.int16)
    meta = {
        "plaintext": rng.integers(0, 256, (90, 16), dtype=np.uint8),
        "counter": np.arange(90, dtype=np.uint32),  # 1-D metadata
    }
    path = tmp_path_factory.mktemp("raw") / "raw.h5"
    writer = H5ProjectFileWriter(str(path), 90, scaling=SCALING, horiz_interval=4e-9,
                                 time_origin=-1e-6)
    writer.save_batch(Batch(range(90), codes, meta))
    return str(path), codes, meta


def stored(path):
    with open_project_file(path, as_volts=False) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
        return batch.traces, batch.metadata, reader


def test_config_round_trips_and_validates():
    config = SliceConfig(file_path="/d/a.h5", trace_range=(5, 50), sample_range=(100, 300), step=2)
    assert config_from_json(config.to_json()) == config
    assert config.resolved_output_path == "/d/a_slice.h5"
    with pytest.raises(ValueError, match="step"):
        replace(config, step=0)
    with pytest.raises(ValueError, match="differ"):
        replace(config, output_path="/d/a.h5")


def test_raw_slice_keeps_codes_scaling_and_metadata(raw_file, tmp_path):
    path, codes, meta = raw_file
    config = SliceConfig(file_path=path, trace_range=(10, 70), sample_range=(100, 351), step=3,
                         batch_size=25, output_path=str(tmp_path / "s.h5"))
    report = run_slice(config, on_progress=quiet)
    assert (report.trace_count, report.sample_count, report.raw) == (60, 84, True)

    traces, metadata, reader = stored(report.output_path)
    assert traces.dtype == np.int16
    np.testing.assert_array_equal(traces, codes[10:70, 100:351:3])
    np.testing.assert_array_equal(metadata["plaintext"], meta["plaintext"][10:70])
    np.testing.assert_array_equal(metadata["counter"], meta["counter"][10:70])
    with open_project_file(report.output_path) as volts:
        assert volts.horiz_interval == pytest.approx(12e-9)
        # sample 100 of the source, 1 us before the trigger + 100 x 4 ns
        assert volts.time_origin == pytest.approx(-1e-6 + 100 * 4e-9)
        np.testing.assert_allclose(
            volts.get_batch(Range(0, 2)).traces, codes[10:12, 100:351:3] * 0.002 - 0.1, rtol=1e-6
        )
    with h5py.File(report.output_path) as hf:
        assert config_from_json(hf.attrs[SLICE_ATTR]) == config


def test_slice_of_an_aligned_view(jitter_file, tmp_path):
    path, _ = jitter_file
    alignment = run_resync(
        ResyncConfig(file_path=path, reference_window=JITTER_WINDOW, max_shift=20,
                     output_path=str(tmp_path / "j.resync.h5")),
        on_progress=quiet,
    ).output_path
    report = run_slice(SliceConfig(file_path=alignment, sample_range=(30, 90)), on_progress=quiet)
    assert report.output_path == str(tmp_path / "j_resync_slice.h5")
    with open_project_file(alignment) as aligned, open_project_file(report.output_path) as sliced:
        np.testing.assert_array_equal(
            sliced.get_batch(Range(0, sliced.trace_count)).traces,
            aligned.get_batch(Range(0, aligned.trace_count), Range(30, 90)).traces,
        )


def test_cancel_leaves_no_output_and_input_is_protected(raw_file, tmp_path):
    path, _, _ = raw_file
    config = SliceConfig(file_path=path, batch_size=10, output_path=str(tmp_path / "s.h5"))

    def cancel(done, total):
        if done / total > 0.5:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        run_slice(config, on_progress=cancel)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="exceeds"):
        run_slice(replace(config, sample_range=(0, 600)), on_progress=quiet)


def test_notebook_reproduces_runner(raw_file, tmp_path):
    path, _, _ = raw_file
    config = SliceConfig(file_path=path, trace_range=(3, 80), sample_range=(7, 400), step=4,
                         batch_size=30, output_path=str(tmp_path / "nb.h5"))
    assert estimate_memory(config, 90, 500).total > 0
    execute(config_to_notebook(config))
    report = run_slice(replace(config, output_path=str(tmp_path / "runner.h5")), on_progress=quiet)
    np.testing.assert_array_equal(stored(config.output_path)[0], stored(report.output_path)[0])


def test_gui_tab(raw_file, tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path, codes, _ = raw_file
    app = ScapyterApp(path)
    app.__panel__()
    tab = app.slice
    assert tab.output_path.value.endswith("raw_slice.h5")
    tab.ranges.trace_start.value, tab.ranges.trace_end.value = 20, 40
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = 50, 150
    tab.step.value = 2
    assert "20 traces × 50 samples" in tab.size_note.object
    assert "raw int16" in tab.size_note.object
    tab.output_path.value = str(tmp_path / "gui.h5")
    tab.open_output.value = True
    config = tab.config_from_widgets()
    asyncio.run(tab._on_run())
    assert "Saved **20 traces × 50 samples**" in tab.results[0].object, tab.message.object
    assert app.state.file_path == str(tmp_path / "gui.h5")
    assert app.state.sample_count == 50

    fresh = ScapyterApp(path).slice
    fresh.set_config(config)
    assert fresh.config_from_widgets() == config
