"""Sub-sample shifts and refined references through the whole resync pipeline."""

import asyncio
import re
from dataclasses import replace

import h5py
import numpy as np
import pytest

pytest.importorskip("scipy")

from scapyter.application.analysis_runner import (
    export_aligned,
    preview_resync,
    run_resync,
)
from scapyter.application.config import ResyncConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncAlignment,
    open_for_export,
    open_project_file,
)
from scapyter.infrastructure.h5.trace_scaling import TraceScaling
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.domain.test_subsample_resync import SEARCH, WINDOW, delayed, smooth_pattern

N = 120
MAX_SHIFT = SEARCH.end - WINDOW.end


def quiet(done, total):
    pass


@pytest.fixture(scope="module")
def fractional_file(tmp_path_factory):
    """Raw int16 traces of one smooth pattern, each delayed by a fractional
    number of samples (trace 0 by none), plus a little noise."""
    rng = np.random.default_rng(11)
    delays = rng.uniform(-12, 12, N)
    delays[0] = 0
    pattern = smooth_pattern()
    volts = np.stack([delayed(pattern, d) for d in delays]) + 0.01 * rng.normal(size=(N, 400))
    codes = np.round(volts / 0.001).astype(np.int16)
    path = tmp_path_factory.mktemp("fractional") / "fractional.h5"
    writer = H5ProjectFileWriter(str(path), N, scaling=TraceScaling(gain=0.001, offset=0.0))
    plaintext = rng.integers(0, 256, (N, 16), dtype=np.uint8)
    writer.save_batch(Batch(range(N), codes, {"plaintext": plaintext}))
    return str(path), delays


def config(path, tmp_path, name="out.h5", **kwargs):
    return ResyncConfig(
        file_path=path, reference_window=WINDOW.as_tuple, max_shift=MAX_SHIFT,
        batch_size=50, output_path=str(tmp_path / name), **kwargs,
    )


def read_all(path):
    with open_project_file(path) as reader:
        return reader.get_batch(Range(0, reader.trace_count)).traces


def test_config_round_trips_and_validates():
    c = ResyncConfig(file_path="a.h5", reference_window=(1, 9), subsample=True,
                     refine_iterations=2, refine_traces=300)
    assert config_from_json(c.to_json()) == c
    # configs saved before these options existed still load
    old = c.to_dict()
    for key in ("subsample", "refine_iterations", "refine_traces"):
        old.pop(key)
    assert config_from_json(__import__("json").dumps(old)).refine_iterations == 0
    with pytest.raises(ValueError, match="refine_iterations"):
        replace(c, refine_iterations=11)
    with pytest.raises(ValueError, match="refine_traces"):
        replace(c, refine_traces=1)


def test_subsample_alignment_file(fractional_file, tmp_path):
    path, delays = fractional_file
    whole = run_resync(config(path, tmp_path, "whole.h5"), on_progress=quiet)
    fine = run_resync(config(path, tmp_path, "fine.h5", subsample=True), on_progress=quiet)
    assert np.abs(fine.shifts - delays).max() < 0.1
    assert np.abs(whole.shifts - delays).max() > 0.3

    with h5py.File(fine.output_path) as hf:
        assert hf.attrs["version"] == 2 and hf["shift"].dtype == np.float64
    with h5py.File(whole.output_path) as hf:
        assert hf.attrs["version"] == 1 and hf["shift"].dtype == np.int64

    # the aligned view interpolates; its window matches the reference closely
    aligned = read_all(fine.output_path)
    assert aligned.dtype == np.float32
    middle = aligned[:, WINDOW.start : WINDOW.end]
    residual = np.abs(middle - middle[0]).max()
    coarse = read_all(whole.output_path)[:, WINDOW.start : WINDOW.end]
    assert residual < np.abs(coarse - coarse[0]).max() / 3

    # reading any part of the view gives the same samples
    with open_project_file(fine.output_path) as reader:
        part = reader.get_batch(Range(10, 30), Range(150, 260)).traces
    np.testing.assert_allclose(part, aligned[10:30, 150:260], rtol=1e-6)


def test_subsample_copy_is_written_as_volts(fractional_file, tmp_path):
    path, _ = fractional_file
    alignment = run_resync(config(path, tmp_path, "a.resync.h5", subsample=True), on_progress=quiet)
    copy = run_resync(
        config(path, tmp_path, "copy.h5", subsample=True, output_mode="copy"), on_progress=quiet
    )
    with open_project_file(copy.output_path, as_volts=False) as reader:
        assert not reader.is_raw
    np.testing.assert_allclose(read_all(copy.output_path), read_all(alignment.output_path), atol=1e-6)

    with open_for_export(alignment.output_path) as reader:
        assert reader.as_volts
        exported = export_aligned(reader, tmp_path / "exported.h5")
    np.testing.assert_allclose(read_all(exported), read_all(copy.output_path), atol=1e-6)

    # whole-sample alignments still export raw codes
    whole = run_resync(config(path, tmp_path, "w.resync.h5"), on_progress=quiet)
    with open_for_export(whole.output_path) as reader:
        assert not reader.as_volts


def test_refined_reference_is_used_by_preview_and_run(fractional_file, tmp_path):
    path, delays = fractional_file
    c = config(path, tmp_path, subsample=True, refine_iterations=2, refine_traces=60)
    report = run_resync(c, on_progress=quiet)
    assert np.abs(report.shifts - delays).max() < 0.15
    preview = preview_resync(c, first=0, count=20)
    np.testing.assert_allclose(preview.shifts, report.shifts[:20])
    loaded, _ = ResyncAlignment.load(report.output_path)
    assert config_from_json(loaded.config_json) == c


@pytest.mark.parametrize("mode", ["alignment", "copy"])
def test_notebook_reproduces_runner(fractional_file, tmp_path, mode):
    path, _ = fractional_file
    c = config(path, tmp_path, "nb.h5", subsample=True, refine_iterations=1,
               refine_traces=40, output_mode=mode, min_score=0.5)
    namespace = execute(config_to_notebook(c), include_plots=True)
    report = run_resync(replace(c, output_path=str(tmp_path / "runner.h5")), on_progress=quiet)
    np.testing.assert_allclose(namespace["shifts"], report.shifts)
    np.testing.assert_array_equal(read_all(c.output_path), read_all(report.output_path))


def test_gui_options(fractional_file, tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path, _ = fractional_file
    app = ScapyterApp(path)
    tab = app.resync
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = WINDOW.as_tuple
    tab.max_shift.value = MAX_SHIFT
    tab.subsample.value = True
    tab.refine_iterations.value = 2
    assert not tab.refine_traces.disabled
    assert "Sub-sample" in tab.method_note.object and "Refined" in tab.method_note.object
    tab.output_path.value = str(tmp_path / "gui.resync.h5")

    c = tab.config_from_widgets()
    assert c.subsample and c.refine_iterations == 2
    tab._on_preview()
    assert re.search(r"[+-]\d+\.\d\d \(", tab.preview_note.object)  # fractional shifts shown

    tab.open_output.value = False
    asyncio.run(tab._on_run())
    assert tab.message.object.startswith("Running") or not tab.message.visible
    assert "shift" in tab.results[0].object

    fresh = ScapyterApp(path).resync
    fresh.set_config(c)
    assert fresh.config_from_widgets() == c
