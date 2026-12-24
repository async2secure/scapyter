import asyncio
import shutil
from dataclasses import replace

import numpy as np
import pytest

from scapyter.application.analysis_runner import (
    alignment_check_config,
    check_alignment,
    estimate_jitter,
    run_resync,
)
from scapyter.application.config import ResyncConfig
from scapyter.domain.value_object import Batch
from scapyter.infrastructure.h5.resync_alignment import ResyncAlignment
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.conftest import JITTER_WINDOW, make_jittered_traces


@pytest.fixture
def jitter_copy(jitter_file, tmp_path):
    path, shifts = jitter_file
    return str(shutil.copy(path, tmp_path / "jitter.h5")), shifts


def config_for(path, **kwargs):
    kwargs.setdefault("max_shift", 20)
    return ResyncConfig(file_path=path, reference_window=JITTER_WINDOW, **kwargs)


def write(path, traces, metadata):
    writer = H5ProjectFileWriter(str(path), len(traces))
    writer.save_batch(Batch(range(len(traces)), traces.astype(np.float32), metadata))
    return str(path)


def test_jittered_traces_are_not_in_sync(jitter_copy):
    path, shifts = jitter_copy
    check = check_alignment(config_for(path), max_traces=300)
    assert check.trace_range.count == 300
    assert check.verdict == "not in sync"
    assert check.in_line_fraction < 0.2
    assert not check.weak_matches
    # the measured shifts are the true ones (trace 0, the reference, has none)
    np.testing.assert_allclose(check.shifts, shifts[:300], atol=0.25)
    assert check.spread == pytest.approx(np.std(shifts[:300]), abs=0.2)
    assert check.jitter > 1


def test_aligned_view_is_in_sync(jitter_copy, tmp_path):
    path, _ = jitter_copy
    report = run_resync(config_for(path, refine_iterations=1, refine_traces=100))
    config = alignment_check_config(report.output_path)
    assert config.file_path == report.output_path
    assert config.reference_window.as_tuple == JITTER_WINDOW and config.max_shift == 20

    check = check_alignment(config)
    assert check.trace_range.count == 400
    assert check.verdict == "in sync"
    assert check.in_line_fraction == 1.0
    assert abs(check.median_shift) < 0.5 and check.spread < 0.3
    assert check.median_score > 0.9
    assert check.jitter < 0.3


def test_mostly_in_sync_when_a_few_traces_are_out(tmp_path):
    traces, metadata, _ = make_jittered_traces(n=200, max_jitter=0)
    late = np.arange(0, 200, 10)  # 10% of the traces arrive 6 samples late
    traces[late] = np.roll(traces[late], 6, axis=1)
    check = check_alignment(config_for(write(tmp_path / "t.h5", traces, metadata)))
    assert check.verdict == "mostly in sync"
    assert check.in_line_fraction == pytest.approx(0.9)
    np.testing.assert_allclose(check.residual[late], 6, atol=0.25)


def test_jitter_estimate_needs_no_reference():
    """Sub-sample jitter of a smooth, clock-like pattern is measured from the
    spread across traces alone."""
    rng = np.random.default_rng(0)
    t = np.arange(600)
    heights = rng.uniform(0.5, 2, 70)

    def pattern(x):
        return sum(h * np.exp(-0.5 * ((x - 10 * k) / 1.5) ** 2) for k, h in enumerate(heights))

    for sigma in (0.0, 0.3, 0.8):
        shifts = rng.normal(0, sigma, 800)
        traces = np.stack([pattern(t - s) for s in shifts]) + rng.normal(0, 0.2, (800, 600))
        jitter = estimate_jitter(traces.sum(0), (traces**2).sum(0), len(traces))
        assert jitter == pytest.approx(shifts.std(), abs=0.05 + 0.15 * sigma)


def test_check_validates_its_input(jitter_copy, tmp_path):
    path, _ = jitter_copy
    with pytest.raises(ValueError, match="at least 2"):
        check_alignment(config_for(path), max_traces=1)
    with pytest.raises(ValueError, match="at least 2"):
        check_alignment(config_for(path, trace_range=(5, 6)))

    # an alignment file that doesn't record its settings
    report = run_resync(config_for(path))
    alignment, source = ResyncAlignment.load(report.output_path)
    bare = tmp_path / "bare.resync.h5"
    replace(alignment, config_json="").save(bare, source)
    with pytest.raises(ValueError, match="does not record"):
        alignment_check_config(bare)


def test_gui_check_on_raw_then_aligned_file(jitter_copy, tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path, _ = jitter_copy
    app = ScapyterApp(path)
    app.__panel__()
    tab = app.resync
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = JITTER_WINDOW
    tab.max_shift.value = 20
    tab.check_traces.value = 200

    asyncio.run(tab._on_check())
    assert tab.last_check is not None, tab.message.object
    assert tab.last_check.trace_range.count == 200
    assert "Not in sync" in tab.check_result[0].object
    assert tab.check_result[0].alert_type == "danger"

    tab.open_output.value = True
    asyncio.run(tab._on_run())
    assert app.state.is_aligned
    assert len(tab.check_result) == 0  # cleared with the new file

    asyncio.run(tab._on_check())
    assert tab.last_check.verdict == "in sync", tab.message.object
    assert "In sync" in tab.check_result[0].object
    assert tab.check_result[0].alert_type == "success"


def test_runner_up_summary_on_a_repeating_window(tmp_path):
    from scapyter.application.analysis_runner import preview_resync

    rng = np.random.default_rng(2)
    period = 10
    cycle = rng.normal(0, 1, period)
    traces = np.tile(cycle, (60, 30)) + rng.normal(0, 0.05, (60, 300))
    path = write(tmp_path / "periodic.h5", traces, {"plaintext": np.zeros((60, 16), np.uint8)})
    config = ResyncConfig(file_path=path, reference_window=(100, 160), max_shift=25)

    check = check_alignment(config, max_traces=60)
    assert check.ambiguous_count == 60
    assert check.runner_up_distance % period == 0

    report = run_resync(replace(config, output_path=str(tmp_path / "p.resync.h5")))
    assert report.ambiguous_count == 60 and report.runner_up_distance % period == 0
    assert preview_resync(config, 0, 5).ambiguous.all()


def test_runner_up_summary_on_jittered_traces(jitter_copy):
    path, _ = jitter_copy
    check = check_alignment(config_for(path), max_traces=200)
    assert check.ambiguous_count == 0 and check.runner_up_distance is None
