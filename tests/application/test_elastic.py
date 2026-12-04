import asyncio
from dataclasses import replace

import h5py
import numpy as np
import pytest

from scapyter.application.analysis_runner import (
    ELASTIC_ATTR,
    ELASTIC_GROUP,
    estimate_memory,
    preview_elastic,
    run_elastic,
    run_resync,
)
from scapyter.application.config import ElasticConfig, ResyncConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.resync_alignment import open_project_file
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter
from tests.application.test_notebook_export import execute
from tests.domain.test_elastic import SAMPLES, pattern, smooth_drift

N = 150
GLOBAL = 30  # every trace is also shifted by up to this many samples


def quiet(done, total):
    pass


@pytest.fixture(scope="module")
def drift_file(tmp_path_factory):
    """Each trace: the pattern, warped smoothly (up to ±10 samples) and
    shifted as a whole (up to ±30), inside a longer record, with noise."""
    rng = np.random.default_rng(8)
    total = SAMPLES + 2 * GLOBAL + 100
    t = np.arange(SAMPLES)
    offsets = rng.integers(-GLOBAL, GLOBAL + 1, N)
    offsets[0] = 0
    traces = 0.05 * rng.normal(size=(N, total))
    for k in range(N):
        drift = smooth_drift(rng, 10) if k else np.zeros(SAMPLES)
        start = 50 + GLOBAL + offsets[k]
        traces[k, start : start + SAMPLES] += np.interp(np.clip(t + drift, 0, SAMPLES - 1), t, pattern())
    path = tmp_path_factory.mktemp("drift") / "drift.h5"
    writer = H5ProjectFileWriter(str(path), N, horiz_interval=1e-9)
    plaintext = rng.integers(0, 256, (N, 16), dtype=np.uint8)
    writer.save_batch(Batch(range(N), traces.astype(np.float32), {"plaintext": plaintext}))
    return str(path), plaintext


REGION = (50 + GLOBAL, 50 + GLOBAL + SAMPLES)


def elastic(path, tmp_path, name="elastic.h5", **kwargs):
    kwargs.setdefault("sample_range", REGION)
    kwargs.setdefault("band", 15)
    return ElasticConfig(file_path=path, batch_size=40,
                         output_path=str(tmp_path / name), **kwargs)


def read_all(path):
    with open_project_file(path) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
        return batch.traces, batch.metadata


def spread(traces):
    """How much the traces disagree, away from the region's ends."""
    middle = traces[:, 40:-40]
    return float(np.mean(np.std(middle, axis=0)))


def test_config_round_trips_and_validates():
    config = ElasticConfig(file_path="/d/a.h5", sample_range=(10, 500), band=30, penalty=0.5)
    assert config_from_json(config.to_json()) == config
    assert config.resolved_output_path == "/d/a_elastic.h5"
    assert ElasticConfig(file_path="/d/a.resync.h5").resolved_output_path == "/d/a_resync_elastic.h5"
    for kwargs, message in [
        (dict(band=0), "band"), (dict(smooth=-1), "smooth"), (dict(penalty=-0.1), "penalty"),
        (dict(refine_iterations=11), "refine_iterations"), (dict(refine_traces=1), "refine_traces"),
        (dict(output_path="/d/a.h5"), "differ"),
    ]:
        with pytest.raises(ValueError, match=message):
            replace(config, **kwargs)
    with pytest.raises(ValueError, match="smaller than the region"):
        replace(config, band=490).check_fits(10, 1000)
    with pytest.raises(ValueError, match="reference_trace"):
        replace(config, reference_trace=10).check_fits(10, 1000)


def test_resync_then_elastic_aligns_the_region(drift_file, tmp_path):
    path, plaintext = drift_file
    # global shifts first, on a distinctive window
    resync = run_resync(
        ResyncConfig(file_path=path, reference_window=(REGION[0] + 150, REGION[0] + 250),
                     max_shift=GLOBAL + 12, output_path=str(tmp_path / "d.resync.h5")),
        on_progress=quiet,
    )
    aligned_view = read_all(resync.output_path)[0][:, REGION[0] : REGION[1]]

    config = elastic(resync.output_path, tmp_path)
    report = run_elastic(config, on_progress=quiet)
    traces, metadata = read_all(report.output_path)
    assert traces.shape == (N, SAMPLES) and traces.dtype == np.float32
    np.testing.assert_array_equal(metadata["plaintext"], plaintext)
    assert spread(traces) < spread(aligned_view) / 3
    assert report.at_band < N // 20 and report.deviation.mean() > 1

    with h5py.File(report.output_path) as hf:
        assert config_from_json(hf.attrs[ELASTIC_ATTR]) == config
        np.testing.assert_allclose(hf[ELASTIC_GROUP]["deviation"][()], report.deviation)
        assert hf[ELASTIC_GROUP]["reference"].shape == (SAMPLES,)
    with open_project_file(report.output_path) as reader:
        assert reader.horiz_interval == pytest.approx(1e-9)


def test_band_too_small_for_global_shifts_is_reported(drift_file, tmp_path):
    path, _ = drift_file
    report = run_elastic(elastic(path, tmp_path, band=5, refine_iterations=0), on_progress=quiet)
    assert report.at_band > N // 2


def test_preview_writes_nothing_and_cancel_leaves_no_output(drift_file, tmp_path):
    path, _ = drift_file
    config = elastic(path, tmp_path)
    preview = preview_elastic(config, first=3, count=12)
    assert preview.indices == list(range(3, 15))
    assert preview.before.shape == preview.after.warped.shape == (12, SAMPLES)
    assert preview.sample_start == REGION[0]

    def cancel(done, total):
        if done / total > 0.5:
            raise AnalysisCancelled()

    with pytest.raises(AnalysisCancelled):
        run_elastic(config, on_progress=cancel)
    assert list(tmp_path.iterdir()) == []


def test_notebook_reproduces_runner(drift_file, tmp_path):
    path, _ = drift_file
    config = elastic(path, tmp_path, "nb.h5", trace_range=(0, 90), refine_traces=50)
    assert estimate_memory(config, N, 1000).total > 0
    namespace = execute(config_to_notebook(config), include_plots=True)
    report = run_elastic(replace(config, output_path=str(tmp_path / "runner.h5")), on_progress=quiet)
    np.testing.assert_array_equal(read_all(config.output_path)[0], read_all(report.output_path)[0])
    np.testing.assert_allclose(namespace["deviation"], report.deviation)


def test_gui_tab(drift_file, tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path, _ = drift_file
    app = ScapyterApp(path)
    app.__panel__()
    tab = app.elastic
    assert tab.output_path.value.endswith("drift_elastic.h5")
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = REGION
    tab.band.value = 5
    tab._on_preview()
    assert "reached the ±5 limit" in tab.preview_note.object
    assert len(tab.preview_plots) == 2

    tab.band.value = 40
    tab.refine_iterations.value = 0
    assert tab.refine_traces.disabled
    tab.output_path.value = str(tmp_path / "gui.h5")
    config = tab.config_from_widgets()
    asyncio.run(tab._on_run())
    assert "elastically aligned traces" in tab.results[0].object, tab.message.object
    assert app.state.file_path == str(tmp_path / "gui.h5")

    fresh = ScapyterApp(path).elastic
    fresh.set_config(config)
    assert fresh.config_from_widgets() == config
