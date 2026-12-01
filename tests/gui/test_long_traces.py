import numpy as np
import pytest

pytest.importorskip("panel")

from bokeh.events import RangesUpdate, SelectionGeometry

from scapyter.domain.value_object import Batch, Range
from scapyter.gui.plotting import ArraySource, envelope, minmax_decimate
from scapyter.gui.trace_source import FileTraceSource
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter


@pytest.fixture(scope="module")
def long_file(tmp_path_factory):
    """12 traces x 300k samples with a spike per trace."""
    rng = np.random.default_rng(3)
    traces = rng.normal(0, 1, size=(12, 300_000)).astype(np.float32)
    for i in range(12):
        traces[i, 1000 + 20_000 * i] = 40 + i
    path = tmp_path_factory.mktemp("long") / "long.h5"
    writer = H5ProjectFileWriter(str(path), 12)
    writer.save_batch(
        Batch(range(12), traces, {"plaintext": rng.integers(0, 256, (12, 16), dtype=np.uint8)})
    )
    return str(path), traces


@pytest.mark.parametrize("chunk", [7, 1000, 1 << 20])
def test_chunked_envelope_equals_single_pass(chunk):
    ys = np.random.default_rng(0).normal(size=(3, 50_003))
    whole = envelope(lambda a, b: ys[:, a:b], 3, 123, 49_999, 1000, chunk_samples=10**9)
    chunked = envelope(lambda a, b: ys[:, a:b], 3, 123, 49_999, 1000, chunk_samples=chunk)
    np.testing.assert_array_equal(whole[0], chunked[0])
    np.testing.assert_array_equal(whole[1], chunked[1])


def test_envelope_reads_in_bounded_chunks():
    ys = np.random.default_rng(1).normal(size=(2, 100_000))
    sizes = []

    def read(a, b):
        sizes.append(b - a)
        return ys[:, a:b]

    x, y = envelope(read, 2, 0, 100_000, 1000, chunk_samples=8_000)
    assert max(sizes) <= 8_000
    assert sum(sizes) == 100_000
    np.testing.assert_allclose(y.max(axis=1), ys.max(axis=1))
    np.testing.assert_allclose(y.min(axis=1), ys.min(axis=1))


def test_file_source_matches_in_memory_envelope(long_file):
    path, traces = long_file
    source = FileTraceSource(path, Range(2, 6), Range(0, 300_000), chunk_samples=50_000)
    x, y = source.window(0, 300_000, 2000)
    ref_x, ref_y = ArraySource(traces[2:6]).window(0, 300_000, 2000)
    np.testing.assert_array_equal(x, ref_x)
    np.testing.assert_array_equal(y, ref_y)
    assert y.shape[1] <= 2000


def test_file_source_zoom_reads_only_the_window_and_caches(long_file):
    path, traces = long_file
    source = FileTraceSource(path, Range(0, 3), Range(0, 300_000))
    source.window(0, 300_000, 2000)
    full_scan = source.reads
    x, y = source.window(41_000, 41_500, 2000)  # 500 samples: raw
    assert source.reads - full_scan == 500
    np.testing.assert_array_equal(y, traces[0:3, 41_000:41_500])
    np.testing.assert_array_equal(x, np.arange(41_000, 41_500))
    before = source.reads
    source.window(0, 300_000, 2000)  # cached
    assert source.reads == before


def test_file_source_mean_line(long_file):
    path, traces = long_file
    source = FileTraceSource(path, Range(0, 4), Range(1000, 1600), with_mean=True)
    _, y = source.window(1000, 1600, 2000)
    assert y.shape[0] == 5
    np.testing.assert_allclose(y[4], traces[0:4, 1000:1600].mean(axis=0), atol=1e-6)


def test_metadata_names_do_not_need_traces(long_file):
    path, _ = long_file
    with H5ProjectFileReader(path) as reader:
        assert reader.metadata_names == ["plaintext"]


# --------------------------------------------------------------------------- #
# Preview with long records
# --------------------------------------------------------------------------- #
@pytest.fixture
def app(long_file, monkeypatch):
    import scapyter.gui.app as app_module

    monkeypatch.setattr(app_module, "PREVIEW_IN_MEMORY_VALUES", 100_000)
    return app_module.ScapyterApp(long_file[0])


def test_preview_switches_to_file_source(app, long_file):
    preview = app.cpa.preview
    assert preview._traces is None
    assert "Long record (300,000 samples)" in preview.long_note.object
    assert isinstance(preview.lines.data, FileTraceSource)
    assert preview.lines.point_count <= 10 * 2000
    # spikes survive the envelope
    data = preview.lines.source.data
    assert max(np.max(y) for y in data["ys"]) == pytest.approx(49.0)


def test_preview_zoom_reads_detail_from_file(app, long_file):
    _, traces = long_file
    preview = app.viewer
    fig = preview.plot.object
    fig._trigger_event(RangesUpdate(fig, x0=20_900, x1=21_100))
    xs = preview.lines.source.data["xs"][1]
    assert xs[0] == 20_900 and xs[-1] == 21_100  # end inclusive
    np.testing.assert_array_equal(preview.lines.source.data["ys"][1], traces[1, 20_900:21_101])


def test_stacked_mean_and_selection_with_file_source(app):
    preview = app.tvla.preview
    preview.show_mean.value = True
    assert preview.lines.source.data["label"][-1] == "mean"
    preview.mode.value = "stacked"
    assert len(preview.lines.source.data["xs"]) == 10  # mean hidden when stacked
    assert preview.plot.object.yaxis.axis_label == "Trace"

    fig = preview.plot.object
    fig._trigger_event(
        SelectionGeometry(fig, geometry={"type": "rect", "x0": 1000, "x1": 5000, "y0": 0, "y1": 1}, final=True)
    )
    assert (app.tvla.ranges.sample_start.value, app.tvla.ranges.sample_end.value) == (1000, 5000)


def test_memory_note_mentions_smaller_batches(app, monkeypatch):
    from scapyter.application import memory

    monkeypatch.setattr(memory, "BATCH_BUDGET", 300_000 * memory.BYTES_PER_BATCH_SAMPLE * 3)
    tab = app.tvla
    tab._update_memory_note()
    assert "reading 3 trace(s) per batch" in tab.memory_note.object
