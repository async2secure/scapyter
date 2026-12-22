import numpy as np
import pytest
from bokeh.events import RangesUpdate

pytest.importorskip("bokeh")

from scapyter.gui.plotting import (
    correlation_figure,
    minmax_decimate,
    peak_correlation_figure,
    stack_offsets,
    trace_figure,
    tvla_figure,
)


def test_small_window_returns_raw_samples():
    ys = np.arange(20, dtype=float).reshape(2, 10)
    x, y = minmax_decimate(ys, 2, 7, max_points=100)
    np.testing.assert_array_equal(x, np.arange(2, 7))
    np.testing.assert_array_equal(y, ys[:, 2:7])


def test_decimation_keeps_extremes_and_limits_points():
    rng = np.random.default_rng(0)
    ys = rng.normal(size=(3, 100_000))
    ys[1, 54_321] = 50.0  # a single-sample spike must survive
    ys[2, 777] = -50.0

    x, y = minmax_decimate(ys, 0, ys.shape[1], max_points=1000)

    assert y.shape[1] <= 1000
    assert len(x) == y.shape[1]
    np.testing.assert_allclose(y.max(axis=1), ys.max(axis=1))
    np.testing.assert_allclose(y.min(axis=1), ys.min(axis=1))
    assert np.all(np.diff(x) >= 0)
    assert x[0] == 0 and x[-1] < ys.shape[1]


def test_decimation_clamps_window():
    ys = np.ones((1, 10))
    x, y = minmax_decimate(ys, -5, 50)
    assert len(x) == 10
    x, y = minmax_decimate(ys, 8, 3)
    assert y.shape == (1, 0)


def test_stack_offsets_separate_traces():
    traces = np.vstack([np.sin(np.linspace(0, 6, 50)) * a for a in (1, 1, 1, 20)])
    offsets = stack_offsets(traces)
    assert offsets[0] == 0
    assert np.all(np.diff(offsets) < 0)
    # spacing follows the typical (median) trace, not the outlier
    assert -offsets[1] == pytest.approx(np.ptp(traces[0]) * 1.2)


def test_stack_offsets_flat_traces_still_spaced():
    assert np.all(np.diff(stack_offsets(np.zeros((3, 5)))) < 0)


def test_trace_figure_overlay_and_zoom_refresh():
    rng = np.random.default_rng(1)
    traces = rng.normal(size=(5, 50_000))
    fig, lines = trace_figure(traces, range(10, 15), sample_start=1000, show_mean=True)

    data = lines.source.data
    assert len(data["xs"]) == 6  # 5 traces + mean
    assert data["label"][-1] == "mean"
    assert lines.point_count <= 6 * 2000
    assert data["xs"][0][0] == 1000

    # zoom into 300 samples -> raw resolution, absolute sample numbers
    fig._trigger_event(RangesUpdate(fig, x0=1500, x1=1800))
    xs = lines.source.data["xs"][0]
    assert xs[0] == 1500 and xs[-1] == 1800
    np.testing.assert_allclose(lines.source.data["ys"][2], traces[2, 500:801])


def test_trace_figure_stacked_labels_axis_with_trace_numbers():
    traces = np.random.default_rng(2).normal(size=(4, 100))
    fig, lines = trace_figure(traces, [7, 8, 9, 10], 0, mode="stacked")
    assert sorted(fig.yaxis.major_label_overrides.values()) == ["10", "7", "8", "9"]
    means = [np.mean(y) for y in lines.source.data["ys"]]
    assert means == sorted(means, reverse=True)  # trace 7 on top


def test_trace_figure_rejects_unknown_mode():
    with pytest.raises(ValueError):
        trace_figure(np.zeros((1, 3)), [0], 0, mode="waterfall")


def test_tvla_and_cpa_figures_build():
    tvla_figure(np.linspace(-6, 6, 300), sample_start=5, threshold=4.5)

    corr = np.random.default_rng(3).normal(0, 0.05, size=(256, 200))
    corr[0x2B, 50] = 0.9
    fig, lines = correlation_figure(corr, range(256), 0, best_key=0x2B, known_key=0x10)
    labels = lines.source.data["label"]
    assert labels[-1] == "key 0x2B"  # best guess drawn last (on top)
    assert labels[-2] == "key 0x10"
    assert lines.source.data["color"][-1] == "#d62728"

    peak_correlation_figure(np.abs(corr).max(axis=1), range(256), best_key=0x2B)


# --------------------------------------------------------------------------- #
# RangeSelector
# --------------------------------------------------------------------------- #
from bokeh.events import SelectionGeometry

from scapyter.gui.plotting import RangeSelector


def make_selector(start=20, end=40, sample_start=100):
    traces = np.random.default_rng(4).normal(size=(3, 200))
    fig, lines = trace_figure(traces, range(3), sample_start)
    selector = RangeSelector(fig, lines.renderer, start + sample_start, end + sample_start)
    calls = []
    selector.on_change(lambda s, e: calls.append((s, e)))
    return fig, lines, selector, calls


def drag(fig, x0, x1, final=True):
    fig._trigger_event(
        SelectionGeometry(fig, geometry={"type": "rect", "x0": x0, "x1": x1, "y0": 0, "y1": 1}, final=final)
    )


def test_selector_starts_at_given_range_and_is_the_active_drag():
    fig, _, selector, _ = make_selector()
    assert selector.value == (120, 140)
    assert fig.toolbar.active_drag is selector.tool
    assert selector.band.editable and selector.band.resizable == "x"


def test_drawing_a_selection_reports_rounded_clamped_range():
    fig, lines, selector, calls = make_selector()
    drag(fig, 150.4, 230.6)
    assert calls == [(150, 231)]
    assert selector.value == (150, 231)

    drag(fig, 320.0, 50.0)  # dragged right-to-left, past both ends
    assert calls[-1] == (100, 300)
    assert lines.source.selected.indices == []


def test_partial_drag_is_ignored():
    fig, _, _, calls = make_selector()
    drag(fig, 150, 160, final=False)
    assert calls == []


def test_dragging_band_edges_reports_range():
    _, _, selector, calls = make_selector()
    selector.band.left = 130.2
    selector.band.right = 175.7
    assert calls[-1] == (130, 176)


def test_set_moves_band_without_callbacks():
    _, _, selector, calls = make_selector()
    selector.set(200, 260)
    assert (selector.band.left, selector.band.right) == (200, 260)
    assert calls == []


def test_empty_selection_keeps_at_least_one_sample():
    fig, _, selector, calls = make_selector()
    drag(fig, 299.9, 299.9)
    assert calls[-1] == (299, 300)


def test_zoom_limit_and_plain_sample_numbers():
    fig, _ = trace_figure(np.zeros((1, 25_000)), [0], 24_975_000)
    assert fig.x_range.min_interval == 20
    assert fig.xaxis[0].formatter.use_scientific is False
    tiny, _ = trace_figure(np.zeros((1, 5)), [0], 0)
    assert tiny.x_range.min_interval == 5


def test_correlation_stack_figure_puts_each_byte_on_its_own_baseline():
    from scapyter.gui.plotting import correlation_stack_figure

    rng = np.random.default_rng(0)
    rows = []
    for byte, best in ((0, 5), (1, 9)):
        corr = rng.normal(scale=0.05, size=(16, 200))
        corr[best, 100] = 0.9
        rows.append(dict(byte=byte, corr_matrix=corr, key_candidates=list(range(16)),
                         best_key=best, known_key=3))
    fig, lines = correlation_stack_figure(rows, 50)
    data = lines.source.data
    # per byte: other-guess min and max, known (not best), best
    assert data["label"] == [
        "byte 0: other guesses", "byte 0: other guesses", "byte 0: known 0x03", "byte 0: best 0x05",
        "byte 1: other guesses", "byte 1: other guesses", "byte 1: known 0x03", "byte 1: best 0x09",
    ]
    ticks = fig.yaxis[0].ticker.ticks
    assert len(ticks) == 2
    top, bottom = max(ticks), min(ticks)
    assert fig.yaxis[0].major_label_overrides == {top: "0", bottom: "1"}
    best0, best1 = np.asarray(data["ys"][3]), np.asarray(data["ys"][7])
    assert best0.max() > best1.max()  # byte 0 drawn above byte 1
    assert fig.x_range.start == 50 and fig.x_range.end == 250
