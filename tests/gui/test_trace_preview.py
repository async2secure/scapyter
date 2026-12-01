import asyncio

import pytest

pytest.importorskip("panel")

from bokeh.events import SelectionGeometry

from scapyter.gui.app import ScapyterApp


def drag(preview, x0, x1):
    fig = preview.plot.object
    fig._trigger_event(
        SelectionGeometry(fig, geometry={"type": "rect", "x0": x0, "x1": x1, "y0": 0, "y1": 1}, final=True)
    )


@pytest.fixture
def app(aes_file):
    return ScapyterApp(aes_file)


@pytest.mark.parametrize("tab_name", ["tvla", "cpa", "chosen"])
def test_every_analysis_tab_has_a_selectable_preview(app, tab_name):
    tab = getattr(app, tab_name)
    preview = tab.preview
    assert preview.selector is not None
    # whole traces are shown, band covers the current (full) range
    assert preview.lines.source.data["xs"][0][0] == 0
    assert preview.selector.value == (0, 60)

    drag(preview, 18.6, 37.2)
    assert (tab.ranges.sample_start.value, tab.ranges.sample_end.value) == (19, 37)


def test_typing_sample_range_moves_band(app):
    tab = app.cpa
    tab.ranges.sample_start.value = 10
    tab.ranges.sample_end.value = 30
    assert tab.preview.selector.value == (10, 30)


def test_band_edges_update_boxes(app):
    tab = app.tvla
    tab.preview.selector.band.left = 5
    tab.preview.selector.band.right = 25
    assert (tab.ranges.sample_start.value, tab.ranges.sample_end.value) == (5, 25)


def test_stacking_and_replotting_keep_the_selection(app):
    preview = app.cpa.preview
    drag(preview, 20, 36)
    preview.mode.value = "stacked"
    assert preview.selector.value == (20, 36)
    assert preview.plot.object.yaxis.axis_label == "Trace"

    preview.first_trace.value = 100
    preview.trace_count.value = 5
    preview._on_plot()
    assert preview.selector.value == (20, 36)
    assert preview.lines.source.data["label"][0] == "trace 100"


def test_select_all_samples(app):
    tab = app.cpa
    drag(tab.preview, 20, 36)
    tab.preview.whole_button.clicks += 1
    assert (tab.ranges.sample_start.value, tab.ranges.sample_end.value) == (0, 60)
    assert tab.preview.selector.value == (0, 60)


def test_cpa_uses_the_mouse_selected_range(app):
    from tests.conftest import KEY, LEAK_SAMPLE

    tab = app.cpa
    tab.byte_locations.value = [0]
    drag(tab.preview, LEAK_SAMPLE - 2, LEAK_SAMPLE + 3)
    asyncio.run(tab._on_run())

    assert tab.report.range_parameters.sample_range.as_tuple == (LEAK_SAMPLE - 2, LEAK_SAMPLE + 3)
    assert tab.report.result_for(0).corr_matrix.shape == (256, 5)
    assert tab.report.recovered_bytes[0] == KEY[0]


def test_tabs_keep_independent_selections(app):
    drag(app.cpa.preview, 10, 20)
    drag(app.tvla.preview, 30, 50)
    assert app.cpa.ranges.sample_start.value == 10
    assert app.tvla.ranges.sample_start.value == 30


def test_new_file_resets_selection(app, tvla_file):
    drag(app.cpa.preview, 10, 20)
    app.project.load(tvla_file)
    assert app.cpa.preview.selector.value == (0, 40)
    assert (app.cpa.ranges.sample_start.value, app.cpa.ranges.sample_end.value) == (0, 40)


def test_traces_tab_has_no_selector(app):
    assert app.viewer.selector is None
    assert app.viewer.ranges is not None
