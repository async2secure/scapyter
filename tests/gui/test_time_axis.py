import h5py
import numpy as np
import pytest

from scapyter.gui.time_axis import TimeAxis, division, format_time, parse_time


@pytest.mark.parametrize(
    "text, seconds",
    [
        ("-98ms", -0.098),
        ("-98 ms", -0.098),
        ("-2.5 us", -2.5e-6),
        ("-2.5µs", -2.5e-6),
        ("10 ns", 1e-8),
        ("-0.098", -0.098),
        ("1e-3", 1e-3),
        ("0", 0.0),
    ],
)
def test_parse_time(text, seconds):
    assert parse_time(text) == pytest.approx(seconds)


def test_parse_time_empty_and_invalid():
    assert parse_time("") is None
    assert parse_time("   ") is None
    with pytest.raises(ValueError):
        parse_time("soon")
    with pytest.raises(ValueError):
        parse_time("5 min")


@pytest.mark.parametrize(
    "seconds, step, text",
    [
        (-0.098, None, "-98 ms"),
        (2e-3, 1e-2, "2 ms"),
        (-0.097998, 2e-6, "-97.998 ms"),
        (2.5e-6, None, "2.5 µs"),
        (0.0, None, "0 s"),
        (-1e-18, 1e-3, "0 ms"),
    ],
)
def test_format_time(seconds, step, text):
    assert format_time(seconds, step) == text


@pytest.mark.parametrize(
    "span, step",
    [(0.1, 0.01), (0.15, 0.02), (0.3, 0.05), (1e-6, 1e-7), (0.011, 0.002), (0.0, 0.0)],
)
def test_division_is_1_2_5(span, step):
    assert division(span) == pytest.approx(step)


def test_time_axis_maps_samples_to_scope_time():
    axis = TimeAxis(interval=1e-6, origin=-0.098, from_trigger=True)
    assert axis.time(0) == pytest.approx(-0.098)
    assert axis.time(10_000) == pytest.approx(-0.088)
    assert axis.trigger_sample == pytest.approx(98_000)
    assert axis.sample(0.002) == pytest.approx(100_000)
    assert "1 MS/s" in axis.describe() and "-98 ms" in axis.describe()


def test_time_axis_from_file():
    assert TimeAxis.from_file(None, -0.1) is None
    axis = TimeAxis.from_file(2e-9, None)
    assert axis.origin == 0 and not axis.from_trigger and axis.trigger_sample is None
    assert TimeAxis.from_file(2e-9, -1e-6).from_trigger
    with pytest.raises(ValueError):
        TimeAxis(interval=0)


# -- plots ------------------------------------------------------------- #
def test_trace_figure_in_time():
    pytest.importorskip("bokeh")
    from bokeh.models import CustomJSTicker, CustomJSTickFormatter, Span

    from scapyter.gui.plotting import trace_figure

    axis = TimeAxis(interval=1e-6, origin=-0.098, from_trigger=True)
    fig, _ = trace_figure(np.zeros((2, 100_000)), [0, 1], time_axis=axis)
    x_axis = fig.xaxis[0]
    assert isinstance(x_axis.ticker, CustomJSTicker)
    assert isinstance(x_axis.formatter, CustomJSTickFormatter)
    assert x_axis.ticker.args["origin"] == pytest.approx(-0.098)
    # 100,000 samples at 1 MS/s = 100 ms on the screen -> 10 ms/div
    assert x_axis.axis_label == "Time from trigger · 10 ms/div"
    spans = [r for r in fig.center if isinstance(r, Span) and r.dimension == "height"]
    assert [s.location for s in spans] == [pytest.approx(98_000)]
    hover = [t for t in fig.tools if t.__class__.__name__ == "HoverTool"][0]
    assert ("time", "$x{custom}") in hover.tooltips


def test_trace_figure_without_time_keeps_samples():
    pytest.importorskip("bokeh")
    from bokeh.models import CustomJSTicker

    from scapyter.gui.plotting import trace_figure

    fig, _ = trace_figure(np.zeros((2, 100)), [0, 1])
    assert fig.xaxis[0].axis_label == "Sample"
    assert not isinstance(fig.xaxis[0].ticker, CustomJSTicker)


def test_trigger_outside_record_is_not_drawn():
    pytest.importorskip("bokeh")
    from bokeh.models import Span

    from scapyter.gui.plotting import tvla_figure

    axis = TimeAxis(interval=1e-6, origin=0.5, from_trigger=True)
    fig, _ = tvla_figure(np.zeros(100), 0, 4.5, time_axis=axis)
    assert not [r for r in fig.center if isinstance(r, Span) and r.dimension == "height"]
    assert fig.xaxis[0].axis_label.startswith("Time from trigger")


# -- GUI ---------------------------------------------------------------- #
def _write(path, horiz_interval=None, **attrs):
    from scapyter.domain.value_object import Batch
    from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter

    writer = H5ProjectFileWriter(str(path), 4, horiz_interval=horiz_interval)
    writer.save_batch(
        Batch(None, np.zeros((4, 1000), np.float32), {"plaintext": np.zeros((4, 16), np.uint8)})
    )
    with h5py.File(path, "a") as hf:
        hf.attrs.update(attrs)
    return str(path)


def test_app_reads_trace_collector_timing(tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path = _write(tmp_path / "t.h5", 1e-6, trigger_offset_s=-0.098e-3 * 10)
    app = ScapyterApp(path)
    assert app.state.time_axis() == TimeAxis(1e-6, -0.98e-3, from_trigger=True)
    assert app.project.sample_rate.value == 1.0
    assert app.project.first_sample.value == "-980 µs"
    assert not app.project.save_timing.visible
    assert app.viewer.plot.object.xaxis[0].axis_label.startswith("Time from trigger")


def test_entered_timing_relabels_plots_and_can_be_saved(tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp
    from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader

    path = _write(tmp_path / "t.h5")
    app = ScapyterApp(path)
    assert app.state.time_axis() is None
    assert app.viewer.plot.object.xaxis[0].axis_label == "Sample"
    assert "enter the sample rate" in app.project.timing_note.object

    app.project.sample_rate.value = 10.0  # MS/s
    app.project.first_sample.value = "-50 us"
    axis = app.state.time_axis()
    assert axis.interval == pytest.approx(1e-7) and axis.from_trigger
    assert axis.origin == pytest.approx(-5e-5)
    assert app.viewer.plot.object.xaxis[0].axis_label == "Time from trigger · 10 µs/div"
    assert app.frequency.sample_rate.value == 10.0
    assert app.project.save_timing.visible and app.state.timing_edited

    app.project._on_save_timing()
    assert not app.project.error.visible
    assert not app.project.save_timing.visible
    with H5ProjectFileReader(path) as reader:
        assert reader.horiz_interval == pytest.approx(1e-7)
        assert reader.time_origin == pytest.approx(-5e-5)


def test_bad_timing_shows_error_and_revert_restores_file_values(tmp_path):
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    path = _write(tmp_path / "t.h5", 2e-9)
    app = ScapyterApp(path)
    app.project.first_sample.value = "yesterday"
    assert app.project.error.visible
    assert app.state.time_origin is None

    app.project.first_sample.value = "-1 us"
    assert not app.project.error.visible and app.state.time_origin == pytest.approx(-1e-6)
    app.project._on_revert_timing()
    assert app.state.time_origin is None and app.project.first_sample.value == ""
    assert app.project.sample_rate.value == 500.0
