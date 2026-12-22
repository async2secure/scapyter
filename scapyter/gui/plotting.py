"""Bokeh figures for the GUI.

Traces can have hundreds of thousands of samples, too many to send to the
browser for every line. ``ZoomableLines`` keeps the full-resolution data in
Python and sends a min/max envelope of the visible window, recomputing it
whenever the user zooms or pans (when served by Panel/Bokeh server). Once the
visible window is small enough, the raw samples are shown.
"""

from collections.abc import Sequence

import numpy as np
from bokeh.events import RangesUpdate, SelectionGeometry
from bokeh.models import (
    BasicTickFormatter,
    BoxAnnotation,
    BoxSelectTool,
    ColorBar,
    ColumnDataSource,
    CustomJS,
    CustomJSHover,
    CustomJSTicker,
    CustomJSTickFormatter,
    HoverTool,
    LinearAxis,
    LinearColorMapper,
    Range1d,
    Span,
)
from bokeh.palettes import Category10_10, Viridis256
from bokeh.plotting import figure

from scapyter.gui.time_axis import DIVISIONS, TimeAxis, division, format_time

DEFAULT_MAX_POINTS = 2000
MIN_VISIBLE_SAMPLES = 20  # zoom limit: never narrower than this many samples
TOOLS = "xpan,xwheel_zoom,box_zoom,wheel_zoom,pan,reset,save"


# ---------------------------------------------------------------------- #
# Envelopes (min/max decimation) with bounded memory
# ---------------------------------------------------------------------- #
CHUNK_SAMPLES = 1 << 20  # samples per line processed at once


def envelope(
    read,
    n_lines: int,
    start: int,
    end: int,
    max_points: int = DEFAULT_MAX_POINTS,
    chunk_samples: int = CHUNK_SAMPLES,
) -> tuple[np.ndarray, np.ndarray]:
    """Min/max envelope of samples [start, end) with at most ``max_points``
    per line.

    ``read(a, b)`` returns the (n_lines, b - a) block of samples a..b. It is
    called on chunks of about ``chunk_samples`` samples, so memory stays
    bounded however long the lines are. Returns (x, y): x are sample
    positions in the same coordinates as start/end, y has shape
    (n_lines, len(x)). Each bucket contributes its min and max, so narrow
    peaks stay visible when zoomed out.
    """
    count = end - start
    if count <= 0:
        return np.empty(0), np.empty((n_lines, 0))
    if count <= max_points:
        return np.arange(start, end), np.asarray(read(start, end))

    bucket_size = int(np.ceil(count / max(1, max_points // 2)))
    buckets = int(np.ceil(count / bucket_size))
    per_chunk = max(1, chunk_samples // bucket_size)

    y = None
    for b0 in range(0, buckets, per_chunk):
        b1 = min(buckets, b0 + per_chunk)
        s0 = start + b0 * bucket_size
        s1 = min(end, start + b1 * bucket_size)
        block = np.asarray(read(s0, s1))
        if y is None:
            y = np.empty((n_lines, buckets * 2), dtype=block.dtype)
        full = (s1 - s0) // bucket_size
        if full:
            blocks = block[:, : full * bucket_size].reshape(n_lines, full, bucket_size)
            y[:, 2 * b0 : 2 * (b0 + full) : 2] = blocks.min(axis=2)
            y[:, 2 * b0 + 1 : 2 * (b0 + full) : 2] = blocks.max(axis=2)
        if b0 + full < b1:  # last, partial bucket
            tail = block[:, full * bucket_size :]
            y[:, 2 * (b0 + full)] = tail.min(axis=1)
            y[:, 2 * (b0 + full) + 1] = tail.max(axis=1)

    bucket_starts = start + np.arange(buckets) * bucket_size
    x = np.empty(buckets * 2, dtype=np.float64)
    x[0::2] = bucket_starts
    x[1::2] = np.minimum(bucket_starts + bucket_size / 2, end - 1)
    return x, y


def minmax_decimate(
    ys: np.ndarray,
    start: int,
    end: int,
    max_points: int = DEFAULT_MAX_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Envelope of the in-memory array ``ys[:, start:end]`` (x relative to column 0)."""
    ys = np.atleast_2d(ys)
    start = max(0, int(start))
    end = min(ys.shape[1], int(end))
    return envelope(lambda a, b: ys[:, a:b], ys.shape[0], start, end, max_points)


class ArraySource:
    """Lines held in memory, positioned at sample ``x0``."""

    def __init__(self, ys: np.ndarray, x0: int = 0):
        self.ys = np.atleast_2d(ys)
        self.x_start = int(x0)
        self.x_end = self.x_start + self.ys.shape[1]

    @property
    def n_lines(self) -> int:
        return self.ys.shape[0]

    def window(self, start: int, end: int, max_points: int) -> tuple[np.ndarray, np.ndarray]:
        x, y = minmax_decimate(self.ys, start - self.x_start, end - self.x_start, max_points)
        return x + self.x_start, y


def stack_offsets(traces: np.ndarray, spacing: float = 1.2) -> np.ndarray:
    """Vertical offsets that stack traces without overlapping.

    Uses the median peak-to-peak amplitude so one outlier trace does not
    squash the rest. Trace 0 ends up at the top. An envelope of the traces
    works as well as the traces themselves (it keeps the extremes).
    """
    traces = np.atleast_2d(traces)
    ptp = np.ptp(traces, axis=1)
    step = float(np.median(ptp)) * spacing
    if not np.isfinite(step) or step == 0:
        step = 1.0
    return -np.arange(len(traces)) * step


def _padded_range(values: np.ndarray, fraction: float = 0.05) -> tuple[float, float]:
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * fraction
    return lo - pad, hi + pad


# ---------------------------------------------------------------------- #
# Zoom-aware multi-line renderer
# ---------------------------------------------------------------------- #
class ZoomableLines:
    """Draws many lines on a figure, re-decimating on zoom/pan.

    ``data`` is an array of lines (with ``x0`` its first sample) or any
    source with ``n_lines``, ``x_start``, ``x_end`` and
    ``window(start, end, max_points) -> (x, y)``, e.g. a file-backed source
    for records too long to hold in memory. ``transform(y)`` adjusts each
    window before drawing (used to stack traces).
    """

    def __init__(
        self,
        fig,
        data,
        x0: int = 0,
        *,
        colors: Sequence[str] | str = "#1f77b4",
        alphas: Sequence[float] | float = 1.0,
        widths: Sequence[float] | float = 1.0,
        labels: Sequence[str] | None = None,
        max_points: int = DEFAULT_MAX_POINTS,
        transform=None,
    ):
        self.data = data if hasattr(data, "window") else ArraySource(data, x0)
        self.max_points = max_points
        self.transform = transform
        n = self.data.n_lines

        def per_line(value):
            if isinstance(value, (str, int, float)):
                return [value] * n
            if len(value) != n:
                raise ValueError(f"expected {n} values, got {len(value)}")
            return list(value)

        self._style = {
            "color": per_line(colors),
            "alpha": per_line(alphas),
            "width": per_line(widths),
            "label": per_line(labels) if labels is not None else [str(i) for i in range(n)],
        }
        self.source = ColumnDataSource(self._window_data(self.data.x_start, self.data.x_end))
        self.renderer = fig.multi_line(
            "xs",
            "ys",
            source=self.source,
            line_color="color",
            line_alpha="alpha",
            line_width="width",
        )
        # One event per zoom/pan/reset (not one per range end), so a
        # file-backed source reads the file once per interaction.
        fig.on_event(RangesUpdate, lambda event: self.refresh(event.x0, event.x1))

    def _window_data(self, x_start: float, x_end: float) -> dict:
        start = max(self.data.x_start, int(np.floor(x_start)))
        end = min(self.data.x_end, int(np.ceil(x_end)) + 1)
        x, y = self.data.window(start, end, self.max_points)
        if self.transform is not None:
            y = self.transform(y)
        return {"xs": [x] * len(y), "ys": list(y), **self._style}

    def refresh(self, x_start: float | None, x_end: float | None) -> None:
        """Show the window [x_start, x_end) given in absolute sample numbers."""
        if x_start is None or x_end is None:
            return
        self.source.data = self._window_data(x_start, x_end)

    @property
    def point_count(self) -> int:
        return sum(len(v) for v in self.source.data["xs"])


# ---------------------------------------------------------------------- #
# Time axis: x stays in samples, ticks and labels are oscilloscope time
# ---------------------------------------------------------------------- #
# Shared JS helpers. Times are seconds; ``dt`` is the sample period and
# ``origin`` the time of sample 0. They mirror scapyter.gui.time_axis.
_TIME_JS = """
const UNITS = [[1, "s"], [1e-3, "ms"], [1e-6, "µs"], [1e-9, "ns"], [1e-12, "ps"]];
function division(span) {
  span = Math.abs(span);
  if (!(span > 0) || !isFinite(span)) return 0;
  const raw = span / divisions;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 5, 10]) {
    if (raw <= m * mag * (1 + 1e-9)) return m * mag;
  }
  return 10 * mag;
}
function unit(seconds) {
  seconds = Math.abs(seconds);
  for (const u of UNITS) {
    if (seconds >= u[0] * (1 - 1e-9)) return u;
  }
  return UNITS[UNITS.length - 1];
}
function fmt(seconds, step, scale_from) {
  const u = unit(scale_from === undefined ? (seconds || step) : scale_from);
  let text;
  if (step) {
    const decimals = Math.max(0, Math.ceil(-Math.log10(step / u[0]) - 1e-9));
    text = (seconds / u[0]).toFixed(decimals);
  } else {
    text = String(Number((seconds / u[0]).toPrecision(6)));
  }
  if (Number(text) === 0) text = text.replace("-", "");
  return text + " " + u[1];
}
"""

# One tick per division, counted from the first sample (sample 0 of the file)
_TICKS_JS = _TIME_JS + """
const lo = Math.min(cb_data.start, cb_data.end), hi = Math.max(cb_data.start, cb_data.end);
const step = division((hi - lo) * dt);
if (!step) return [];
const ticks = [];
const k0 = Math.ceil(lo * dt / step - 1e-6), k1 = Math.floor(hi * dt / step + 1e-6);
for (let k = k0; k <= k1 && ticks.length < 1000; k++) ticks.push(k * step / dt);
return ticks;
"""

_MINOR_TICKS_JS = """
const major = cb_data.major_ticks;
if (major.length < 2) return [];
const sub = (major[1] - major[0]) / 5;
const lo = Math.min(cb_data.start, cb_data.end), hi = Math.max(cb_data.start, cb_data.end);
const ticks = [];
const k0 = Math.ceil((lo - major[0]) / sub - 1e-6), k1 = Math.floor((hi - major[0]) / sub + 1e-6);
for (let k = k0; k <= k1 && ticks.length < 5000; k++) ticks.push(major[0] + k * sub);
return ticks;
"""

_TICK_LABEL_JS = _TIME_JS + """
const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) * dt : 0;
let largest = 0;
for (const t of ticks) largest = Math.max(largest, Math.abs(origin + t * dt));
return fmt(origin + tick * dt, step, largest || step);
"""

_AXIS_LABEL_JS = _TIME_JS + """
const step = division((range.end - range.start) * dt);
axis.axis_label = step ? label + " · " + fmt(step) + "/div" : label;
"""

_HOVER_JS = _TIME_JS + """
return fmt(origin + value * dt);
"""


def time_axis_label(time_axis: TimeAxis, x0: float, x1: float) -> str:
    step = division((x1 - x0) * time_axis.interval)
    return f"{time_axis.label} · {format_time(step)}/div" if step else time_axis.label


def time_hover(time_axis: TimeAxis) -> CustomJSHover:
    """Formatter for ``$x`` in a tooltip: the hovered sample as time."""
    return CustomJSHover(
        code=_HOVER_JS,
        args=dict(dt=time_axis.interval, origin=time_axis.origin, divisions=DIVISIONS),
    )


def apply_time_axis(fig, time_axis: TimeAxis | None) -> None:
    """Label the x axis (sample numbers) in time, like an oscilloscope.

    Ticks are one division apart (a 1-2-5 time/div for about ten divisions
    across the visible window) counted from the first sample, so a record
    starting 98 ms before the trigger reads -98 ms, -88 ms, … at 10 ms/div.
    The axis label shows the current time/div. A dashed line marks the
    trigger when the file says where it is.
    """
    if time_axis is None:
        return
    args = dict(dt=time_axis.interval, origin=time_axis.origin, divisions=DIVISIONS)
    axis = fig.xaxis[0]
    axis.ticker = CustomJSTicker(major_code=_TICKS_JS, minor_code=_MINOR_TICKS_JS, args=args)
    axis.formatter = CustomJSTickFormatter(code=_TICK_LABEL_JS, args=args)
    x_range = fig.x_range
    axis.axis_label = time_axis_label(time_axis, x_range.start, x_range.end)
    relabel = CustomJS(
        code=_AXIS_LABEL_JS,
        args=dict(args, axis=axis, range=x_range, label=time_axis.label),
    )
    x_range.js_on_change("start", relabel)
    x_range.js_on_change("end", relabel)

    trigger = time_axis.trigger_sample
    bounds = x_range.bounds or (x_range.start, x_range.end)
    if trigger is not None and min(bounds) <= trigger <= max(bounds):
        fig.add_layout(
            Span(
                location=trigger,
                dimension="height",
                line_color="#555555",
                line_dash="dashed",
                line_alpha=0.7,
            )
        )


def _base_figure(
    title: str,
    x0: int,
    x1: int,
    y_range,
    y_label: str,
    height: int,
    time_axis: TimeAxis | None = None,
):
    fig = figure(
        title=title,
        height=height,
        sizing_mode="stretch_width",
        tools=TOOLS,
        active_scroll="xwheel_zoom",
        active_drag="box_zoom",
        x_range=Range1d(
            x0, x1, bounds=(x0, x1), min_interval=min(MIN_VISIBLE_SAMPLES, max(x1 - x0, 1))
        ),
        y_range=Range1d(*y_range),
        x_axis_label="Sample",
        y_axis_label=y_label,
        output_backend="webgl",
    )
    fig.toolbar.logo = None
    # sample numbers as plain integers (25,000,000 rather than 2.5e+7)
    fig.xaxis.formatter = BasicTickFormatter(use_scientific=False)
    apply_time_axis(fig, time_axis)
    return fig


# ---------------------------------------------------------------------- #
# Figures
# ---------------------------------------------------------------------- #
def trace_figure(
    traces,
    trace_indices: Sequence[int],
    sample_start: int = 0,
    *,
    mode: str = "overlay",
    show_mean: bool = False,
    y_label: str = "Amplitude",
    height: int = 500,
    time_axis: TimeAxis | None = None,
):
    """Overlay or stack traces to inspect noise and misalignment.

    ``traces`` is an array (n_traces, samples) starting at ``sample_start``,
    or a source (see ZoomableLines) whose lines are the traces, plus a mean
    line last when ``source.has_mean`` is true (file sources compute it
    while reading).

    mode="overlay": all traces on one axis (misalignment shows as smearing).
    mode="stacked": each trace on its own baseline, trace 0 at the top, so
    shifts between neighbouring traces are easy to follow.
    """
    if mode not in ("overlay", "stacked"):
        raise ValueError("mode must be 'overlay' or 'stacked'")

    if hasattr(traces, "window"):
        source = traces
        has_mean = getattr(source, "has_mean", False)
    else:
        array = np.atleast_2d(np.asarray(traces))
        has_mean = show_mean and mode == "overlay"
        if has_mean:
            array = np.vstack([array, array.mean(axis=0, dtype=np.float64).astype(array.dtype)])
        source = ArraySource(array, sample_start)
    n_traces = source.n_lines - (1 if has_mean else 0)

    # Overview of the whole record: y range, stacking offsets and baselines
    _, overview = source.window(source.x_start, source.x_end, DEFAULT_MAX_POINTS)
    overview = np.asarray(overview, dtype=np.float64)

    labels = [f"trace {i}" for i in trace_indices][:n_traces]
    colors = [Category10_10[i % 10] for i in range(n_traces)]
    transform = None
    if mode == "stacked":
        trace_view = overview[:n_traces]
        offsets = stack_offsets(trace_view)
        shift = offsets - np.median(trace_view, axis=1)

        def transform(y, shift=shift):
            return np.asarray(y[: len(shift)], dtype=np.float64) + shift[:, None]

        y_range = _padded_range(trace_view + shift[:, None])
        alphas, widths = 1.0, 1.0
        line_colors, line_labels = colors, labels
    else:
        y_range = _padded_range(overview)
        alphas = [0.6] * n_traces
        widths = [1.0] * n_traces
        line_colors, line_labels = colors, labels
        if has_mean:
            line_colors = colors + ["black"]
            line_labels = labels + ["mean"]
            alphas = alphas + [1.0]
            widths = widths + [2.0]

    if mode == "stacked" and has_mean:
        # the mean line is not drawn when stacked; hide it from the renderer
        source = _FirstLines(source, n_traces)

    title = f"{n_traces} traces ({mode})"
    fig = _base_figure(
        title, source.x_start, source.x_end, y_range, y_label, height, time_axis
    )

    lines = ZoomableLines(
        fig,
        source,
        colors=line_colors,
        alphas=alphas,
        widths=widths,
        labels=line_labels,
        transform=transform,
    )
    tooltips = [("", "@label"), ("sample", "$x{0}")]
    formatters = {}
    if time_axis is not None:
        tooltips.append(("time", "$x{custom}"))
        formatters["$x"] = time_hover(time_axis)
    fig.add_tools(
        HoverTool(
            renderers=[lines.renderer],
            tooltips=tooltips,
            formatters=formatters,
            line_policy="nearest",
        )
    )

    if mode == "stacked":
        fig.yaxis.ticker = sorted(offsets.tolist())
        fig.yaxis.major_label_overrides = {
            float(o): str(i) for o, i in zip(offsets, trace_indices)
        }
        fig.yaxis.axis_label = "Trace"

    return fig, lines


class _FirstLines:
    """View of the first ``n`` lines of a source."""

    def __init__(self, source, n: int):
        self._source, self.n_lines = source, n
        self.x_start, self.x_end = source.x_start, source.x_end

    def window(self, start, end, max_points):
        x, y = self._source.window(start, end, max_points)
        return x, y[: self.n_lines]


def tvla_figure(
    t_scores: np.ndarray,
    sample_start: int,
    threshold: float,
    height: int = 400,
    time_axis: TimeAxis | None = None,
):
    t_scores = np.asarray(t_scores, dtype=np.float64)
    lo, hi = _padded_range(np.concatenate([t_scores, [threshold, -threshold]]))
    fig = _base_figure(
        "Welch's t-test (fixed vs random)",
        sample_start,
        sample_start + len(t_scores),
        (lo, hi),
        "t-score",
        height,
        time_axis,
    )
    lines = ZoomableLines(fig, t_scores, sample_start, colors="#1f77b4", labels=["t"])
    for level in (threshold, -threshold):
        fig.add_layout(
            Span(location=level, dimension="width", line_color="red", line_dash="dashed")
        )
    fig.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.3))
    return fig, lines


def tvla_progression_figure(
    trace_counts: Sequence[int],
    max_t_scores: Sequence[float],
    threshold: float,
    height: int = 300,
):
    """Maximum |t| over all samples vs number of traces."""
    source = ColumnDataSource(
        {
            "traces": np.asarray(trace_counts, dtype=np.int64),
            "max_t": np.asarray(max_t_scores, dtype=np.float64),
        }
    )
    top = max(threshold, *source.data["max_t"])
    fig = figure(
        title="TVLA progression",
        height=height,
        sizing_mode="stretch_width",
        tools=TOOLS,
        active_scroll="xwheel_zoom",
        y_range=Range1d(0.0, 1.05 * top),
        x_axis_label="Number of traces",
        y_axis_label="max |t-score|",
    )
    fig.toolbar.logo = None
    fig.xaxis.formatter = BasicTickFormatter(use_scientific=False)
    fig.line(x="traces", y="max_t", line_width=1.5, color="#1f77b4", source=source)
    points = fig.scatter(x="traces", y="max_t", size=6, color="#1f77b4", source=source)
    fig.add_tools(
        HoverTool(
            renderers=[points], tooltips=[("traces", "@traces{0,0}"), ("max |t|", "@max_t{0.00}")]
        )
    )
    fig.add_layout(
        Span(location=threshold, dimension="width", line_color="red", line_dash="dashed")
    )
    return fig


def snr_figure(
    snr: dict[int, np.ndarray],
    sample_start: int,
    *,
    highlight: int | None = None,
    noise_floor: float | None = None,
    height: int = 400,
    time_axis: TimeAxis | None = None,
):
    """SNR vs sample for every byte; ``highlight`` drawn on top in red."""
    bytes_ = [b for b in snr if b != highlight] + ([highlight] if highlight in snr else [])
    ys = np.asarray([snr[b] for b in bytes_], dtype=np.float64)
    top = float(ys.max()) if ys.size else 1.0
    if noise_floor is not None:
        top = max(top, noise_floor)
    fig = _base_figure(
        "Signal-to-noise ratio",
        sample_start,
        sample_start + ys.shape[1],
        (0.0, 1.05 * top if top > 0 else 1.0),
        "SNR",
        height,
        time_axis,
    )
    highlighted = [b == highlight for b in bytes_]
    lines = ZoomableLines(
        fig,
        ys,
        sample_start,
        colors=["#d62728" if h else "#1f77b4" for h in highlighted],
        alphas=[1.0 if h else (0.35 if highlight is not None else 0.8) for h in highlighted],
        widths=[1.5 if h else 1.0 for h in highlighted],
        labels=[f"byte {b}" for b in bytes_],
    )
    fig.add_tools(
        HoverTool(renderers=[lines.renderer], tooltips=[("", "@label")], line_policy="nearest")
    )
    if noise_floor is not None:
        fig.add_layout(
            Span(location=noise_floor, dimension="width", line_color="black", line_dash="dashed", line_alpha=0.6)
        )
    return fig, lines


def correlation_figure(
    corr_matrix: np.ndarray,
    key_candidates: Sequence[int],
    sample_start: int,
    *,
    best_key: int,
    known_key: int | None = None,
    height: int = 400,
    time_axis: TimeAxis | None = None,
):
    """Correlation vs sample for every key guess, best/known guesses on top."""
    candidates = list(key_candidates)
    highlighted = [best_key] + (
        [known_key] if known_key is not None and known_key != best_key else []
    )
    order = [i for i, k in enumerate(candidates) if k not in highlighted]
    order += [candidates.index(k) for k in reversed(highlighted) if k in candidates]

    def style(k):
        if k == best_key:
            return "#d62728", 1.0, 1.5
        if k == known_key:
            return "#2ca02c", 1.0, 1.5
        return "#999999", 0.25, 0.5

    styles = [style(candidates[i]) for i in order]
    ys = np.asarray(corr_matrix, dtype=np.float64)[order]

    fig = _base_figure(
        "Correlation vs sample",
        sample_start,
        sample_start + ys.shape[1],
        _padded_range(ys),
        "Correlation",
        height,
        time_axis,
    )
    lines = ZoomableLines(
        fig,
        ys,
        sample_start,
        colors=[s[0] for s in styles],
        alphas=[s[1] for s in styles],
        widths=[s[2] for s in styles],
        labels=[f"key 0x{candidates[i]:02X}" for i in order],
        max_points=1000,
    )
    fig.add_tools(
        HoverTool(renderers=[lines.renderer], tooltips=[("", "@label")], line_policy="nearest")
    )
    return fig, lines


def correlation_stack_figure(
    rows: Sequence[dict],
    sample_start: int,
    *,
    score_label: str = "Correlation",
    height: int | None = None,
    time_axis: TimeAxis | None = None,
):
    """Correlation vs sample for several key bytes, each on its own baseline.

    ``rows`` has one dict per byte: ``byte``, ``corr_matrix`` (guesses x
    samples), ``key_candidates``, ``best_key`` and ``known_key`` (or None).
    Each byte shows its best guess (red), the known key (green) and a grey
    min/max envelope of the other guesses. All bytes share one vertical
    scale, so their peaks can be compared; byte order is top to bottom.
    """
    lines, colors, alphas, widths, labels, baselines = [], [], [], [], [], []
    spans = []
    for row in rows:
        corr = np.asarray(row["corr_matrix"], dtype=np.float64)
        candidates = list(row["key_candidates"])
        highlighted = {row["best_key"], row.get("known_key")}
        others = [i for i, k in enumerate(candidates) if k not in highlighted]
        best = corr[candidates.index(row["best_key"])]
        known = row.get("known_key")
        entry = []
        if others:
            entry.append((corr[others].min(axis=0), "#999999", 0.6, 1.0, f"byte {row['byte']}: other guesses"))
            entry.append((corr[others].max(axis=0), "#999999", 0.6, 1.0, f"byte {row['byte']}: other guesses"))
        if known is not None and known != row["best_key"] and known in candidates:
            entry.append((corr[candidates.index(known)], "#2ca02c", 1.0, 1.5, f"byte {row['byte']}: known 0x{known:02X}"))
        entry.append((best, "#d62728", 1.0, 1.5, f"byte {row['byte']}: best 0x{row['best_key']:02X}"))
        spans.append(np.ptp(np.vstack([e[0] for e in entry])) if entry else 0.0)
        lines.append(entry)

    step = 1.15 * max([s for s in spans if np.isfinite(s)] + [1e-12])
    ys = []
    for i, (row, entry) in enumerate(zip(rows, lines)):
        centre = np.median(np.vstack([e[0] for e in entry]))
        offset = -i * step
        baselines.append(offset)
        for values, color, alpha, width, label in entry:
            ys.append(values - centre + offset)
            colors.append(color)
            alphas.append(alpha)
            widths.append(width)
            labels.append(label)
    ys = np.asarray(ys)
    n_samples = ys.shape[1] if ys.size else 1
    fig = _base_figure(
        f"{score_label} vs sample, all bytes (stacked)",
        sample_start,
        sample_start + n_samples,
        _padded_range(ys) if ys.size else (-1.0, 1.0),
        "Byte",
        height or max(300, 60 * len(rows) + 120),
        time_axis,
    )
    zoomable = ZoomableLines(
        fig, ys, sample_start, colors=colors, alphas=alphas, widths=widths, labels=labels
    )
    fig.add_tools(
        HoverTool(renderers=[zoomable.renderer], tooltips=[("", "@label")], line_policy="nearest")
    )
    fig.yaxis.ticker = sorted(baselines)
    fig.yaxis.major_label_overrides = {
        float(b): str(row["byte"]) for b, row in zip(baselines, rows)
    }
    return fig, zoomable


def peak_correlation_figure(
    peaks: np.ndarray,
    key_candidates: Sequence[int],
    *,
    best_key: int,
    known_key: int | None = None,
    height: int = 300,
):
    """Peak |correlation| for each key guess."""
    candidates = list(key_candidates)
    colors = [
        "#d62728" if k == best_key else "#2ca02c" if k == known_key else "#7f7f7f"
        for k in candidates
    ]
    source = ColumnDataSource(
        {
            "key": candidates,
            "peak": np.asarray(peaks, dtype=np.float64),
            "color": colors,
            "hex": [f"0x{k:02X}" for k in candidates],
        }
    )
    fig = figure(
        title="Peak |correlation| per key guess",
        height=height,
        sizing_mode="stretch_width",
        tools="xpan,xwheel_zoom,box_zoom,reset,save",
        active_scroll="xwheel_zoom",
        x_axis_label="Key guess",
        y_axis_label="max |correlation|",
    )
    fig.toolbar.logo = None
    fig.vbar(x="key", top="peak", width=0.8, color="color", source=source)
    fig.add_tools(HoverTool(tooltips=[("key", "@hex"), ("peak", "@peak{0.0000}")]))
    return fig


# ---------------------------------------------------------------------- #
# Mouse selection of a sample range
# ---------------------------------------------------------------------- #
class RangeSelector:
    """Lets the user pick a sample range on a trace figure with the mouse.

    * Drag on the plot (the "Select sample range" tool) to draw a new range.
    * Drag the edges of the shaded band to resize it.

    ``on_change(start, end)`` callbacks receive integer sample numbers,
    clamped to the figure's sample bounds, with ``end`` exclusive. ``set``
    moves the band from Python without notifying callbacks.
    """

    def __init__(self, fig, renderer, start: int, end: int, color: str = "#ff7f0e"):
        bounds = fig.x_range.bounds or (fig.x_range.start, fig.x_range.end)
        self.lower, self.upper = int(bounds[0]), int(bounds[1])
        self._callbacks = []
        self._quiet = False

        self.band = BoxAnnotation(
            left=start,
            right=end,
            fill_color=color,
            fill_alpha=0.15,
            line_color=color,
            line_alpha=0.8,
            line_width=2,
            editable=True,
            # Edges only: a movable body would swallow drags meant to draw a
            # new range (the band starts out covering the whole trace).
            movable="none",
            resizable="x",
        )
        fig.add_layout(self.band)

        self.tool = BoxSelectTool(
            dimensions="width",
            renderers=[renderer],
            description="Select sample range",
            persistent=False,
        )
        fig.add_tools(self.tool)
        fig.toolbar.active_drag = self.tool

        # The selection itself is not used; keep lines from dimming
        renderer.nonselection_glyph = renderer.glyph
        renderer.selection_glyph = renderer.glyph
        self._source = renderer.data_source

        fig.on_event(SelectionGeometry, self._on_geometry)
        self.band.on_change("left", self._on_band)
        self.band.on_change("right", self._on_band)

    @property
    def value(self) -> tuple[int, int]:
        return self._clamp(self.band.left, self.band.right)

    def on_change(self, callback) -> None:
        self._callbacks.append(callback)

    def set(self, start: int, end: int) -> None:
        self._quiet = True
        try:
            self.band.left, self.band.right = self._clamp(start, end)
        finally:
            self._quiet = False

    def _clamp(self, start, end) -> tuple[int, int]:
        start, end = sorted((float(start), float(end)))
        start = min(max(int(round(start)), self.lower), self.upper - 1)
        end = min(max(int(round(end)), start + 1), self.upper)
        return start, end

    def _notify(self, start, end) -> None:
        start, end = self._clamp(start, end)
        for callback in self._callbacks:
            callback(start, end)

    def _on_geometry(self, event) -> None:
        geometry = event.geometry or {}
        if geometry.get("type") != "rect" or not event.final:
            return
        self._source.selected.indices = []
        self.set(geometry["x0"], geometry["x1"])
        self._notify(geometry["x0"], geometry["x1"])

    def _on_band(self, attr, old, new) -> None:
        if not self._quiet and self.band.left is not None and self.band.right is not None:
            self._notify(self.band.left, self.band.right)


def histogram_figure(
    values: np.ndarray,
    title: str,
    x_label: str,
    *,
    integer: bool = False,
    bins: int = 50,
    marker: float | None = None,
    height: int = 260,
):
    """Bar histogram of ``values``; ``integer=True`` gives one bar per value
    (when the spread allows). ``marker`` draws a dashed vertical line."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)] if values.dtype.kind == "f" else values
    if finite.size == 0:
        finite = np.zeros(1)
    lo, hi = float(finite.min()), float(finite.max())
    if integer and hi - lo + 1 <= 200:
        edges = np.arange(lo - 0.5, hi + 1.5)
    else:
        if hi == lo:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, bins + 1)
    counts, edges = np.histogram(finite, bins=edges)

    fig = figure(
        title=title,
        height=height,
        sizing_mode="stretch_width",
        tools="xpan,xwheel_zoom,box_zoom,reset,save",
        x_axis_label=x_label,
        y_axis_label="Traces",
    )
    fig.toolbar.logo = None
    source = ColumnDataSource(
        {"left": edges[:-1], "right": edges[1:], "top": counts, "count": counts}
    )
    bars = fig.quad(
        left="left", right="right", bottom=0, top="top", source=source,
        fill_color="#1f77b4", line_color="white", fill_alpha=0.8,
    )
    fig.add_tools(
        HoverTool(renderers=[bars], tooltips=[("range", "@left{0.[00]} – @right{0.[00]}"), ("traces", "@count")])
    )
    if marker is not None:
        fig.add_layout(Span(location=marker, dimension="height", line_color="red", line_dash="dashed"))
    return fig


# ---------------------------------------------------------------------- #
# Frequency domain
# ---------------------------------------------------------------------- #
def frequency_unit(sample_rate: float | None) -> tuple[float, str]:
    """(Hz per unit, unit name) for showing frequencies: MHz when the sample
    rate is known, cycles/sample when it is not (None or 1)."""
    if not sample_rate or sample_rate == 1.0:
        return 1.0, "cycles/sample"
    return 1e6, "MHz"


class FrequencyLines:
    """Lines over evenly spaced frequencies, re-decimated (min/max) to the
    visible band on zoom, like ``ZoomableLines`` does for samples."""

    def __init__(self, fig, ys: np.ndarray, step: float, *, colors, labels, widths=1.2,
                 max_points: int = DEFAULT_MAX_POINTS):
        self.ys = np.atleast_2d(ys)
        self.step = float(step)  # frequency between bins, in display units
        self.max_points = max_points
        n = len(self.ys)
        self._style = {
            "color": list(colors),
            "label": list(labels),
            "width": [widths] * n if np.isscalar(widths) else list(widths),
        }
        self.source = ColumnDataSource(self._window_data(0, self.ys.shape[1] * self.step))
        self.renderer = fig.multi_line(
            "xs", "ys", source=self.source, line_color="color", line_width="width"
        )
        fig.on_event(RangesUpdate, lambda event: self.refresh(event.x0, event.x1))

    def _window_data(self, f0: float, f1: float) -> dict:
        start = max(0, int(np.floor(f0 / self.step)))
        end = min(self.ys.shape[1], int(np.ceil(f1 / self.step)) + 1)
        x, y = minmax_decimate(self.ys, start, end, self.max_points)
        return {"xs": [x * self.step] * len(y), "ys": list(y), **self._style}

    def refresh(self, f0: float | None, f1: float | None) -> None:
        if f0 is None or f1 is None:
            return
        self.source.data = self._window_data(f0, f1)


def spectrum_figure(
    freqs: np.ndarray,
    spectra: dict[str, np.ndarray],
    *,
    sample_rate: float | None = None,
    response=None,
    edges: Sequence[float] = (),
    title: str = "Mean power spectrum",
    height: int = 380,
):
    """Power (dB) vs frequency for each named spectrum.

    ``freqs`` are in Hz (or cycles/sample) and evenly spaced from 0.
    ``response(f)`` gives the filter's magnitude at Hz ``f``; it is drawn as
    gain in dB on a right-hand axis. ``edges`` are cutoffs to mark (Hz).
    """
    scale, unit = frequency_unit(sample_rate)
    freqs = np.asarray(freqs, dtype=np.float64)
    names = list(spectra)
    ys = np.asarray([spectra[name] for name in names], dtype=np.float64)
    finite = ys[np.isfinite(ys)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (-1.0, 1.0)
    # the lowest values are often deep filter stops: don't let them squash the plot
    lo = max(lo, hi - 120.0)
    pad = max((hi - lo) * 0.05, 1.0)
    top = float(freqs[-1] / scale) if len(freqs) > 1 else 1.0
    fig = figure(
        title=title,
        height=height,
        sizing_mode="stretch_width",
        tools=TOOLS,
        active_scroll="xwheel_zoom",
        active_drag="box_zoom",
        x_range=Range1d(0, top, bounds=(0, top)),
        y_range=Range1d(lo - pad, hi + pad),
        x_axis_label=f"Frequency ({unit})",
        y_axis_label="Power (dB)",
        output_backend="webgl",
    )
    fig.toolbar.logo = None
    step = float(freqs[1] - freqs[0]) / scale if len(freqs) > 1 else 1.0
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    lines = FrequencyLines(
        fig, ys, step, colors=[palette[i % len(palette)] for i in range(len(names))], labels=names
    )
    fig.add_tools(
        HoverTool(
            renderers=[lines.renderer],
            tooltips=[("", "@label"), ("frequency", "$x{0.[000]} " + unit), ("power", "$y{0.0} dB")],
            line_policy="nearest",
        )
    )
    if response is not None:
        f = np.linspace(0, freqs[-1], 2000)[1:]
        gain = 20 * np.log10(np.maximum(response(f), 1e-6))
        fig.extra_y_ranges = {"gain": Range1d(-100, 5)}
        fig.add_layout(LinearAxis(y_range_name="gain", axis_label="Filter gain (dB)"), "right")
        source = ColumnDataSource({"x": f / scale, "y": gain})
        fig.line("x", "y", source=source, y_range_name="gain", line_color="#2ca02c",
                 line_dash="dashed", line_width=1.5, legend_label="filter gain")
    for edge in edges:
        fig.add_layout(Span(location=edge / scale, dimension="height", line_color="#d62728",
                            line_dash="dotted", line_alpha=0.8))
    # a legend for the spectra (multi_line has no per-line legend)
    for name, color in zip(names, lines._style["color"]):
        fig.line([], [], line_color=color, legend_label=name)
    fig.legend.location = "top_right"
    fig.legend.click_policy = "hide"
    return fig, lines


def spectrogram_figure(
    freqs: np.ndarray,
    samples: np.ndarray,
    power_db: np.ndarray,
    *,
    sample_rate: float | None = None,
    title: str = "Spectrogram",
    height: int = 380,
    max_rows: int = 512,
    time_axis: TimeAxis | None = None,
):
    """Power (dB) over time (samples) and frequency, as an image."""
    scale, unit = frequency_unit(sample_rate)
    image = np.asarray(power_db, dtype=np.float64)
    if image.shape[0] > max_rows:  # keep the strongest bin of each group of rows
        group = int(np.ceil(image.shape[0] / max_rows))
        rows = image.shape[0] // group * group
        image = image[:rows].reshape(-1, group, image.shape[1]).max(axis=1)
        freqs = freqs[:rows:group]
    x0 = float(samples[0]) if len(samples) else 0.0
    x1 = float(samples[-1]) if len(samples) > 1 else x0 + 1
    f1 = float(freqs[-1]) / scale if len(freqs) > 1 else 1.0
    finite = image[np.isfinite(image)]
    hi = float(finite.max()) if finite.size else 0.0
    mapper = LinearColorMapper(palette=Viridis256, low=hi - 80.0, high=hi)
    fig = figure(
        title=title,
        height=height,
        sizing_mode="stretch_width",
        tools="xpan,xwheel_zoom,box_zoom,wheel_zoom,pan,reset,save",
        active_scroll="xwheel_zoom",
        x_range=Range1d(x0, x1, bounds=(x0, x1)),
        y_range=Range1d(0, f1, bounds=(0, f1)),
        x_axis_label="Sample",
        y_axis_label=f"Frequency ({unit})",
    )
    fig.toolbar.logo = None
    fig.xaxis.formatter = BasicTickFormatter(use_scientific=False)
    apply_time_axis(fig, time_axis)
    fig.image(image=[image], x=x0, y=0, dw=x1 - x0, dh=f1, color_mapper=mapper)
    fig.add_layout(ColorBar(color_mapper=mapper, title="dB", width=10), "right")
    return fig
