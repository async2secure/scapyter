"""scapyter GUI: one app for students (forms) and researchers (notebooks).

Run it standalone::

    scapyter-gui traces.h5          # opens a browser tab

or inside Jupyter::

    import panel as pn
    pn.extension()
    from scapyter.gui import ScapyterApp
    app = ScapyterApp("traces.h5")
    app                             # display the GUI in the notebook
    app.cpa.report                  # ...and grab the last result as Python

Every analysis tab can save its configuration as JSON and export an
equivalent notebook of plain scapyter code ("Open as notebook"). Results can
be saved to an HDF5 file and loaded back later without re-running::

    from scapyter.application.results_io import load_report
    report = load_report("traces_cpa_results.h5")
"""

import argparse
import asyncio
import io
import threading
import time
from dataclasses import replace
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import param

from scapyter.application import memory
from scapyter.application.analysis.correlation.chosen_analysis.chosen_analysis_service import (
    AUTO_GPU_SAMPLES,
)
from scapyter.application.analysis_runner import (
    AMBIGUOUS_RATIO,
    ChosenReport,
    CpaReport,
    ElasticReport,
    FilterReport,
    KeyRecoveryReport,
    ResyncReport,
    SliceReport,
    SnrReport,
    TvlaReport,
    compute_spectrum,
    detect_chosen_groups,
    estimate_memory,
    export_aligned,
    preview_elastic,
    preview_filter,
    alignment_check_config,
    check_alignment,
    preview_resync,
    run_chosen,
    run_cpa,
    run_elastic,
    run_filter,
    run_resync,
    run_slice,
    run_snr,
    run_tvla,
    trace_spectrogram,
)
from scapyter.application.chosen_modes import CHOSEN_MODES
from scapyter.application import custom_targets
from scapyter.application.key_guesses import KeyGuessSpec
from scapyter.application.results_name import free_path, results_name
from scapyter.application.config import (
    DATA_SOURCES,
    KEYED_TARGETS,
    LEAKAGE_FUNCTIONS,
    TARGETS,
    merged_target,
    target_options,
    AnalysisConfig,
    ChosenConfig,
    ChosenGroup,
    CpaConfig,
    ElasticConfig,
    FilterConfig,
    RESYNC_PAD_MODES,
    ResyncConfig,
    SliceConfig,
    SnrConfig,
    TvlaConfig,
    config_from_json,
    default_elastic_output,
    default_filter_output,
    default_resync_output,
    default_slice_output,
)
from scapyter.application.metadata_inspection import (
    describe_columns,
    field_layout,
    format_values,
    block_layout_problem,
    inspect_metadata,
    layout_problem,
)
from scapyter.application.notebook_export import config_to_notebook, notebook_to_bytes
from scapyter.application.results_io import load_report, save_report
from scapyter.domain.analysis.correlation.bivariate_cpa import BivariateByteResult
from scapyter.domain.analysis.correlation.key_ranking import ranked_candidates
from scapyter.domain.key_scheduler import key_rounds, round_keys
from scapyter.domain.progress import AnalysisCancelled
from scapyter.domain.signal_processing.filters import BAND_KINDS, FilterSpec, to_db
from scapyter.domain.value_object import Range
from scapyter.gui.notification_settings import load_settings
from scapyter.gui.notifications_tab import NotificationsTab
from scapyter.gui.notifier import notify_run
from scapyter.gui.plotting import (
    RangeSelector,
    correlation_figure,
    correlation_stack_figure,
    frequency_unit,
    histogram_figure,
    peak_correlation_figure,
    snr_figure,
    spectrogram_figure,
    spectrum_figure,
    trace_figure,
    tvla_figure,
    tvla_progression_figure,
)
from scapyter.gui import native_dialog
from scapyter.gui.recent_files import add_recent, load_recent
from scapyter.gui.time_axis import TimeAxis, format_time, parse_time
from scapyter.gui.trace_source import FileTraceSource
from scapyter.infrastructure.h5.resync_alignment import (
    ResyncedReader,
    open_for_export,
    open_project_file,
)
from scapyter.infrastructure.h5.writers.h5_project_file_writer import write_time_axis

MAX_VIEW_TRACES = 200
# Previews up to this many values (traces x samples) are read into memory;
# larger ones are read from the file on demand as the user zooms.
PREVIEW_IN_MEMORY_VALUES = 20_000_000
PROGRESS_POLL_MS = 200


# ---------------------------------------------------------------------- #
# Shared state: the currently loaded project file
# ---------------------------------------------------------------------- #
class ProjectState(param.Parameterized):
    file_path = param.String(default="")
    trace_count = param.Integer(default=0)
    sample_count = param.Integer(default=0)
    metadata_fields = param.List(default=[])
    metadata_layouts = param.Dict(default={})  # name -> FieldLayout (no values read)
    is_raw = param.Boolean(default=False)
    # Sample period (s) and time of sample 0 relative to the trigger (s), as
    # used for plotting: read from the file, or entered by the user.
    horiz_interval = param.Number(default=None, allow_None=True)
    time_origin = param.Number(default=None, allow_None=True)
    # what the file itself records, to tell entered values from recorded ones
    file_horiz_interval = param.Number(default=None, allow_None=True)
    file_time_origin = param.Number(default=None, allow_None=True)
    # set when file_path is a resync alignment file: the trace file it
    # aligns, and a one-line summary of the alignment
    aligned_source = param.String(default="")
    alignment_summary = param.String(default="")

    @property
    def loaded(self) -> bool:
        return bool(self.file_path)

    @property
    def is_aligned(self) -> bool:
        return bool(self.aligned_source)

    def load(self, file_path: str) -> None:
        file_path = str(Path(file_path).expanduser())
        with open_project_file(file_path) as reader:
            fields = reader.metadata_names  # no trace read: records can be huge
            info = dict(
                trace_count=reader.trace_count,
                sample_count=reader.sample_count,
                metadata_fields=fields,
                metadata_layouts={name: field_layout(reader, name) for name in fields},
                is_raw=reader.is_raw,
                horiz_interval=reader.horiz_interval,
                time_origin=getattr(reader, "time_origin", None),
                file_horiz_interval=reader.horiz_interval,
                file_time_origin=getattr(reader, "time_origin", None),
                aligned_source="",
                alignment_summary="",
            )
            if isinstance(reader, ResyncedReader):
                info["aligned_source"] = reader.source_path
                info["alignment_summary"] = alignment_summary(reader)
        # file_path last, so watchers see the other values already updated
        self.param.update(**info, file_path=file_path)

    def time_axis(self) -> TimeAxis | None:
        """Sample numbers as time, or None when the sample period is unknown."""
        return TimeAxis.from_file(self.horiz_interval, self.time_origin)

    @property
    def timing_edited(self) -> bool:
        """True when the timing differs from what the file records."""
        return (self.horiz_interval, self.time_origin) != (
            self.file_horiz_interval,
            self.file_time_origin,
        )

    def save_timing(self) -> None:
        """Record the current sample period and time origin in the file."""
        _require_file(self)
        if self.is_aligned:
            raise ValueError(
                "This is an aligned view; open the original traces to save their timing."
            )
        write_time_axis(self.file_path, self.horiz_interval, self.time_origin)
        self.param.update(
            file_horiz_interval=self.horiz_interval, file_time_origin=self.time_origin
        )

    def stored_key(self) -> bytes | None:
        """The ``key`` metadata of the first trace, if the file records it."""
        if not self.loaded or "key" not in self.metadata_fields:
            return None
        with open_project_file(self.file_path) as reader:
            key = np.asarray(reader.get_metadata("key", Range(0, 1))[0], dtype=np.uint8)
        return key.tobytes()

    def describe(self) -> str:
        if not self.loaded:
            return "No file loaded."
        parts = [
            f"**{Path(self.file_path).name}**",
            f"{self.trace_count:,} traces × {self.sample_count:,} samples",
            "metadata: " + (", ".join(f"`{f}`" for f in self.metadata_fields) or "none"),
            "raw int16 → volts" if self.is_raw else "float traces",
        ]
        time_axis = self.time_axis()
        if time_axis is not None:
            parts.append(time_axis.describe() + (" (entered)" if self.timing_edited else ""))
        text = " · ".join(parts)
        if self.is_aligned:
            text += (
                f"  \n↔️ **Aligned view** of `{self.aligned_source}` "
                f"({self.alignment_summary}). Traces are shifted as they are read; "
                "the trace file itself is unchanged."
            )
        return text


def format_shift(shift) -> str:
    """``+3`` for whole-sample shifts, ``+2.47`` for sub-sample ones."""
    shift = float(shift)
    return f"{int(shift):+d}" if shift.is_integer() else f"{shift:+.2f}"


def runner_up_note(result) -> str:
    """How clearly the best matches beat their runner-ups (a ``RunnerUpSummary``)."""
    total = len(result.scores)
    count = result.ambiguous_count
    close = f"within {1 - AMBIGUOUS_RATIO:.0%} of the best"
    if not count:
        return f"Runner-up peak: no trace has a second match {close}; the shifts are clear."
    distance = result.runner_up_distance
    text = (
        f"⚠️ **Runner-up peak: {count:,} of {total:,} traces ({count / total:.0%}) have a "
        f"second match {close}**, typically {distance} samples away, so their shifts "
        f"may be off by that much."
    )
    if count / total >= 0.2:
        text += (
            f" The window looks almost the same shifted by {distance} samples (a clock "
            "period, or a repeating pattern): pick a shorter window around a feature "
            "that happens only once"
        )
        if distance >= 4:
            text += f", or keep *Max shift* below {distance // 2} if the jitter is smaller than that"
        text += "."
    return text


def runner_up_figure(result, marker: float | None = None):
    """``marker``: the drop threshold, if one was used (else the ambiguity line)."""
    return histogram_figure(
        result.runner_up_ratio,
        "Runner-up / best correlation per trace",
        "Runner-up score ÷ best score (near 1 = ambiguous)",
        marker=AMBIGUOUS_RATIO if marker is None else marker,
    )


def alignment_summary(reader: ResyncedReader) -> str:
    alignment = reader.alignment
    parts = [f"{alignment.trace_count:,} of {alignment.source_trace_count:,} traces"]
    if alignment.config_json:
        try:
            config = config_from_json(alignment.config_json)
        except ValueError:
            config = None
        if config is not None:
            window = config.reference_window
            parts.append(f"window {window.start}–{window.end} of trace {config.reference_trace}")
    if len(alignment.shift):
        parts.append(
            f"shifts {format_shift(alignment.shift.min())} … {format_shift(alignment.shift.max())}"
        )
    return ", ".join(parts)


TRACE_SUFFIXES = {".h5", ".hdf5", ".he5", ".sx"}
RESULTS_SUFFIXES = {".h5", ".hdf5"}
TRACE_FILE_TYPES = [("Trace files", ["*.h5", "*.hdf5", "*.he5", "*.sx"]), ("All files", ["*"])]
NOTIFICATION_MS = 4000
RESULTS_FILE_TYPES = [("Results files", ["*.h5", "*.hdf5"]), ("All files", ["*"])]


async def pick_file(mode: str, title: str, start: str, file_types, fallback=None):
    """Ask for a file with the desktop's own dialog.

    Returns the path, or None if the user cancelled. When no desktop dialog
    can be shown here (e.g. the GUI is served from a headless machine),
    calls ``fallback()`` (e.g. to show the in-app browser) and returns None.
    """
    try:
        return await native_dialog.choose_file(
            mode, title=title, start=start or Path.cwd(), file_types=file_types
        )
    except native_dialog.NoNativeDialog:
        if fallback is not None:
            fallback()
        return None


class FolderBrowser(pn.viewable.Viewer):
    """Click a folder to open it, click a file to pick it."""

    def __init__(self, on_pick, suffixes=TRACE_SUFFIXES, kind: str = "trace", **params):
        super().__init__(**params)
        self._on_pick = on_pick
        self.suffixes = {s.lower() for s in suffixes}
        self.kind = kind
        self.folder = Path.cwd()
        self.location = pn.widgets.TextInput(label="Folder", sizing_mode="stretch_width")
        self.up_button = pn.widgets.Button(label="⬆ Up", width=80, align="end")
        self.show_all = pn.widgets.Checkbox(label="Show all files", value=False, align="end")
        # MultiSelect (not Select) so nothing is pre-selected and every click is a change
        self.entries = pn.widgets.MultiSelect(options={}, size=12, sizing_mode="stretch_width")
        self.message = pn.pane.Markdown(margin=(0, 10))
        self._listing = False

        self.location.param.watch(lambda e: self.open_folder(self.location.value), "enter_pressed")
        self.up_button.on_click(lambda e: self.open_folder(self.folder.parent))
        self.show_all.param.watch(lambda e: self.open_folder(self.folder), "value")
        self.entries.param.watch(self._on_entry, "value")
        self.open_folder(self.folder)

    def open_folder(self, folder) -> None:
        folder = Path(folder).expanduser()
        if folder.is_file():
            folder = folder.parent
        try:
            children = sorted(folder.resolve().iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            self.message.object = f"⚠️ Cannot open `{folder}`: {exc.strerror or exc}"
            self.location.value = str(self.folder)
            return

        self.folder = folder.resolve()
        dirs = [c for c in children if c.is_dir() and not c.name.startswith(".")]
        files = [
            c
            for c in children
            if c.is_file()
            and not c.name.startswith(".")
            and (self.show_all.value or c.suffix.lower() in self.suffixes)
        ]
        options = {f"📁 {d.name}/": str(d) for d in dirs}
        options |= {f"📄 {f.name}": str(f) for f in files}

        self._listing = True
        try:
            self.location.value = str(self.folder)
            self.entries.options = options
            self.entries.value = []
        finally:
            self._listing = False
        self.message.object = (
            ""
            if files
            else f"_No {self.kind} files here. Tick “Show all files” to see everything._"
        )

    def _on_entry(self, event) -> None:
        if self._listing or not event.new:
            return
        picked = [v for v in event.new if v not in (event.old or [])] or event.new
        path = Path(picked[-1])
        if path.is_dir():
            self.open_folder(path)
            return
        self._listing = True
        try:
            self.entries.value = []
        finally:
            self._listing = False
        self._on_pick(str(path))

    def __panel__(self):
        return pn.Column(
            pn.Row(self.up_button, self.location, self.show_all, sizing_mode="stretch_width"),
            self.entries,
            self.message,
            sizing_mode="stretch_width",
        )


def notify(text: str) -> None:
    """Show a short pop-up message, where the page has notifications enabled
    (the app does; a notebook needs ``pn.extension(notifications=True)``)."""
    if pn.state.notifications is not None:
        # onload: a message sent while the page is still being built is lost
        pn.state.onload(
            lambda: pn.state.notifications.success(text, duration=NOTIFICATION_MS)
        )


class ProjectPanel(pn.viewable.Viewer):
    """Choose the trace file: browse, pick a recent file, or type a path and
    press Enter. Each opens the file at once."""

    def __init__(self, state: ProjectState, **params):
        super().__init__(**params)
        self.state = state
        self.path_input = pn.widgets.TextInput(
            label="Trace file (.h5): open one, or paste a path and press Enter",
            placeholder="/path/to/traces.h5",
            value=state.file_path,
            sizing_mode="stretch_width",
        )
        self.browse_button = pn.widgets.Button(
            label="Open file…", color="primary", align="end", width=120
        )
        self.recent = pn.widgets.Select(label="Recent", options=[], width=260, align="end")
        self.browser = FolderBrowser(on_pick=self.load)
        self.close_browser = pn.widgets.Button(label="Close", width=100)
        self.browser_panel = pn.Column(
            self.browser,
            self.close_browser,
            visible=False,
            sizing_mode="stretch_width",
        )
        self.info = pn.pane.Markdown(state.describe(), sizing_mode="stretch_width")
        self.open_original = pn.widgets.Button(
            label="Open original traces", width=180, visible=state.is_aligned
        )
        self.open_original.on_click(lambda event: self.load(self.state.aligned_source))
        self.error = pn.pane.Alert(alert_type="danger", visible=False, sizing_mode="stretch_width")

        # Timing: shown in time on the plots when the sample rate is known
        self.sample_rate = pn.widgets.FloatInput(
            label="Sample rate (MS/s)", value=None, start=0, placeholder="unknown", width=150,
            description="Samples per second, in millions. Plots then show time instead of sample numbers.",
        )
        self.first_sample = pn.widgets.TextInput(
            label="First sample at", placeholder="e.g. -98 ms", width=150,
            description=(
                "Time of the first sample relative to the trigger, as the scope shows it "
                "(e.g. -98 ms, -2.5 us). Empty: times count from the first sample."
            ),
        )
        self.save_timing = pn.widgets.Button(
            label="Save timing to file", width=160, align="end", visible=False
        )
        self.revert_timing = pn.widgets.Button(
            label="Revert", width=80, align="end", visible=False
        )
        self.timing_note = pn.pane.Markdown("", margin=(0, 10), align="end")
        self._syncing_timing = False
        self.sample_rate.param.watch(self._on_timing_edited, "value")
        self.first_sample.param.watch(self._on_timing_edited, "value")
        self.save_timing.on_click(self._on_save_timing)
        self.revert_timing.on_click(self._on_revert_timing)
        state.param.watch(
            self._on_state_timing,
            ["horiz_interval", "time_origin", "file_horiz_interval", "file_time_origin"],
        )
        self._on_state_timing()

        self.path_input.param.watch(self._on_load, "enter_pressed")
        self.browse_button.on_click(self._on_browse)
        self.close_browser.on_click(self._toggle_browser)
        self.recent.param.watch(self._on_recent, "value")
        # Reflect loads from anywhere (e.g. loading a config switches files)
        state.param.watch(self._on_state_file, "file_path")
        self._refresh_recent(load_recent())

    def load(self, path: str) -> bool:
        try:
            self.state.load(path.strip())
        except Exception as exc:  # show any reader error to the user
            self.error.object = f"Could not load file: {exc}"
            self.error.visible = True
            return False
        # also when this file was already open, which changes nothing in the state
        self.error.visible = False
        self.path_input.value = self.state.file_path
        notify(
            f"Loaded {Path(self.state.file_path).name}: "
            f"{self.state.trace_count:,} traces × {self.state.sample_count:,} samples"
        )
        return True

    def _on_load(self, event=None) -> None:
        self.load(self.path_input.value)

    def _on_state_file(self, event=None) -> None:
        self.error.visible = False
        self.path_input.value = self.state.file_path
        self.info.object = self.state.describe()
        self.open_original.visible = self.state.is_aligned
        self._on_state_timing()  # also when the new file has the same timing
        self.browser_panel.visible = False
        self._refresh_recent(add_recent(self.state.file_path))

    # -- timing -------------------------------------------------------- #
    def _on_state_timing(self, *events) -> None:
        """Show the state's timing in the widgets (without echoing back)."""
        state = self.state
        self._syncing_timing = True
        try:
            interval = state.horiz_interval
            self.sample_rate.value = round(1e-6 / interval, 9) if interval else None
            origin = state.time_origin
            if origin is None:
                self.first_sample.value = ""
            elif parse_time_or_none(self.first_sample.value) != origin:
                self.first_sample.value = format_time(origin)
        finally:
            self._syncing_timing = False
        edited = state.loaded and state.timing_edited
        self.save_timing.visible = edited and not state.is_aligned
        self.revert_timing.visible = edited
        if not state.loaded:
            note = ""
        elif state.time_axis() is None:
            note = "Plots show sample numbers: enter the sample rate to show time."
        elif edited:
            note = "Entered timing is used for this session only until saved."
        else:
            note = ""
        self.timing_note.object = note
        self.info.object = state.describe()

    def _on_timing_edited(self, event=None) -> None:
        if self._syncing_timing:
            return
        try:
            rate = self.sample_rate.value
            if rate is not None and not rate > 0:
                raise ValueError("The sample rate must be above 0 MS/s.")
            origin = parse_time(self.first_sample.value)
        except ValueError as exc:
            self.error.object = str(exc)
            self.error.visible = True
            return
        self.error.visible = False
        self.state.param.update(
            horiz_interval=1e-6 / rate if rate else None, time_origin=origin
        )

    def _on_save_timing(self, event=None) -> None:
        try:
            self.state.save_timing()
        except Exception as exc:
            self.error.object = f"Could not save the timing: {exc}"
            self.error.visible = True
            return
        self.error.visible = False

    def _on_revert_timing(self, event=None) -> None:
        self.error.visible = False
        self.state.param.update(
            horiz_interval=self.state.file_horiz_interval,
            time_origin=self.state.file_time_origin,
        )

    def _refresh_recent(self, paths: list[str]) -> None:
        self._updating_recent = True
        try:
            self.recent.options = {"": ""} | {_short_path(p): p for p in paths}
            self.recent.value = ""
        finally:
            self._updating_recent = False
        self.recent.disabled = not paths

    def _on_recent(self, event) -> None:
        if getattr(self, "_updating_recent", False) or not event.new:
            return
        self.load(event.new)

    async def _on_browse(self, event=None) -> None:
        """Pick a trace file with the desktop's dialog (in-app browser if none)."""
        if self.browser_panel.visible:  # the in-app browser is open: close it
            self._toggle_browser()
            return
        self.browse_button.disabled = True
        try:
            path = await pick_file(
                "open",
                "Open trace file",
                self.path_input.value.strip() or self.state.file_path,
                TRACE_FILE_TYPES,
                fallback=self._toggle_browser,
            )
        finally:
            self.browse_button.disabled = False
        if path:
            self.load(path)

    def _toggle_browser(self, event=None) -> None:
        showing = not self.browser_panel.visible
        if showing:
            typed = Path(self.path_input.value.strip() or ".").expanduser()
            folder = typed if typed.is_dir() else typed.parent
            if folder.is_dir():
                self.browser.open_folder(folder)
        self.browser_panel.visible = showing

    def __panel__(self):
        return pn.Column(
            pn.Row(
                self.path_input,
                self.browse_button,
                self.recent,
                sizing_mode="stretch_width",
            ),
            self.browser_panel,
            pn.Row(self.info, self.open_original, sizing_mode="stretch_width"),
            pn.Row(
                self.sample_rate,
                self.first_sample,
                self.save_timing,
                self.revert_timing,
                self.timing_note,
                sizing_mode="stretch_width",
            ),
            self.error,
            sizing_mode="stretch_width",
        )


def parse_time_or_none(text: str) -> float | None:
    try:
        return parse_time(text)
    except ValueError:
        return None


def _short_path(path: str, keep: int = 2) -> str:
    parts = Path(path).parts
    return path if len(parts) <= keep + 1 else str(Path("…", *parts[-keep:]))


def _require_file(state: ProjectState) -> None:
    if not state.loaded:
        raise ValueError("Load a trace file first.")


# ---------------------------------------------------------------------- #
# Range widgets shared by the viewer and the analyses
# ---------------------------------------------------------------------- #
class RangeInputs:
    def __init__(self, state: ProjectState, with_traces: bool = True):
        self.state = state
        self.trace_start = pn.widgets.IntInput(label="First trace", value=0, start=0, width=110)
        self.trace_end = pn.widgets.IntInput(label="End trace", value=0, start=0, width=110)
        self.sample_start = pn.widgets.IntInput(label="First sample", value=0, start=0, width=110)
        self.sample_end = pn.widgets.IntInput(label="End sample", value=0, start=0, width=110)
        self.with_traces = with_traces
        state.param.watch(self._on_file, "file_path")
        if state.loaded:
            self._on_file()

    def _on_file(self, event=None) -> None:
        self.trace_start.value = 0
        self.trace_end.value = self.state.trace_count
        self.sample_start.value = 0
        self.sample_end.value = self.state.sample_count

    def ranges(self) -> tuple[Range | None, Range | None]:
        """Ranges for a config; None where the whole file is selected."""
        trace = Range(self.trace_start.value, self.trace_end.value)
        sample = Range(self.sample_start.value, self.sample_end.value)
        full_trace = trace == Range(0, self.state.trace_count)
        full_sample = sample == Range(0, self.state.sample_count)
        return (None if full_trace else trace), (None if full_sample else sample)

    def apply(self, trace_range: Range | None, sample_range: Range | None) -> None:
        trace_range = trace_range or Range(0, self.state.trace_count)
        sample_range = sample_range or Range(0, self.state.sample_count)
        self.trace_start.value, self.trace_end.value = trace_range.as_tuple
        self.sample_start.value, self.sample_end.value = sample_range.as_tuple

    def row(self):
        widgets = [self.sample_start, self.sample_end]
        if self.with_traces:
            widgets = [self.trace_start, self.trace_end, *widgets]
        return pn.Row(*widgets)


KEY_GUESS_HELP = (
    "all = every value 0x00-0xFF · known = only the correct byte · "
    "known+20 = correct byte + 20 others · or values/ranges, e.g. 0x00-0x0F, 0x2B"
)


def key_guess_input() -> pn.widgets.TextInput:
    return pn.widgets.TextInput(
        label="Key guesses",
        value="all",
        placeholder="all",
        description=KEY_GUESS_HELP,
        width=200,
    )


class KeyInput:
    """Hex key text box with a button that fills it from the file's ``key`` metadata."""

    def __init__(self, state: ProjectState, label: str, width: int = 300):
        self.state = state
        self.text = pn.widgets.TextInput(label=label, placeholder="optional, hex", width=width)
        self.from_file = pn.widgets.Button(label="From file", width=90, align="end")
        self.from_file.on_click(self._fill)
        state.param.watch(self._on_fields, "metadata_fields")
        self._on_fields()

    def _on_fields(self, event=None) -> None:
        self.from_file.disabled = "key" not in self.state.metadata_fields

    def _fill(self, event=None) -> None:
        key = self.state.stored_key()
        if key is not None:
            self.text.value = key.hex()

    @property
    def value(self) -> str | None:
        return self.text.value.strip() or None

    @value.setter
    def value(self, text: str | None) -> None:
        self.text.value = text or ""

    def row(self):
        return pn.Row(self.text, self.from_file, margin=0)


class KnownDataInput:
    """Picks the metadata field holding the known data (plaintext, ciphertext,
    or any other field of bytes that fits the target and key bytes), and
    writes the operations in the target dropdown with that field."""

    def __init__(
        self,
        state: ProjectState,
        target: pn.widgets.Select,
        byte_locations,
        include_keyed: bool = False,
    ):
        self.state = state
        self.include_keyed = include_keyed
        self.target = target
        self.byte_locations = byte_locations
        self.select = pn.widgets.Select(
            label="Known data",
            options=list(DATA_SOURCES),
            value=DATA_SOURCES[0],
            width=160,
            description=(
                "Metadata field fed to the target: any field of bytes (0-255) with "
                "a column for every attacked byte. See the Traces tab for what each "
                "field holds."
            ),
        )
        self.note = pn.pane.Markdown(margin=(0, 10), styles={"font-size": "0.85em"})
        state.param.watch(self.refresh, "metadata_layouts")
        target.param.watch(self.refresh, "value")
        byte_locations.param.watch(self.refresh, "value")
        self.select.param.watch(self.relabel_targets, "value")
        self.refresh()
        self.relabel_targets()

    def relabel_targets(self, event=None) -> None:
        refresh_target_options(self.target, self.include_keyed, self.select.value)

    def usable_fields(self) -> tuple[list[str], dict[str, str]]:
        """Fields that fit the target and bytes, and why the others don't."""
        bytes_ = self.byte_locations.value or [0]
        usable, rejected = [], {}
        for name, layout in self.state.metadata_layouts.items():
            problem = layout_problem(layout, self.target.value, bytes_)
            if problem is None:
                usable.append(name)
            else:
                rejected[name] = problem
        preferred = [f for f in DATA_SOURCES if f in usable]
        return preferred + sorted(f for f in usable if f not in preferred), rejected

    def refresh(self, event=None) -> None:
        if not self.state.loaded:
            self.select.options = list(DATA_SOURCES)
            self.note.object = ""
            return
        usable, rejected = self.usable_fields()
        current = self.select.value
        self.select.options = usable
        if current in usable:
            self.select.value = current
        elif usable:
            self.select.value = usable[0]
        if not usable:
            self.note.object = "⚠️ No metadata field can be the known data for this target and these bytes."
        elif rejected:
            self.note.object = "Not usable as known data here: " + "; ".join(
                f"`{name}` {why}" for name, why in sorted(rejected.items())
            )
        else:
            self.note.object = ""

    @property
    def value(self) -> str:
        if self.select.value is None:
            raise ValueError("No metadata field can be the known data; see the note below the form.")
        return self.select.value

    @value.setter
    def value(self, name: str) -> None:
        # a config may name a field this file lacks; show it, the run explains
        if name not in self.select.options:
            self.select.options = [*self.select.options, name]
        self.select.value = name


# ---------------------------------------------------------------------- #
# Metadata inspector
# ---------------------------------------------------------------------- #
INSPECT_DEFAULT_TRACES = 100_000


class MetadataInspector(pn.viewable.Viewer):
    """What each metadata field holds: shape, type, range, which bytes vary,
    and the values of a few traces. Reads metadata only, never traces."""

    def __init__(self, state: ProjectState, **params):
        super().__init__(**params)
        self.state = state
        self.scan_start = pn.widgets.IntInput(label="Scan from trace", value=0, start=0, width=130)
        self.scan_count = pn.widgets.IntInput(
            label="Traces to scan", value=INSPECT_DEFAULT_TRACES, start=1, width=130
        )
        self.scan_button = pn.widgets.Button(label="Scan", width=90, align="end")
        self.summary = pn.Column(sizing_mode="stretch_width")
        self.view_start = pn.widgets.IntInput(label="Show from trace", value=0, start=0, width=130)
        self.view_count = pn.widgets.IntInput(label="Traces", value=10, start=1, end=1000, width=90)
        self.values = pn.Column(sizing_mode="stretch_width")
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")
        self.infos = []

        self.scan_button.on_click(self.scan)
        for widget in (self.view_start, self.view_count):
            widget.param.watch(self.show_values, "value")
        state.param.watch(self._on_file, "file_path")
        self._on_file()

    def _on_file(self, event=None) -> None:
        self.scan_start.value = 0
        self.scan_count.value = min(INSPECT_DEFAULT_TRACES, max(self.state.trace_count, 1))
        self.view_start.value = 0
        self.scan()
        self.show_values()

    def _scan_range(self) -> Range:
        n = self.state.trace_count
        start = min(self.scan_start.value, max(n - 1, 0))
        return Range(start, min(n, start + self.scan_count.value))

    def scan(self, event=None) -> None:
        if not self.state.loaded:
            self.summary[:] = [pn.pane.Markdown("No file loaded.")]
            return
        scan = self._scan_range()
        try:
            with open_project_file(self.state.file_path) as reader:
                self.infos = inspect_metadata(reader, scan)
        except Exception as exc:
            self._show_message(f"Could not read the metadata: {exc}", "danger")
            return
        self.message.visible = False
        rows = []
        for info in self.infos:
            layout = info.layout
            problem = layout_problem(layout, "SboxOutput", range(16))
            rows.append(
                {
                    "field": info.name,
                    "stored as": layout.stored_name if layout.stored_name != info.name else "",
                    "per trace": "1 value"
                    if not layout.shape
                    else f"{layout.width} values"
                    if len(layout.shape) == 1
                    else " × ".join(map(str, layout.shape)),
                    "type": str(layout.dtype),
                    "range": ""
                    if info.minimum is None
                    else f"{info.minimum:g} – {info.maximum:g}",
                    "varying columns": describe_columns(info.varying_columns, layout.width),
                    "distinct rows": "" if info.distinct is None else f"{info.distinct:,}",
                    "known data (16 bytes)": "yes" if problem is None else f"no: {problem}",
                }
            )
        whole = scan == Range(0, self.state.trace_count)
        scope = (
            f"all {scan.count:,} traces"
            if whole
            else f"traces {scan.start:,}–{scan.end:,} of {self.state.trace_count:,}"
        )
        self.summary[:] = [
            pn.pane.Markdown(
                f"Statistics over {scope}. *Varying columns* change between "
                "traces (random or chosen); the others are fixed. One distinct row "
                "means the field is constant. Fields of bytes with enough columns "
                "can be picked as **Known data** in the CPA and SNR tabs."
            ),
            pn.pane.DataFrame(pd.DataFrame(rows), index=False, sizing_mode="stretch_width"),
        ]

    def show_values(self, event=None) -> None:
        if not self.state.loaded:
            self.values[:] = []
            return
        n = self.state.trace_count
        start = min(self.view_start.value, max(n - 1, 0))
        shown = Range(start, min(n, start + self.view_count.value))
        try:
            with open_project_file(self.state.file_path) as reader:
                table = {"trace": list(range(shown.start, shown.end))}
                for name in reader.metadata_names:
                    table[name] = format_values(reader.get_metadata(name, shown))
        except Exception as exc:
            self._show_message(f"Could not read the metadata: {exc}", "danger")
            return
        self.values[:] = [
            pn.pane.DataFrame(pd.DataFrame(table), index=False, sizing_mode="stretch_width")
        ]

    def _show_message(self, text: str, kind: str) -> None:
        self.message.object = text
        self.message.alert_type = kind
        self.message.visible = True

    def __panel__(self):
        return pn.Column(
            pn.Row(self.scan_start, self.scan_count, self.scan_button),
            self.message,
            self.summary,
            pn.pane.Markdown("**Values per trace** (bytes in hex)"),
            pn.Row(self.view_start, self.view_count),
            self.values,
            sizing_mode="stretch_width",
        )


# ---------------------------------------------------------------------- #
# Trace viewer
# ---------------------------------------------------------------------- #
class TracePreview(pn.viewable.Viewer):
    """Overlay or stack a few traces; zoom with the wheel or box zoom.

    With ``select=None`` (the Traces tab) the sample boxes choose which part
    of the traces to read. With ``select`` set to an analysis tab's
    ``RangeInputs``, whole traces are shown and the analysis sample range is
    a shaded band: drag on the plot to draw it, drag its edges to adjust it.
    The band and the First/End sample boxes stay in sync both ways.
    """

    select_help = (
        "**Drag on the plot to select the samples to analyse**; drag the edges "
        "of the orange band to adjust it. Scroll to zoom, or pick another tool "
        "(pan, box zoom) from the toolbar."
    )

    def __init__(self, state: ProjectState, select: "RangeInputs | None" = None, **params):
        super().__init__(**params)
        self.state = state
        self.select = select
        self.ranges = RangeInputs(state, with_traces=False) if select is None else None
        self.first_trace = pn.widgets.IntInput(label="First trace", value=0, start=0, width=110)
        self.trace_count = pn.widgets.IntInput(
            label="Number of traces", value=10, start=1, end=MAX_VIEW_TRACES, width=130
        )
        self.mode = pn.widgets.RadioButtonGroup(
            label="Mode", options={"Overlay": "overlay", "Stacked": "stacked"}, value="overlay"
        )
        self.show_mean = pn.widgets.Checkbox(label="Show mean (overlay)", value=False)
        self.plot_button = pn.widgets.Button(label="Plot", color="primary", width=100)
        self.whole_button = pn.widgets.Button(label="Select all samples", width=150)
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")
        self.plot = pn.pane.Bokeh(
            sizing_mode="stretch_width", min_height=500 if select is None else 380
        )
        self.lines = None
        self.selector: RangeSelector | None = None

        self._traces = None  # array, or None when reading from the file
        self._file_sources: dict[bool, FileTraceSource] = {}
        self._indices: list[int] = []
        self._sample_start = 0
        self.long_note = pn.pane.Markdown(margin=(0, 10))

        self.plot_button.on_click(self._on_plot)
        self.whole_button.on_click(self._select_all)
        # Changing the look only re-draws, it doesn't re-read the file
        self.mode.param.watch(self._redraw, "value")
        self.show_mean.param.watch(self._redraw, "value")
        if select is not None:
            select.sample_start.param.watch(self._on_boxes, "value")
            select.sample_end.param.watch(self._on_boxes, "value")
        # Show the first traces as soon as a file is loaded
        state.param.watch(self._on_plot, "file_path")
        # Entering a sample rate or trigger time relabels the time axis
        state.param.watch(self._on_timing, ["horiz_interval", "time_origin"])
        if state.loaded:
            self._on_plot()

    # -- reading --------------------------------------------------------- #
    def _read_window(self) -> Range:
        if self.select is not None:
            return Range(0, self.state.sample_count)
        _, sample_range = self.ranges.ranges()
        sample_range = sample_range or Range(0, self.state.sample_count)
        if not sample_range.is_valid or sample_range.end > self.state.sample_count:
            raise ValueError(f"Invalid sample range {sample_range.as_tuple}.")
        return sample_range

    def _on_plot(self, event=None) -> None:
        try:
            _require_file(self.state)
            first = self.first_trace.value
            last = min(first + self.trace_count.value, self.state.trace_count)
            if first >= last:
                raise ValueError(f"First trace must be below {self.state.trace_count}.")
            sample_range = self._read_window()
            trace_range = Range(first, last)
            in_memory = trace_range.count * sample_range.count <= PREVIEW_IN_MEMORY_VALUES
            if in_memory:
                with open_project_file(self.state.file_path) as reader:
                    traces = np.asarray(
                        reader.get_batch(trace_range, sample_range=sample_range).traces
                    )
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return

        self.message.visible = False
        self._indices = list(range(first, last))
        self._sample_start = sample_range.start
        if in_memory:
            self._traces = traces
            self._file_sources = {}
            self.long_note.object = ""
        else:
            self._traces = None
            self._file_sources = {
                with_mean: FileTraceSource(
                    self.state.file_path, trace_range, sample_range, with_mean=with_mean
                )
                for with_mean in (False, True)
            }
            self.long_note.object = (
                f"Long record ({sample_range.count:,} samples): showing the min/max "
                "envelope; zoom in to read full detail from the file."
            )
        self._redraw()

    # -- drawing --------------------------------------------------------- #
    def _redraw(self, event=None) -> None:
        if self._traces is not None:
            data = self._traces
        elif self._file_sources:
            data = self._file_sources[self.show_mean.value and self.mode.value == "overlay"]
        else:
            return
        y_label = "Volts" if self.state.is_raw else "Amplitude"
        fig, self.lines = trace_figure(
            data,
            self._indices,
            self._sample_start,
            mode=self.mode.value,
            show_mean=self.show_mean.value,
            y_label=y_label,
            height=500 if self.select is None else 380,
            time_axis=self.state.time_axis(),
        )
        self.selector = None
        if self.select is not None:
            start, end = self._selected_samples()
            self.selector = RangeSelector(fig, self.lines.renderer, start, end)
            self.selector.on_change(self._on_band)
        self.plot.object = fig

    def _on_timing(self, *events) -> None:
        if self.state.loaded:
            self._redraw()

    # -- selection ------------------------------------------------------- #
    def _selected_samples(self) -> tuple[int, int]:
        start, end = self.select.sample_start.value, self.select.sample_end.value
        if end <= start:
            start, end = 0, self.state.sample_count
        return start, end

    def _on_band(self, start: int, end: int) -> None:
        self.select.sample_start.value = start
        self.select.sample_end.value = end

    def _on_boxes(self, event=None) -> None:
        if self.selector is not None:
            self.selector.set(*self._selected_samples())

    def _select_all(self, event=None) -> None:
        if self.select is not None:
            self.select.sample_start.value = 0
            self.select.sample_end.value = self.state.sample_count

    def _show_message(self, text: str, kind: str) -> None:
        self.message.object = text
        self.message.alert_type = kind
        self.message.visible = True

    def controls(self):
        widgets = [self.first_trace, self.trace_count]
        if self.ranges is not None:
            widgets.append(self.ranges.row())
        widgets += [pn.Column(self.mode, self.show_mean), self.plot_button]
        if self.select is not None:
            widgets.append(self.whole_button)
        return pn.FlexBox(*widgets, align_items="flex-end", sizing_mode="stretch_width")

    def __panel__(self):
        help_text = (
            "Overlay traces to see noise and smearing, or stack them to follow "
            "shifts from trace to trace. Scroll to zoom the time axis, drag to "
            "box-zoom, use the toolbar to pan or reset."
            if self.select is None
            else self.select_help
        )
        return pn.Column(
            pn.pane.Markdown(help_text),
            self.controls(),
            self.message,
            self.long_note,
            self.plot,
            sizing_mode="stretch_width",
        )


class TraceViewer(TracePreview):
    """The Traces tab: browse traces without an analysis range."""

    def __init__(self, state: ProjectState, **params):
        super().__init__(state, select=None, **params)


# ---------------------------------------------------------------------- #
# Analysis tabs
# ---------------------------------------------------------------------- #
def format_duration(seconds: float) -> str:
    """``75`` -> ``"1:15"``, ``3725`` -> ``"1:02:05"``."""
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def progress_status(fraction: float, elapsed: float) -> str:
    """Percent done, elapsed time and ETA (extrapolated from the rate so far)."""
    text = f"{fraction:.0%} · elapsed {format_duration(elapsed)}"
    if fraction <= 0:
        return text + " · ETA estimating…"
    remaining = elapsed * (1 - fraction) / fraction
    return text + f" · ETA {format_duration(remaining)}"


DISPLAY_NAMES = {
    "tvla": "TVLA",
    "cpa": "CPA",
    "snr": "SNR",
    "chosen": "Chosen-input attack",
    "resync": "Resync",
    "slice": "Slice",
    "elastic": "Elastic alignment",
    "filter": "Filter",
}


class AnalysisTab(pn.viewable.Viewer):
    """Common run/cancel/progress, config and results save/load, notebook export."""

    analysis_name = ""

    @property
    def display_name(self) -> str:
        """The kind of analysis, as notifications name it."""
        return DISPLAY_NAMES[self.analysis_name]

    config_type: type[AnalysisConfig] = AnalysisConfig
    saves_results = True  # False for tabs whose output is a file of their own
    preview_title = "Traces: select the sample range"

    def __init__(self, state: ProjectState, **params):
        super().__init__(**params)
        self.state = state
        self.report = None  # last successful report, for notebook users

        self.ranges = RangeInputs(state)
        self.preview = TracePreview(state, select=self.ranges)
        self.batch_size = pn.widgets.IntInput(label="Batch size", value=200, start=1, width=110)

        self.run_button = pn.widgets.Button(label="Run", color="primary", width=100)
        self.cancel_button = pn.widgets.Button(label="Cancel", disabled=True, width=100)
        self.progress = pn.indicators.Progress(
            value=0, max=1000, visible=False, sizing_mode="stretch_width", bar_color="primary"
        )
        self.progress_text = pn.pane.Markdown(visible=False, margin=(0, 10))
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")
        self.notification_note = pn.pane.Alert(
            alert_type="warning", visible=False, sizing_mode="stretch_width"
        )

        self.save_config = pn.widgets.FileDownload(
            callback=self._config_file,
            filename=f"{self.analysis_name}.json",
            label="Save config",
            color="light",
            width=160,
        )
        self.export_notebook = pn.widgets.FileDownload(
            callback=self._notebook_file,
            filename=f"{self.analysis_name}.ipynb",
            label="Open as notebook",
            color="light",
            width=160,
        )
        self.load_config = pn.widgets.FileInput(
            label="Load config", accept=".json", multiple=False, width=240
        )

        self.results = pn.Column(sizing_mode="stretch_width")

        # Results are saved/loaded by path on this machine (the app runs
        # locally); browser up/downloads can't handle files this large.
        self.results_path = pn.widgets.TextInput(
            label="Results file (.h5)",
            placeholder="/path/to/results.h5",
            sizing_mode="stretch_width",
            min_width=300,
        )
        self.save_results = pn.widgets.Button(
            label="Save results", width=130, align="end", disabled=True
        )
        self.load_results = pn.widgets.Button(label="Load results", width=130, align="end")
        self.browse_results = pn.widgets.Button(
            label="Browse…", width=100, align="end",
            description="Choose a saved results file and load it",
        )
        self.save_results_as = pn.widgets.Button(
            label="Save as…", width=110, align="end", disabled=True,
            description="Choose where to save the results",
        )
        self.results_browser = FolderBrowser(
            on_pick=self._on_results_picked, suffixes=RESULTS_SUFFIXES, kind="results"
        )
        self.close_results_browser = pn.widgets.Button(label="Close", width=100)
        self.close_results_browser.on_click(self._toggle_results_browser)
        self.results_browser_panel = pn.Column(
            self.results_browser,
            self.close_results_browser,
            visible=False,
            sizing_mode="stretch_width",
        )
        self.browse_results.on_click(self._on_browse_results)
        self.save_results_as.on_click(self._on_save_results_as)
        # the path follows the file and the analysis until the user names one
        self._results_path_auto = True
        self._setting_results_path = False
        self._report_path = ""  # where the shown report belongs
        self.results_path.param.watch(self._on_results_path_edited, "value")
        self.save_results.on_click(self._on_save_results)
        self.load_results.on_click(self._on_load_results)
        state.param.watch(self._on_file_for_results, "file_path")
        self._on_file_for_results()

        self._cancel = threading.Event()
        self._fraction = 0.0
        self._started = 0.0
        self._poller = None

        self.memory_note = pn.pane.Markdown(margin=(0, 10))
        for widget in [
            self.ranges.trace_start,
            self.ranges.trace_end,
            self.ranges.sample_start,
            self.ranges.sample_end,
            self.batch_size,
            *self.memory_widgets(),
        ]:
            widget.param.watch(self._update_memory_note, "value")
        state.param.watch(self._update_memory_note, "file_path")

        self.run_button.on_click(self._on_run)
        self.cancel_button.on_click(self._on_cancel)
        self.load_config.param.watch(self._on_config_upload, "value")

    # -- to implement ---------------------------------------------------- #
    def build_config(self, **common) -> AnalysisConfig:
        raise NotImplementedError

    def apply_config(self, config: AnalysisConfig) -> None:
        raise NotImplementedError

    def run_analysis(self, config, on_progress):
        raise NotImplementedError

    def show_report(self, report) -> None:
        raise NotImplementedError

    def option_widgets(self) -> list:
        raise NotImplementedError

    # -- config ---------------------------------------------------------- #
    def _build_from_widgets(self) -> AnalysisConfig:
        _require_file(self.state)
        trace_range, sample_range = self.ranges.ranges()
        config = self.build_config(
            file_path=self.state.file_path,
            trace_range=trace_range,
            sample_range=sample_range,
            batch_size=self.batch_size.value,
        )
        config.resolve_ranges(self.state.trace_count, self.state.sample_count)
        return config

    def config_from_widgets(self) -> AnalysisConfig:
        return self._build_from_widgets()

    def memory_widgets(self) -> list:
        """Widgets whose values change the memory a run needs."""
        return []

    def _update_memory_note(self, event=None) -> None:
        try:
            config = self._build_from_widgets()
            estimate = estimate_memory(config, self.state.trace_count, self.state.sample_count)
        except Exception:
            self.memory_note.object = ""
            return
        self.memory_note.object = f"Memory ≈ {memory.format_bytes(estimate.total)}"

    def set_config(self, config: AnalysisConfig) -> None:
        """Fill the form from a config, loading its trace file if needed."""
        if not isinstance(config, self.config_type):
            raise ValueError(
                f"This is a {config.ANALYSIS} config; open it in the "
                f"{config.ANALYSIS.upper()} tab."
            )
        if config.file_path != self.state.file_path:
            self.state.load(config.file_path)
        self.ranges.apply(config.trace_range, config.sample_range)
        self.batch_size.value = config.batch_size
        self.apply_config(config)

    def _on_config_upload(self, event) -> None:
        if not event.new:
            return
        try:
            self.set_config(config_from_json(event.new.decode()))
        except Exception as exc:
            self._show_message(f"Could not load config: {exc}", "danger")
        else:
            self._show_message("Config loaded.", "success")

    def _download_name(self, suffix: str) -> str:
        stem = Path(self.state.file_path).stem or "scapyter"
        return f"{stem}_{self.analysis_name}.{suffix}"

    def _config_file(self):
        try:
            config = self.config_from_widgets()
        except ValueError as exc:
            self._show_message(str(exc), "danger")
            raise
        self.save_config.filename = self._download_name("json")
        return io.StringIO(config.to_json() + "\n")

    def _notebook_file(self):
        try:
            config = self.config_from_widgets()
        except ValueError as exc:
            self._show_message(str(exc), "danger")
            raise
        self.export_notebook.filename = self._download_name("ipynb")
        return io.BytesIO(notebook_to_bytes(config_to_notebook(config)))

    # -- results --------------------------------------------------------- #
    def default_results_path(self) -> str:
        """Named after the analysis that was run; before that, after the file."""
        if self._report_path:
            return self._report_path
        if not self.state.loaded:
            return ""
        trace_file = Path(self.state.file_path)
        return str(trace_file.with_name(f"{trace_file.stem}_{self.analysis_name}_results.h5"))

    def _name_results(self, config: AnalysisConfig, name: str) -> None:
        """Suggest ``name``, next to the trace file, for a finished run. An
        existing file is not suggested, so earlier results are kept."""
        path = Path(config.file_path).expanduser().with_name(name)
        self._report_path = str(free_path(path))
        if self._results_path_auto:
            self._set_results_path(self._report_path)

    def _set_results_path(self, path: str) -> None:
        self._setting_results_path = True
        try:
            self.results_path.value = path
        finally:
            self._setting_results_path = False

    def _on_results_path_edited(self, event) -> None:
        if not self._setting_results_path:
            self._results_path_auto = not event.new.strip()

    def _on_file_for_results(self, event=None) -> None:
        if self._results_path_auto:
            self._set_results_path(self.default_results_path())

    def _on_save_results(self, event=None) -> None:
        if self.report is None:
            self._show_message("Run the analysis (or load results) first.", "warning")
            return
        path = self.results_path.value.strip()
        if not path:
            self._show_message("Enter a file name for the results.", "danger")
            return
        try:
            existed = Path(path).expanduser().exists()
            saved = save_report(self.report, path)
        except Exception as exc:
            self._show_message(f"Could not save results: {exc}", "danger")
            return
        size = memory.format_bytes(saved.stat().st_size)
        note = " (replaced the existing file)" if existed else ""
        self._show_message(f"Results saved to `{saved}` ({size}){note}.", "success")

    def _results_start(self) -> str:
        return self.results_path.value.strip() or self.default_results_path() or str(Path.cwd())

    async def _on_browse_results(self, event=None) -> None:
        """Pick a saved results file (desktop dialog, else in-app browser) and load it."""
        if self.results_browser_panel.visible:
            self._toggle_results_browser()
            return
        self.browse_results.disabled = True
        try:
            path = await pick_file(
                "open", "Load results", self._results_start(), RESULTS_FILE_TYPES,
                fallback=self._toggle_results_browser,
            )
        finally:
            self.browse_results.disabled = False
        if path:
            self._on_results_picked(path)

    def _toggle_results_browser(self, event=None) -> None:
        showing = not self.results_browser_panel.visible
        if showing:
            start = Path(self._results_start()).expanduser()
            folder = start if start.is_dir() else start.parent
            if folder.is_dir():
                self.results_browser.open_folder(folder)
        self.results_browser_panel.visible = showing

    def _on_results_picked(self, path: str) -> None:
        self.results_browser_panel.visible = False
        self._results_path_auto = False
        self._set_results_path(path)
        self._on_load_results()

    async def _on_save_results_as(self, event=None) -> None:
        if self.report is None:
            self._show_message("Run the analysis (or load results) first.", "warning")
            return
        self.save_results_as.disabled = True
        try:
            path = await pick_file(
                "save", "Save results", self._results_start(), RESULTS_FILE_TYPES,
                fallback=lambda: self._show_message(
                    "No file dialog is available here: type the file name in "
                    "“Results file” and press Save results.",
                    "info",
                ),
            )
        finally:
            self.save_results_as.disabled = False
        if path:
            if not Path(path).suffix:
                path += ".h5"
            if path != self._report_path:  # else the suggestion was accepted
                self._results_path_auto = False
            self._set_results_path(path)
            self._on_save_results()

    def _on_load_results(self, event=None) -> None:
        path = self.results_path.value.strip()
        if not path:
            self._show_message("Enter the results file to load.", "danger")
            return
        try:
            report = load_report(path)
        except Exception as exc:
            self._show_message(f"Could not load results: {exc}", "danger")
            return
        self.show_loaded_report(report, path)

    def show_loaded_report(self, report, path: str) -> None:
        """Show ``report`` and fill the form with its config.

        The form (and the loaded trace file) follow the config when its trace
        file is available; the results are shown either way, since they don't
        need the traces.
        """
        config = report.config
        if not isinstance(config, self.config_type):
            self._show_message(
                f"This file holds {config.ANALYSIS.upper()} results; load it in the "
                f"{config.ANALYSIS.upper()} tab.",
                "danger",
            )
            return
        note = ""
        if Path(config.file_path).exists():
            try:
                self.set_config(config)
            except Exception as exc:
                note = f" The settings could not be applied to the form: {exc}"
        else:
            note = (
                f" Its trace file `{config.file_path}` was not found, so the form "
                "was left unchanged."
            )
        self.report = report
        self.results.clear()
        self.show_report(report)
        self.save_results.disabled = False
        self.save_results_as.disabled = False
        # the next run gets a name of its own, so it can't replace this file
        self._report_path = path
        self._results_path_auto = True
        self._set_results_path(path)
        self._show_message(f"Loaded results from `{path}`.{note}", "warning" if note else "success")

    # -- running --------------------------------------------------------- #
    def _on_progress(self, done: int, total: int) -> None:
        # Called from the worker thread; only touches plain attributes.
        if self._cancel.is_set():
            raise AnalysisCancelled()
        self._fraction = done / total if total else 1.0

    def _sync_progress(self) -> None:
        fraction = self._fraction
        self.progress.value = int(fraction * self.progress.max)
        self.progress_text.object = progress_status(fraction, time.monotonic() - self._started)

    def _on_cancel(self, event=None) -> None:
        self._cancel.set()
        self.cancel_button.disabled = True

    def _set_running(self, running: bool) -> None:
        self.run_button.disabled = running
        self.cancel_button.disabled = not running
        self.progress.visible = running
        self.progress_text.visible = running
        if running:
            self.progress.value = 0
            self.progress_text.object = progress_status(0.0, 0.0)

    async def _on_run(self, event=None) -> None:
        try:
            config = self.config_from_widgets()
        except ValueError as exc:
            self._show_message(str(exc), "danger")
            return
        self.results.clear()
        name = results_name(config, self.state.trace_count, self.state.sample_count)

        def done(report) -> None:
            self._name_results(config, name)
            self._on_report(report)

        await self.run_job(
            f"Running {self.analysis_name.upper()}…",
            lambda on_progress: self.run_analysis(config, on_progress),
            done,
        )

    def _on_report(self, report) -> None:
        self.report = report
        self.message.visible = False
        self.save_results.disabled = False
        self.save_results_as.disabled = False
        self.show_report(report)

    def _reported(self, job, name: str):
        """``job``, sending a notification when it finishes or fails (not when it
        is cancelled). This happens in the worker thread, so it does not need the
        page to be open still."""
        document = pn.state.curdoc

        def show_problem(reason: str) -> None:  # called from another thread
            def show() -> None:
                self.notification_note.object = f"No notification was sent: {reason}."
                self.notification_note.visible = True

            if document is not None and document.session_context is not None:
                document.add_next_tick_callback(show)
            else:
                show()

        def run(on_progress):
            started = time.monotonic()
            failed = True
            try:
                result = job(on_progress)
                failed = False
                return result
            except AnalysisCancelled:
                failed = None
                raise
            finally:
                if failed is not None:
                    notify_run(
                        load_settings(), name, time.monotonic() - started, failed, show_problem
                    )

        return run

    async def run_job(self, label: str, job, on_success, name: str | None = None) -> None:
        """Run ``job(on_progress)`` in a worker thread with the progress bar
        and Cancel button, then ``on_success(result)``. ``name`` is what a
        notification calls it; it must not hold file names or other user data."""
        self.notification_note.visible = False
        self._cancel.clear()
        self._fraction = 0.0
        self._started = time.monotonic()
        self._set_running(True)
        self._show_message(label, "info")
        try:
            self._poller = pn.state.add_periodic_callback(self._sync_progress, PROGRESS_POLL_MS)
        except Exception:
            self._poller = None

        try:
            result = await asyncio.to_thread(
                self._reported(job, name or self.display_name), self._on_progress
            )
        except AnalysisCancelled:
            self._show_message("Cancelled.", "warning")
        except Exception as exc:
            self._show_message(f"{type(exc).__name__}: {exc}", "danger")
        else:
            on_success(result)
        finally:
            if self._poller is not None:
                self._poller.stop()
                self._poller = None
            self._set_running(False)

    def _show_message(self, text: str, kind: str) -> None:
        self.message.object = text
        self.message.alert_type = kind
        self.message.visible = True

    def extra_sections(self) -> list:
        """Tab-specific sections shown between the options and Run."""
        return []

    def __panel__(self):
        return pn.Column(
            pn.Card(
                self.preview,
                title=self.preview_title,
                collapsible=True,
                sizing_mode="stretch_width",
            ),
            pn.FlexBox(self.ranges.row(), self.batch_size, sizing_mode="stretch_width"),
            pn.FlexBox(*self.option_widgets(), sizing_mode="stretch_width"),
            *self.extra_sections(),
            pn.Row(
                self.run_button,
                self.cancel_button,
                pn.Spacer(width=20),
                self.save_config,
                self.export_notebook,
                self.load_config,
                align="end",
            ),
            self.memory_note,
            self.progress,
            self.progress_text,
            self.message,
            self.notification_note,
            *([self.results_row()] if self.saves_results else []),
            self.results,
            sizing_mode="stretch_width",
        )

    def results_row(self):
        return pn.Column(
            pn.Row(
                self.results_path,
                self.browse_results,
                self.load_results,
                self.save_results,
                self.save_results_as,
                sizing_mode="stretch_width",
            ),
            self.results_browser_panel,
            sizing_mode="stretch_width",
        )


class TvlaTab(AnalysisTab):
    analysis_name = "tvla"
    config_type = TvlaConfig

    def __init__(self, state: ProjectState, **params):
        self.group_field = pn.widgets.Select(label="Group by", options=["plaintext"], width=150)
        self.fixed_value = pn.widgets.TextInput(
            label="Fixed value (hex)", placeholder="auto-detect", width=280
        )
        self.threshold = pn.widgets.FloatInput(label="|t| threshold", value=4.5, start=0.1, width=110)
        self.step_size = pn.widgets.IntInput(
            label="Progressive step (0 = off)",
            value=0,
            start=0,
            width=190,
            description="Also compute the t-test after every N traces and plot max |t| "
            "against the number of traces",
        )
        super().__init__(state, **params)
        state.param.watch(self._on_fields, "metadata_fields")
        self._on_fields()

    def _on_fields(self, event=None) -> None:
        fields = self.state.metadata_fields or ["plaintext"]
        self.group_field.options = fields
        if self.group_field.value not in fields:
            self.group_field.value = "plaintext" if "plaintext" in fields else fields[0]

    def option_widgets(self):
        return [self.group_field, self.fixed_value, self.threshold, self.step_size]

    def memory_widgets(self):
        return [self.step_size]

    def build_config(self, **common) -> TvlaConfig:
        return TvlaConfig(
            **common,
            group_field=self.group_field.value,
            fixed_value=self.fixed_value.value.strip() or None,
            threshold=self.threshold.value,
            step_size=self.step_size.value or None,
        )

    def apply_config(self, config: TvlaConfig) -> None:
        self.step_size.value = config.step_size or 0
        self.group_field.value = config.group_field
        self.fixed_value.value = config.fixed_value or ""
        self.threshold.value = config.threshold

    def run_analysis(self, config, on_progress) -> TvlaReport:
        return run_tvla(config, on_progress=on_progress)

    def show_report(self, report: TvlaReport) -> None:
        result = report.result
        leaking = report.leaking_samples
        verdict = (
            "✅ **No leakage detected**"
            if report.passed
            else f"⚠️ **Leakage detected** at {len(leaking):,} samples (first at {leaking[0]})"
        )
        summary = pn.pane.Markdown(
            f"{verdict} · max |t| = {report.max_abs_t:.2f} · threshold ±{report.config.threshold} · "
            f"traces {result.trace_start}–{result.trace_end}"
        )
        first = report.first_leaking_step
        if first is not None:
            summary.object += f" · first above the threshold at {first.trace_count:,} traces"
        fig, _ = tvla_figure(
            result.t_scores,
            result.sample_start,
            report.config.threshold,
            time_axis=self.state.time_axis(),
        )
        figures = [fig]
        if report.progression:
            figures.append(
                tvla_progression_figure(
                    [step.trace_count for step in report.progression],
                    [step.max_abs_t for step in report.progression],
                    report.config.threshold,
                )
            )
        self.results[:] = [
            summary,
            *(pn.pane.Bokeh(f, sizing_mode="stretch_width") for f in figures),
        ]


class KeyRecoveryView:
    """Recovered key, rank table and per-byte plots for CPA-style reports."""

    def __init__(self, state: ProjectState | None = None):
        self.state = state
        self.byte_select = pn.widgets.Select(label="Show byte", options=[], width=120)
        self.previous_byte = pn.widgets.Button(
            label="◀", width=45, align="end", description="Previous byte"
        )
        self.next_byte = pn.widgets.Button(
            label="▶", width=45, align="end", description="Next byte"
        )
        self.layout = pn.widgets.RadioButtonGroup(
            options={"Single byte": "single", "Stacked (all bytes)": "stacked"},
            value="single",
            align="end",
        )
        self.detail = pn.Column(sizing_mode="stretch_width")
        self.report: KeyRecoveryReport | None = None
        self.byte_select.param.watch(self._show_byte, "value")
        self.previous_byte.on_click(lambda event: self.step_byte(-1))
        self.next_byte.on_click(lambda event: self.step_byte(1))
        self.layout.param.watch(self._show_byte, "value")

    def controls(self):
        return pn.Row(self.previous_byte, self.byte_select, self.next_byte, self.layout)

    def step_byte(self, step: int) -> None:
        """Show the previous (-1) or next (+1) byte of the report."""
        options = list(self.byte_select.options)
        if not options or self.byte_select.value not in options:
            return
        i = options.index(self.byte_select.value) + step
        if 0 <= i < len(options):
            self.byte_select.value = options[i]

    def _update_navigation(self) -> None:
        options = list(self.byte_select.options)
        single = self.layout.value == "single"
        i = options.index(self.byte_select.value) if self.byte_select.value in options else -1
        for widget in (self.previous_byte, self.byte_select, self.next_byte):
            widget.visible = single
        self.previous_byte.disabled = i <= 0
        self.next_byte.disabled = i < 0 or i >= len(options) - 1

    def _time_axis(self):
        return self.state.time_axis() if self.state is not None else None

    def show(self, report: KeyRecoveryReport, extra_summary: str = "") -> list:
        self.report = report
        options = sorted(r.byte_index for r in report.results)
        keep = self.byte_select.value if self.byte_select.value in options else options[0]
        self.byte_select.options = options
        if self.byte_select.value == keep:
            self._show_byte()
        else:
            self.byte_select.value = keep
        summary = key_summary(report) + (f"  \n{extra_summary}" if extra_summary else "")
        return [
            pn.pane.Markdown(summary),
            pn.pane.DataFrame(rank_table(report), index=False, sizing_mode="stretch_width"),
            self.controls(),
            self.detail,
        ]

    def _show_byte(self, event=None) -> None:
        self._update_navigation()
        report = self.report
        if report is None:
            return
        if self.layout.value == "stacked":
            self._show_stacked()
            return
        if self.byte_select.value is None:
            return
        result = report.result_for(self.byte_select.value)
        key = report.expected_key
        known = None if key is None else key[result.byte_index]
        best = ranked_candidates(result)[0][0]

        corr_fig, _ = correlation_figure(
            result.corr_matrix,
            list(result.key_candidates),
            report.sample_start,
            best_key=best,
            known_key=known,
            time_axis=self._time_axis(),
        )
        corr_fig.title.text = f"{report.score_label} vs sample"
        corr_fig.yaxis.axis_label = report.score_label
        peak_fig = peak_correlation_figure(
            report.peak_correlations(result.byte_index),
            list(result.key_candidates),
            best_key=best,
            known_key=known,
        )
        peak_fig.title.text = f"Peak {report.score_label} per key guess"
        peak_fig.yaxis.axis_label = f"max {report.score_label}"
        legend = "red = best guess" + (", green = known key" if known is not None else "")
        self.detail[:] = [
            pn.pane.Markdown(f"Byte {result.byte_index}: {legend}"),
            pn.pane.Bokeh(corr_fig, sizing_mode="stretch_width"),
            pn.pane.Bokeh(peak_fig, sizing_mode="stretch_width"),
        ]

    def _show_stacked(self) -> None:
        report = self.report
        key = report.expected_key
        rows = []
        for result in sorted(report.results, key=lambda r: r.byte_index):
            rows.append(
                dict(
                    byte=result.byte_index,
                    corr_matrix=result.corr_matrix,
                    key_candidates=list(result.key_candidates),
                    best_key=ranked_candidates(result)[0][0],
                    known_key=None if key is None else key[result.byte_index],
                )
            )
        fig, _ = correlation_stack_figure(
            rows, report.sample_start, score_label=report.score_label, time_axis=self._time_axis()
        )
        legend = "red = best guess, grey = range of the other guesses" + (
            ", green = known key (when not the best)" if key is not None else ""
        )
        self.detail[:] = [
            pn.pane.Markdown(f"All {len(rows)} bytes on one scale: {legend}"),
            pn.pane.Bokeh(fig, sizing_mode="stretch_width"),
        ]


def key_summary(report: KeyRecoveryReport) -> str:
    recovered = report.recovered_bytes
    key_hex = " ".join(f"{recovered[b]:02X}" if b in recovered else "··" for b in range(16))
    text = f"**Recovered key:** `{key_hex}`"
    ranks = report.known_key_ranks
    if ranks is not None:
        correct = sum(1 for r in ranks.values() if r == 0)
        text += f" · {correct}/{len(ranks)} bytes match the known key"
    return text


def rank_table(report: KeyRecoveryReport, top_n: int = 3) -> pd.DataFrame:
    key = report.expected_key
    ranks = report.known_key_ranks
    traces = {}
    for group in getattr(report, "groups", ()):
        for b in group.byte_locations:
            traces[b] = f"{group.trace_range.start}–{group.trace_range.end}"
    rows = []
    for result in sorted(report.results, key=lambda r: r.byte_index):
        ranked = ranked_candidates(result)
        row = {"byte": result.byte_index}
        if traces:
            row["traces"] = traces.get(result.byte_index, "")
        for i, (candidate, score) in enumerate(ranked[:top_n], start=1):
            row[f"#{i}"] = f"{candidate:02X} ({score:.3f})"
        if isinstance(result, BivariateByteResult):
            best = list(result.key_candidates).index(ranked[0][0])
            pair = result.best_pair(best, report.sample_start)
            row["samples of #1"] = f"{pair[0]} × {pair[1]}"
        if len(ranked) > 1 and ranked[1][1] > 0:
            row["margin"] = round(ranked[0][1] / ranked[1][1], 3)
        if key is not None:
            row["known"] = f"{key[result.byte_index]:02X}"
            row["rank"] = ranks[result.byte_index]
        rows.append(row)
    return pd.DataFrame(rows)


class KnownKeyRedraw:
    """For key-recovery tabs: a known key entered after a run is applied
    to the shown results (rank table, green line), with no need to run again."""

    def watch_known_key(self) -> None:
        self.known_key.text.param.watch(self._on_known_key, "value")

    def _on_known_key(self, event=None) -> None:
        report = self.report
        if report is None or self.known_key.value == report.config.known_key:
            return
        if KeyGuessSpec.parse(report.config.key_guesses).needs_known_key:
            self._show_message(
                "These results only tried key guesses around the previous known key; "
                "run again to use the new one.",
                "warning",
            )
            return
        try:
            updated = replace(report, config=replace(report.config, known_key=self.known_key.value))
            updated.known_key_ranks  # a key of the wrong length fails here
        except Exception as exc:
            self._show_message(f"Known key not applied to the results: {exc}", "warning")
            return
        self.message.visible = False
        self.report = updated
        self.show_report(updated)


BIVARIATE = "bivariate"  # in the Order dropdown: order 2 with a second window


class CpaTab(KnownKeyRedraw, AnalysisTab):
    analysis_name = "cpa"
    config_type = CpaConfig

    def __init__(self, state: ProjectState, **params):
        self.target = pn.widgets.Select(
            label="Target", options=target_options(include_keyed=True), value="SboxOutput", width=300
        )
        self.leakage_function = pn.widgets.Select(
            label="Leakage model", options=list(LEAKAGE_FUNCTIONS), value="HammingWeight", width=150
        )
        self.order = pn.widgets.Select(
            label="Order",
            options={
                "First order": 1,
                "Second order (univariate)": 2,
                "Second order (bivariate)": BIVARIATE,
            },
            value=1,
            width=210,
            description=(
                "First order: correlate with the samples. Second order is for masked "
                "cards and needs many more traces, captured without averaging. "
                "Univariate: both shares handled at the same time. Bivariate: shares "
                "handled at different times; combines every sample of the sample "
                "range with every sample of a second window, so keep both small."
            ),
        )
        self.window2_start = pn.widgets.IntInput(label="Window 2 start", value=0, start=0, width=120)
        self.window2_end = pn.widgets.IntInput(label="Window 2 end", value=0, start=0, width=120)
        self.window2_from_range = pn.widgets.Button(
            label="Use sample range", width=150, align="end",
            description="Copy the sample range selected above to window 2; then select "
            "the first window as the sample range",
        )
        self.window2_from_range.on_click(self._copy_window2)
        self.compute_on = pn.widgets.Select(
            label="Compute on",
            options={"Automatic": "auto", "GPU": "gpu", "CPU": "cpu"},
            value="auto",
            width=130,
            description=(
                "Bivariate CPA only. Automatic uses the GPU for large window pairs. "
                "The GPU needs PyTorch with CUDA; without it the CPU is used."
            ),
        )
        self.order.param.watch(self._sync_window2, "value")
        self._sync_window2()
        self.byte_locations = pn.widgets.MultiChoice(
            label="Key bytes",
            options=list(range(16)),
            value=list(range(16)),
            width=330,
        )
        self.data_source = KnownDataInput(
            state, self.target, self.byte_locations, include_keyed=True
        )
        self.known_key = KeyInput(state, "Known key (hex)")
        self.key_guesses = key_guess_input()
        # round key for targets that build on an earlier attack (KEYED_TARGETS)
        self.round_key = pn.widgets.TextInput(label="Round key", placeholder="hex", width=300)
        self.use_recovered = pn.widgets.Button(
            label="Use recovered key", width=150, align="end",
            description="Fill the round key with the key the last CPA run recovered",
        )
        self.use_recovered.on_click(self._use_recovered_key)
        self.target.param.watch(self._sync_round_key, "value")
        self._sync_round_key()
        self.view = KeyRecoveryView(state)
        super().__init__(state, **params)
        self.watch_known_key()

    def _sync_round_key(self, event=None) -> None:
        keyed = KEYED_TARGETS.get(self.target.value)
        self.round_key.visible = self.use_recovered.visible = keyed is not None
        if keyed is not None:
            self.round_key.label = f"Round key {keyed.round_key_name} (hex)"

    def _sync_window2(self, event=None) -> None:
        for widget in (
            self.window2_start, self.window2_end, self.window2_from_range, self.compute_on
        ):
            widget.visible = self.order.value == BIVARIATE

    def _copy_window2(self, event=None) -> None:
        self.window2_start.value = self.ranges.sample_start.value
        self.window2_end.value = self.ranges.sample_end.value

    def _use_recovered_key(self, event=None) -> None:
        """Two-stage attacks: take the key the previous run recovered (e.g. K0
        from DecryptLastRoundHD) as the round key of this one."""
        recovered = self.report.recovered_bytes if self.report is not None else {}
        if set(recovered) != set(range(16)):
            self._show_message(
                "Run a CPA over all 16 key bytes first; its recovered key becomes the round key.",
                "warning",
            )
            return
        self.round_key.value = bytes(recovered[b] for b in range(16)).hex()

    # kept for tests and notebook users
    @property
    def byte_select(self):
        return self.view.byte_select

    @property
    def detail(self):
        return self.view.detail

    def option_widgets(self):
        return [
            self.data_source.select,
            self.target,
            self.leakage_function,
            self.order,
            pn.Row(
                self.window2_start, self.window2_end, self.window2_from_range, self.compute_on
            ),
            self.byte_locations,
            pn.Row(self.round_key, self.use_recovered),
            self.known_key.row(),
            self.key_guesses,
        ]

    def memory_widgets(self):
        return [
            self.byte_locations, self.key_guesses, self.known_key.text, self.order,
            self.window2_start, self.window2_end,
        ]

    def extra_sections(self) -> list:
        return [self.data_source.note]

    def build_config(self, **common) -> CpaConfig:
        keyed = self.target.value in KEYED_TARGETS
        bivariate = self.order.value == BIVARIATE
        return CpaConfig(
            **common,
            data_source=self.data_source.value,
            target=self.target.value,
            leakage_function=self.leakage_function.value,
            byte_locations=tuple(sorted(self.byte_locations.value)),
            known_key=self.known_key.value,
            key_guesses=self.key_guesses.value.strip() or "all",
            round_key=(self.round_key.value.strip() or None) if keyed else None,
            order=2 if bivariate else self.order.value,
            second_window=(
                Range(self.window2_start.value or 0, self.window2_end.value or 0)
                if bivariate else None
            ),
            use_gpu=COMPUTE_ON[self.compute_on.value] if bivariate else None,
        )

    def apply_config(self, config: CpaConfig) -> None:
        self.target.value = merged_target(config.target)
        self.leakage_function.value = config.leakage_function
        self.byte_locations.value = list(config.byte_locations)
        self.data_source.value = config.data_source
        self.known_key.value = config.known_key
        self.key_guesses.value = config.key_guesses
        self.round_key.value = config.round_key or ""
        self.order.value = config.order if config.second_window is None else BIVARIATE
        if config.second_window is not None:
            self.window2_start.value, self.window2_end.value = config.second_window.as_tuple
            self.compute_on.value = {v: k for k, v in COMPUTE_ON.items()}[config.use_gpu]

    def run_analysis(self, config, on_progress) -> CpaReport:
        return run_cpa(config, on_progress=on_progress)

    def show_report(self, report: CpaReport) -> None:
        note = ""
        if report.pair_count is not None:
            window = report.config.second_window
            note = (
                f"{report.pair_count:,} sample pairs tried; noise alone can reach about "
                f"{report.bivariate_noise_level:.3f}. Each point is the strongest partner "
                f"in window 2 ({window.start}–{window.end})."
            )
            if report.gpu_problem:
                note += f" {'Partly ran' if report.used_gpu else 'Ran'} on the CPU: {report.gpu_problem}."
            elif report.used_gpu:
                note += " Correlated on the GPU."
        self.results[:] = self.view.show(report, note)


class SnrTab(AnalysisTab):
    """SNR of each key byte's intermediate value: where in the trace it leaks."""

    analysis_name = "snr"
    config_type = SnrConfig

    def __init__(self, state: ProjectState, **params):
        self.target = pn.widgets.Select(label="Target", options=target_options(), value="SboxOutput", width=300)
        self.leakage_function = pn.widgets.Select(
            label="Group by",
            options={"Value (256 classes)": "Value", "Hamming weight (9 classes)": "HammingWeight"},
            value="Value",
            width=210,
            description=(
                "Value: one class per byte value, finds where the byte is handled "
                "(for S-box targets this doesn't depend on the key). Hamming "
                "weight: fewer classes, needs fewer traces, and does depend on the key."
            ),
        )
        self.byte_locations = pn.widgets.MultiChoice(
            label="Key bytes", options=list(range(16)), value=list(range(16)), width=330
        )
        self.data_source = KnownDataInput(state, self.target, self.byte_locations)
        self.known_key = KeyInput(state, "Known key (hex, required)")
        self.highlight = pn.widgets.Select(label="Highlight", options={"All bytes": None}, width=140)
        self.highlight.param.watch(self._redraw, "value")
        self.plot = pn.Column(sizing_mode="stretch_width")
        super().__init__(state, **params)

    def option_widgets(self):
        return [
            self.data_source.select,
            self.target,
            self.leakage_function,
            self.byte_locations,
            self.known_key.row(),
        ]

    def memory_widgets(self):
        return [self.byte_locations, self.leakage_function]

    def extra_sections(self) -> list:
        return [self.data_source.note]

    def build_config(self, **common) -> SnrConfig:
        return SnrConfig(
            **common,
            data_source=self.data_source.value,
            target=self.target.value,
            leakage_function=self.leakage_function.value,
            byte_locations=tuple(sorted(self.byte_locations.value)),
            known_key=self.known_key.value,
        )

    def apply_config(self, config: SnrConfig) -> None:
        self.target.value = merged_target(config.target)
        self.leakage_function.value = config.leakage_function
        self.byte_locations.value = list(config.byte_locations)
        self.data_source.value = config.data_source
        self.known_key.value = config.known_key

    def run_analysis(self, config, on_progress) -> SnrReport:
        return run_snr(config, on_progress=on_progress)

    def show_report(self, report: SnrReport) -> None:
        bytes_ = sorted(report.snr)
        peaks = {b: report.peak(b) for b in bytes_}
        best = max(bytes_, key=lambda b: peaks[b][1])
        floor = max(report.noise_floor(b) for b in bytes_)
        sample, value = peaks[best]
        summary = pn.pane.Markdown(
            f"**Highest SNR {value:.4g}** (byte {best}, sample {sample:,}) · "
            f"noise alone gives ≈ {floor:.3g} with {report.trace_count:,} traces (dashed line) · "
            f"samples {report.sample_start:,}–{report.sample_start + len(report.snr[best]):,}"
        )
        table = pd.DataFrame(
            [
                {
                    "byte": b,
                    "peak SNR": round(peaks[b][1], 4),
                    "at sample": peaks[b][0],
                    "× noise floor": round(peaks[b][1] / report.noise_floor(b), 1)
                    if report.noise_floor(b) > 0
                    else None,
                    "classes": report.class_counts[b],
                }
                for b in bytes_
            ]
        )
        self.highlight.options = {"All bytes": None, **{f"Byte {b}": b for b in bytes_}}
        if self.highlight.value not in (None, *bytes_):
            self.highlight.value = None
        self._redraw()
        self.results[:] = [
            summary,
            pn.pane.DataFrame(table, index=False, sizing_mode="stretch_width"),
            self.highlight,
            self.plot,
        ]

    def _redraw(self, event=None) -> None:
        report = self.report
        if report is None:
            return
        floor = max(report.noise_floor(b) for b in report.snr)
        fig, _ = snr_figure(
            report.snr,
            report.sample_start,
            highlight=self.highlight.value,
            noise_floor=floor,
            time_axis=self.state.time_axis(),
        )
        self.plot[:] = [pn.pane.Bokeh(fig, sizing_mode="stretch_width")]


def _parse_byte_list(text: str) -> tuple[int, ...]:
    tokens = str(text).replace(",", " ").split()
    try:
        return tuple(int(token, 0) for token in tokens)
    except ValueError:
        raise ValueError(f"Bytes must be numbers 0-15 separated by spaces, got {text!r}") from None


GROUP_COLUMNS = ["bytes", "first trace", "end trace"]


# "Compute on" choices -> ChosenConfig.use_gpu
COMPUTE_ON = {"auto": None, "gpu": True, "cpu": False}


class ChosenTab(KnownKeyRedraw, AnalysisTab):
    """Chosen-plaintext / chosen-ciphertext register attack.

    The traces are split into blocks, each attacking the key bytes whose
    inputs vary in it. Blocks are detected automatically when a file is
    loaded or the mode changes, and can be edited in the table.
    """

    analysis_name = "chosen"
    config_type = ChosenConfig

    def __init__(self, state: ProjectState, **params):
        self.mode = pn.widgets.Select(
            label="Attack",
            options={mode.label: name for name, mode in CHOSEN_MODES.items()},
            value="chosen_plaintext",
            width=380,
        )
        self.data_source = pn.widgets.Select(
            label="Known data",
            options=["plaintext"],
            value="plaintext",
            width=160,
            description=(
                "Metadata field with the chosen inputs (16 bytes per trace). "
                "Defaults to the mode's plaintext or ciphertext; pick another "
                "field if the file stores them under a different name."
            ),
        )
        self.round_key = pn.widgets.TextInput(label="Round key", placeholder="hex", width=300)
        self.known_key = KeyInput(state, "Known master key (hex)")
        self.key_guesses = key_guess_input()
        self.compute_on = pn.widgets.Select(
            label="Compute on",
            options={"Automatic": "auto", "GPU": "gpu", "CPU": "cpu"},
            value="auto",
            width=130,
            description=(
                f"Automatic uses the GPU from {AUTO_GPU_SAMPLES:,} samples per trace, "
                "if there is a usable one"
            ),
        )
        self.mode_note = pn.pane.Markdown(margin=(0, 10))
        self.groups = pn.widgets.Tabulator(
            pd.DataFrame(columns=GROUP_COLUMNS),
            show_index=False,
            selectable="checkbox",
            height=260,
            width=420,
            layout="fit_columns",
            editors={"bytes": "input", "first trace": "number", "end trace": "number"},
        )
        self.detect_button = pn.widgets.Button(label="Detect blocks", width=130)
        self.add_button = pn.widgets.Button(label="Add group", width=110)
        self.remove_button = pn.widgets.Button(label="Remove selected", width=140)
        self.groups_note = pn.pane.Markdown(margin=(0, 10))
        self.view = KeyRecoveryView(state)
        self._groups_auto = True
        self._setting_groups = False
        self._setting_data_source = False
        super().__init__(state, **params)
        self.watch_known_key()
        self.batch_size.value = 100

        self.mode.param.watch(self._on_mode, "value")
        self.data_source.param.watch(self._on_data_source, "value")
        state.param.watch(lambda e: self._refresh_data_sources(), "metadata_layouts")
        self.detect_button.on_click(lambda e: self.detect(force=True))
        self.add_button.on_click(self._on_add)
        self.remove_button.on_click(self._on_remove)
        self.groups.param.watch(self._on_groups_edited, "value")
        state.param.watch(lambda e: self.detect(), "file_path")
        self._on_mode()

    # -- mode ------------------------------------------------------------ #
    def _on_mode(self, event=None) -> None:
        mode = CHOSEN_MODES[self.mode.value]
        self.round_key.visible = mode.needs_round_key
        if mode.needs_round_key:
            self.round_key.label = f"Round key {mode.round_key_name} (hex)"
        self.mode_note.object = (
            f"Uses the **{mode.data_source.value}** by default, recovers **{mode.recovers}**. "
            "The known master key is only used to show ranks."
        )
        # each mode starts from its own field; changing it re-detects the blocks
        self._refresh_data_sources(select_default=True)
        if event is not None:
            self.detect()

    # -- known data ------------------------------------------------------ #
    def _refresh_data_sources(self, select_default: bool = False) -> None:
        """Offer the fields with a 16-byte block per trace, the mode's first."""
        default = CHOSEN_MODES[self.mode.value].data_source.value
        preferred = list(dict.fromkeys([default, *DATA_SOURCES]))
        if self.state.loaded:
            usable = [
                name for name, layout in self.state.metadata_layouts.items()
                if block_layout_problem(layout) is None
            ]
            # the mode's own field stays listed even if missing: detection explains
            options = [f for f in preferred if f == default or f in usable]
            options += sorted(f for f in usable if f not in options)
        else:
            options = preferred
        current = self.data_source.value
        self._setting_data_source = True
        try:
            self.data_source.options = options
            keep = not select_default and current in options
            self.data_source.value = current if keep else default
        finally:
            self._setting_data_source = False

    def _on_data_source(self, event=None) -> None:
        if not self._setting_data_source:
            self.detect()

    # -- groups ---------------------------------------------------------- #
    def _set_groups(self, groups: list[ChosenGroup]) -> None:
        rows = [
            {
                "bytes": " ".join(str(b) for b in g.byte_locations),
                "first trace": g.trace_range.start,
                "end trace": g.trace_range.end,
            }
            for g in groups
        ]
        self._setting_groups = True
        try:
            self.groups.value = pd.DataFrame(rows, columns=GROUP_COLUMNS)
        finally:
            self._setting_groups = False

    def _on_groups_edited(self, event) -> None:
        if not self._setting_groups:
            self._groups_auto = False

    def table_groups(self) -> tuple[ChosenGroup, ...]:
        groups = []
        for _, row in self.groups.value.iterrows():
            if str(row["bytes"]).strip() == "":
                continue
            groups.append(
                ChosenGroup(
                    byte_locations=_parse_byte_list(row["bytes"]),
                    trace_range=Range(int(row["first trace"]), int(row["end trace"])),
                )
            )
        return tuple(groups)

    def detect(self, force: bool = False) -> None:
        """Fill the table with detected blocks, unless the user edited it."""
        if not self.state.loaded or not (force or self._groups_auto):
            return
        self._refresh_data_sources()  # a new file may lack the chosen field
        mode = CHOSEN_MODES[self.mode.value]
        field = self.data_source.value
        if field not in self.state.metadata_fields:
            self._set_groups([])
            self.groups_note.object = f"⚠️ The file has no `{field}` metadata."
            return
        try:
            trace_range, _ = self.ranges.ranges()
            with open_project_file(self.state.file_path) as reader:
                groups = detect_chosen_groups(
                    reader, mode, trace_range or Range(0, self.state.trace_count),
                    data_source=field,
                )
        except ValueError as exc:
            self._set_groups([])
            self.groups_note.object = f"⚠️ {exc} Add groups by hand."
        else:
            self._set_groups(groups)
            bytes_found = sorted(b for g in groups for b in g.byte_locations)
            self.groups_note.object = (
                f"Detected {len(groups)} block(s) covering key bytes "
                f"{', '.join(map(str, bytes_found))}. Edit the table to change them."
            )
        self._groups_auto = True

    def _on_add(self, event=None) -> None:
        table = self.groups.value
        start = int(table["end trace"].max()) if len(table) else 0
        start = min(start, max(self.state.trace_count - 1, 0))
        row = {"bytes": "", "first trace": start, "end trace": self.state.trace_count}
        self.groups.value = pd.concat([table, pd.DataFrame([row])], ignore_index=True)

    def _on_remove(self, event=None) -> None:
        selected = self.groups.selection
        if selected:
            self.groups.value = self.groups.value.drop(index=selected).reset_index(drop=True)
            self.groups.selection = []

    # -- config ---------------------------------------------------------- #
    def option_widgets(self):
        return [
            self.mode,
            self.data_source,
            self.round_key,
            self.known_key.row(),
            self.key_guesses,
            self.compute_on,
        ]

    def memory_widgets(self):
        return [self.groups, self.mode, self.key_guesses, self.known_key.text]

    def build_config(self, **common) -> ChosenConfig:
        mode = CHOSEN_MODES[self.mode.value]
        return ChosenConfig(
            **common,
            mode=self.mode.value,
            groups=self.table_groups(),
            round_key=(self.round_key.value.strip() or None) if mode.needs_round_key else None,
            known_key=self.known_key.value,
            key_guesses=self.key_guesses.value.strip() or "all",
            # None keeps configs for the mode's own field as they were
            data_source=None if self.data_source.value == mode.data_source.value else self.data_source.value,
            use_gpu=COMPUTE_ON[self.compute_on.value],
        )

    def config_from_widgets(self) -> ChosenConfig:
        config = super().config_from_widgets()
        config.check_groups_fit(self.state.trace_count)
        return config

    def apply_config(self, config: ChosenConfig) -> None:
        self.mode.value = config.mode
        # a config may name a field this file lacks; show it, the run explains
        field = config.data_field
        self._setting_data_source = True
        try:
            if field not in self.data_source.options:
                self.data_source.options = [*self.data_source.options, field]
            self.data_source.value = field
        finally:
            self._setting_data_source = False
        self.round_key.value = config.round_key or ""
        self.known_key.value = config.known_key
        self.key_guesses.value = config.key_guesses
        self.compute_on.value = {v: k for k, v in COMPUTE_ON.items()}[config.use_gpu]
        if config.groups:
            self._set_groups(list(config.groups))
            self._groups_auto = False
            self.groups_note.object = "Groups loaded from the config."
        else:
            self.detect(force=True)

    def run_analysis(self, config, on_progress) -> ChosenReport:
        return run_chosen(config, on_progress=on_progress)

    def show_report(self, report: ChosenReport) -> None:
        expected = report.expected_key
        extra = ""
        if expected is not None:
            extra = f"Expected {report.config.mode_info.recovers}: `{expected.hex(' ').upper()}`"
        self.results[:] = self.view.show(report, extra_summary=extra)
        if report.gpu_problem:
            where = "Partly ran" if report.used_gpu else "Ran"
            self._show_message(f"{where} on the CPU: {report.gpu_problem}.", "warning")
        elif report.used_gpu:
            self._show_message("Correlated on the GPU.", "success")

    def extra_sections(self) -> list:
        groups_editor = pn.Column(
            pn.pane.Markdown("**Trace blocks** (key bytes attacked with each block)", margin=(5, 10, 0, 10)),
            pn.Row(
                self.groups,
                pn.Column(self.detect_button, self.add_button, self.remove_button),
            ),
            self.groups_note,
        )
        return [self.mode_note, groups_editor]


# ---------------------------------------------------------------------- #
# Resync (cross-correlation alignment)
# ---------------------------------------------------------------------- #
RESYNC_OUTPUT_LABELS = {
    "Alignment file (small)": "alignment",
    "Aligned copy (full traces)": "copy",
}
RESYNC_OUTPUT_HELP = {
    "alignment": "Writes only each trace's shift (a few bytes per trace). Open it like a "
    "trace file: traces are shifted as they are read, the original stays unchanged.",
    "copy": "Writes every aligned trace to a new trace file (as large as the original). "
    "Use it to share aligned traces with other tools.",
}


class ResyncTab(AnalysisTab):
    """Align jittered traces on a distinctive feature.

    The orange band on the plot is the reference window: a feature of the
    reference trace that every trace has (e.g. a clock-cycle pattern just
    before the operation). Each trace is searched for it within ±max shift
    samples and moved so the feature lines up.

    By default only the shifts are saved, in a small alignment file that is
    opened like a trace file. With an alignment file open, the tab instead
    offers to write the aligned traces to a full copy.
    """

    analysis_name = "resync"
    config_type = ResyncConfig
    saves_results = False
    preview_title = "Traces: drag to select the reference window"

    def __init__(self, state: ProjectState, on_output=None, **params):
        self.on_output = on_output  # called with the output path to open it
        self.reference_trace = pn.widgets.IntInput(
            label="Reference trace", value=0, start=0, width=130
        )
        self.max_shift = pn.widgets.IntInput(
            label="Max shift (± samples)", value=50, start=0, width=160
        )
        self.drop_poor = pn.widgets.Checkbox(label="Drop poor matches", value=False, align="end")
        self.subsample = pn.widgets.Checkbox(label="Sub-sample shifts", value=False, align="end")
        self.method_note = pn.pane.Markdown(margin=(0, 10))
        self.refine_iterations = pn.widgets.IntInput(
            label="Refine reference (rounds)", value=0, start=0, end=10, width=180,
            description="0 = match every trace to the reference trace's window. 1-3 = "
            "replace it by the mean of the aligned windows of many traces: less noise, "
            "more reliable matches.",
        )
        self.refine_traces = pn.widgets.IntInput(
            label="Refine with traces", value=500, start=2, width=140, disabled=True,
        )
        self.refine_traces.param.watch(lambda event: self._on_refine(), "value")
        self.min_score = pn.widgets.FloatInput(
            label="Min correlation", value=0.5, start=-1.0, end=1.0, step=0.05, width=130,
            disabled=True,
        )
        self.drop_uncertain = pn.widgets.Checkbox(
            label="Drop uncertain matches", value=False, align="end"
        )
        self.max_runner_up = pn.widgets.FloatInput(
            label="Max runner-up ÷ best", value=AMBIGUOUS_RATIO, start=0.05, end=1.0,
            step=0.01, width=150, disabled=True,
            description=(
                "With *Drop uncertain matches*: leave out traces whose runner-up match "
                "(the best position outside the best peak) scores at least this share "
                "of the best. Their shift may be off by a whole clock period. Fewer "
                "traces, but each on the right cycle."
            ),
        )
        self.drop_uncertain.param.watch(self._on_drop_uncertain, "value")
        self.pad_mode = pn.widgets.Select(
            label="Fill shifted-in samples", options=list(RESYNC_PAD_MODES), value="edge", width=170
        )
        self.output_mode = pn.widgets.RadioButtonGroup(
            label="Save as", options=RESYNC_OUTPUT_LABELS, value="alignment", width=420
        )
        self.output_help = pn.pane.Markdown(RESYNC_OUTPUT_HELP["alignment"], margin=(0, 10))
        self.output_path = pn.widgets.TextInput(
            label="Output file (.h5)", sizing_mode="stretch_width", min_width=300
        )
        self.open_output = pn.widgets.Checkbox(
            label="Open the aligned traces when done", value=True
        )
        # shown instead of the form when the project is an alignment file
        self.aligned_note = pn.pane.Markdown(sizing_mode="stretch_width")
        self.export_path = pn.widgets.TextInput(
            label="Aligned copy (.h5)", sizing_mode="stretch_width", min_width=300
        )
        self.export_button = pn.widgets.Button(
            label="Write aligned copy", color="primary", width=170, align="end"
        )
        self.original_button = pn.widgets.Button(
            label="Open original traces", width=180, align="end"
        )
        self.export_cancel = pn.widgets.Button(
            label="Cancel", width=100, align="end", disabled=True
        )
        self.preview_button = pn.widgets.Button(label="Preview alignment", width=160)
        self.preview_note = pn.pane.Markdown(margin=(0, 10))
        self.preview_plots = pn.Column(sizing_mode="stretch_width")
        self.last_preview = None
        self.check_traces = pn.widgets.IntInput(
            label="Traces to check", value=1000, start=2, width=130,
            description="The first traces of the trace range are matched to the "
            "reference window; more traces give a steadier answer.",
        )
        self.check_button = pn.widgets.Button(label="Check alignment", width=160, align="end")
        self.aligned_check_button = pn.widgets.Button(
            label="Check alignment", width=160, align="end"
        )
        self.check_result = pn.Column(sizing_mode="stretch_width")
        self.last_check = None
        self._output_auto = True
        self._setting_output = False
        super().__init__(state, **params)

        self.preview.select_help = (
            "**Drag on the plot to select the reference window**: a short, "
            "distinctive feature that every trace has. Use *Preview alignment* to "
            "check the choice before writing the file."
        )
        self.ranges.sample_start.label = "Window start"
        self.ranges.sample_end.label = "Window end"
        self.drop_poor.param.watch(self._on_drop_poor, "value")
        self.refine_iterations.param.watch(self._on_refine, "value")
        self.subsample.param.watch(self._on_refine, "value")
        self.output_path.param.watch(self._on_output_edited, "value")
        self.output_mode.param.watch(self._on_output_mode, "value")
        self.preview_button.on_click(self._on_preview)
        self.check_button.on_click(self._on_check)
        self.aligned_check_button.on_click(self._on_check)
        self.export_button.on_click(self._on_export)
        self.original_button.on_click(self._on_open_original)
        self.export_cancel.on_click(self._on_cancel)
        self.form = pn.Column(sizing_mode="stretch_width")
        self.aligned_panel = pn.Column(
            self.aligned_note,
            pn.Row(self.export_path, self.export_button, self.export_cancel,
                   self.original_button, sizing_mode="stretch_width"),
            pn.Row(
                self.aligned_check_button,
                self.check_traces,
                pn.pane.Markdown(
                    "measures how well the aligned traces line up, on the window the "
                    "alignment was made with",
                    margin=(20, 10, 0, 10),
                ),
                sizing_mode="stretch_width",
            ),
            self.check_result,
            sizing_mode="stretch_width",
        )
        state.param.watch(self._on_file, "file_path")
        self._on_file()

    # -- widgets --------------------------------------------------------- #
    def _on_drop_poor(self, event=None) -> None:
        self.min_score.disabled = not self.drop_poor.value

    def _on_drop_uncertain(self, event=None) -> None:
        self.max_runner_up.disabled = not self.drop_uncertain.value

    def _on_refine(self, event=None) -> None:
        rounds = self.refine_iterations.value or 0
        self.refine_traces.disabled = not rounds
        notes = []
        if self.subsample.value:
            notes.append(
                "**Sub-sample:** each match is located between samples and traces are "
                "interpolated when shifted; useful when a clock cycle spans only a few "
                "samples. Aligned traces are floats (volts), even from a raw file."
            )
        if rounds:
            notes.append(
                f"**Refined reference:** the window is replaced by the mean of the aligned "
                f"windows of the first {self.refine_traces.value:,} traces, {rounds} time(s); "
                "the average has less noise than one trace, so matches are more reliable."
            )
        self.method_note.object = "  \n".join(notes)

    def _on_output_edited(self, event) -> None:
        if not self._setting_output:
            self._output_auto = not event.new.strip()

    def _set_output(self, path: str) -> None:
        self._setting_output = True
        try:
            self.output_path.value = path
        finally:
            self._setting_output = False

    def _on_output_mode(self, event=None) -> None:
        self.output_help.object = RESYNC_OUTPUT_HELP[self.output_mode.value]
        if self._output_auto and self.state.loaded and not self.state.is_aligned:
            self._set_output(
                str(default_resync_output(self.state.file_path, self.output_mode.value))
            )

    def _on_file(self, event=None) -> None:
        aligned = self.state.is_aligned
        self.form.visible = not aligned
        self.aligned_panel.visible = aligned
        if not self.state.loaded:
            return
        self.preview_plots.clear()
        self.preview_note.object = ""
        self.check_result.clear()
        self.last_check = None
        if aligned:
            self.aligned_note.object = (
                f"**This project is an aligned view** of `{self.state.aligned_source}` "
                f"({self.state.alignment_summary}). Every tab already analyses the aligned "
                "traces. To resync again, open the original traces; to share the aligned "
                "traces with other tools, write a full copy."
            )
            self.export_path.value = str(
                default_resync_output(self.state.aligned_source, "copy")
            )
            return
        self.reference_trace.end = max(self.state.trace_count - 1, 0)
        if self.reference_trace.value >= self.state.trace_count:
            self.reference_trace.value = 0
        if self._output_auto:
            self._set_output(
                str(default_resync_output(self.state.file_path, self.output_mode.value))
            )

    def _on_open_original(self, event=None) -> None:
        if self.on_output is not None and self.state.is_aligned:
            self.on_output(self.state.aligned_source)

    async def _on_export(self, event=None) -> None:
        if not self.state.is_aligned:
            return
        source, target = self.state.file_path, self.export_path.value.strip()
        if not target:
            self._show_message("Enter a file name for the aligned copy.", "danger")
            return
        batch_size = self.batch_size.value

        def job(on_progress):
            with open_for_export(source) as reader:
                return export_aligned(reader, target, batch_size, on_progress)

        def done(path):
            size = memory.format_bytes(Path(path).stat().st_size)
            self._show_message(f"Wrote the aligned traces to `{path}` ({size}).", "success")

        await self.run_job("Writing the aligned copy…", job, done, "Writing aligned traces")

    def _set_running(self, running: bool) -> None:
        super()._set_running(running)
        self.export_button.disabled = running
        self.export_cancel.disabled = not running
        self.original_button.disabled = running
        self.preview_button.disabled = running
        self.check_button.disabled = running
        self.aligned_check_button.disabled = running

    def option_widgets(self):
        return [
            self.reference_trace,
            self.max_shift,
            self.pad_mode,
            self.drop_poor,
            self.min_score,
            self.drop_uncertain,
            self.max_runner_up,
            self.subsample,
            self.refine_iterations,
            self.refine_traces,
        ]

    def memory_widgets(self):
        return []

    def extra_sections(self) -> list:
        return [
            self.method_note,
            pn.Row(self.output_mode, self.output_help, sizing_mode="stretch_width"),
            pn.Row(self.output_path, self.open_output, sizing_mode="stretch_width"),
            pn.Row(
                self.preview_button,
                pn.pane.Markdown(
                    "aligns the traces shown in the plot above, without writing anything",
                    margin=(8, 10),
                ),
            ),
            self.preview_note,
            self.preview_plots,
            pn.Row(
                self.check_button,
                self.check_traces,
                pn.pane.Markdown(
                    "measures whether the traces already line up on the reference "
                    "window, without changing anything",
                    margin=(20, 10, 0, 10),
                ),
                sizing_mode="stretch_width",
            ),
            self.check_result,
        ]

    # -- config ---------------------------------------------------------- #
    def build_config(self, **common) -> ResyncConfig:
        window = common.pop("sample_range")
        if window is None:
            raise ValueError(
                "Select the reference window: drag on the plot over a distinctive "
                "feature (not the whole trace)."
            )
        return ResyncConfig(
            **common,
            sample_range=None,
            reference_trace=self.reference_trace.value,
            reference_window=window,
            max_shift=self.max_shift.value,
            min_score=self.min_score.value if self.drop_poor.value else None,
            max_runner_up=self.max_runner_up.value if self.drop_uncertain.value else None,
            pad_mode=self.pad_mode.value,
            output_mode=self.output_mode.value,
            output_path=self.output_path.value.strip(),
            subsample=self.subsample.value,
            refine_iterations=self.refine_iterations.value or 0,
            refine_traces=self.refine_traces.value or 500,
        )

    def config_from_widgets(self) -> ResyncConfig:
        config = super().config_from_widgets()
        config.check_fits(self.state.trace_count, self.state.sample_count)
        return config

    def apply_config(self, config: ResyncConfig) -> None:
        window = config.reference_window
        self.ranges.sample_start.value, self.ranges.sample_end.value = window.as_tuple
        self.reference_trace.value = config.reference_trace
        self.max_shift.value = config.max_shift
        self.drop_poor.value = config.min_score is not None
        if config.min_score is not None:
            self.min_score.value = config.min_score
        self.drop_uncertain.value = config.max_runner_up is not None
        if config.max_runner_up is not None:
            self.max_runner_up.value = config.max_runner_up
        self.pad_mode.value = config.pad_mode
        self.subsample.value = config.subsample
        self.refine_iterations.value = config.refine_iterations
        self.refine_traces.value = config.refine_traces
        self.output_mode.value = config.output_mode
        self._output_auto = not config.output_path
        self._set_output(config.resolved_output_path)

    # -- preview --------------------------------------------------------- #
    def _on_preview(self, event=None) -> None:
        try:
            config = self.config_from_widgets()
            preview = preview_resync(
                config, self.preview.first_trace.value, self.preview.trace_count.value
            )
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return
        self.message.visible = False
        self.last_preview = preview
        y_label = "Volts" if self.state.is_raw else "Amplitude"
        figures = []
        for title, data in (("Before", preview.before), ("After", preview.after)):
            fig, _ = trace_figure(
                data,
                preview.indices,
                preview.sample_start,
                y_label=y_label,
                height=300,
                time_axis=self.state.time_axis(),
            )
            fig.title.text = f"{title}: {len(preview.indices)} traces around the search range"
            figures.append(pn.pane.Bokeh(fig, sizing_mode="stretch_width"))
        rows = ", ".join(
            f"{i}: {format_shift(s)} ({c:.2f}"
            + (f", ⚠️ also {format_shift(rs)} at {rc:.2f})" if ambiguous else ")")
            for i, s, c, rs, rc, ambiguous in zip(
                preview.indices, preview.shifts, preview.scores,
                preview.runner_up_shifts, preview.runner_up_scores, preview.ambiguous,
            )
        )
        limit = int(np.sum(np.abs(preview.shifts) >= config.max_shift)) if config.max_shift else 0
        warning = (
            f"  \n⚠️ {limit} trace(s) hit the ±{config.max_shift} limit: widen *Max shift* "
            "or pick a more distinctive window."
            if limit
            else ""
        )
        ambiguous = (
            f"  \n⚠️ {preview.ambiguous_count} trace(s) match almost as well elsewhere "
            "(*also*): their shifts are uncertain."
            if preview.ambiguous_count
            else ""
        )
        self.preview_note.object = (
            f"Shift (correlation) per trace: {rows}{warning}{ambiguous}"
        )
        self.preview_plots[:] = figures

    # -- alignment check -------------------------------------------------- #
    async def _on_check(self, event=None) -> None:
        if not self.state.loaded:
            self._show_message("Open a trace file first.", "danger")
            return
        try:
            if self.state.is_aligned:
                config = replace(
                    alignment_check_config(self.state.file_path),
                    batch_size=self.batch_size.value,
                )
            else:
                config = self.config_from_widgets()
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return
        count = self.check_traces.value or 1000
        self.check_result.clear()
        await self.run_job(
            "Checking the alignment…",
            lambda on_progress: check_alignment(config, count, on_progress),
            self.show_check,
            "Alignment check",
        )

    def show_check(self, check) -> None:
        self.last_check = check
        fraction = check.in_line_fraction
        verdict = {
            "in sync": ("✅ **In sync**", "success"),
            "mostly in sync": ("⚠️ **Mostly in sync**", "warning"),
            "not in sync": ("❌ **Not in sync**", "danger"),
        }[check.verdict]
        jitter = (
            f"≈ {check.jitter:.2f} samples" if check.jitter <= 1 else "more than 1 sample"
        )
        lines = [
            f"{verdict[0]}: {fraction:.1%} of {check.trace_range.count:,} traces "
            f"(from trace {check.trace_range.start}) are within ±1 sample of the median "
            f"shift ({check.median_shift:+.2f}).",
            f"Spread of shifts {check.spread:.2f} samples (std) · misalignment estimated "
            f"from the spread across traces {jitter} · median correlation "
            f"{check.median_score:.2f}",
        ]
        if check.verdict == "in sync":
            lines.append("These traces need no resync on this window.")
        elif check.verdict == "mostly in sync":
            lines.append(
                "Most traces line up but some don't: resync, or drop the outliers "
                "with *Drop poor matches*."
            )
        else:
            lines.append("Resync these traces (or check the window covers a shared feature).")
        if check.weak_matches:
            lines.append(
                f"⚠️ The median correlation is only {check.median_score:.2f}: the window "
                "may not be distinctive, so the shifts (and this verdict) are unreliable. "
                "Try another window or *Refine reference*."
            )
        if check.at_search_limit:
            lines.append(
                f"⚠️ {check.at_search_limit:,} traces matched at the ±{check.config.max_shift} "
                "limit; they may be further out than that."
            )
        lines.append(runner_up_note(check))
        self.message.visible = False
        offset_fig = histogram_figure(
            check.residual, "Shift from the median, per trace", "Shift (samples)"
        )
        score_fig = histogram_figure(
            check.scores, "Best-match correlation per trace", "Correlation"
        )
        self.check_result[:] = [
            pn.pane.Alert("  \n".join(lines), alert_type=verdict[1]),
            pn.Row(
                pn.pane.Bokeh(offset_fig, sizing_mode="stretch_width"),
                pn.pane.Bokeh(score_fig, sizing_mode="stretch_width"),
                pn.pane.Bokeh(runner_up_figure(check), sizing_mode="stretch_width"),
                sizing_mode="stretch_width",
            ),
        ]

    # -- running --------------------------------------------------------- #
    def run_analysis(self, config, on_progress) -> ResyncReport:
        return run_resync(config, on_progress=on_progress)

    def show_report(self, report: ResyncReport) -> None:
        shifts, scores = report.shifts, report.scores
        size = memory.format_bytes(Path(report.output_path).stat().st_size)
        written = (
            f"✅ Wrote **{report.kept_count:,}** aligned traces to `{report.output_path}` ({size})"
            if report.config.output_mode == "copy"
            else f"✅ Aligned **{report.kept_count:,}** traces · alignment file "
            f"`{report.output_path}` ({size}); open it like a trace file"
        )
        lines = [
            written,
            f"shift {format_shift(shifts.min())} … {format_shift(shifts.max())} samples "
            f"(median {format_shift(np.median(shifts))}) · correlation {scores.min():.2f} … "
            f"{scores.max():.2f} (median {np.median(scores):.2f})",
        ]
        if report.dropped_poor:
            lines.append(
                f"Dropped {report.dropped_poor:,} traces with correlation below "
                f"{report.config.min_score:g}."
            )
        if report.dropped_uncertain:
            lines.append(
                f"Dropped {report.dropped_uncertain:,} uncertain traces (runner-up ≥ "
                f"{report.config.max_runner_up:g} × best)."
            )
        if report.at_search_limit:
            lines.append(
                f"⚠️ {report.at_search_limit:,} traces matched at the ±{report.config.max_shift} "
                "limit and may be misaligned; widen *Max shift* if this is more than a few."
            )
        lines.append(runner_up_note(report))
        shift_fig = histogram_figure(
            shifts, "Shift per trace", "Shift (samples)", integer=not report.config.subsample
        )
        score_fig = histogram_figure(
            scores, "Best-match correlation per trace", "Correlation",
            marker=report.config.min_score,
        )
        self.results[:] = [
            pn.pane.Markdown("  \n".join(lines)),
            pn.Row(
                pn.pane.Bokeh(shift_fig, sizing_mode="stretch_width"),
                pn.pane.Bokeh(score_fig, sizing_mode="stretch_width"),
                pn.pane.Bokeh(
                    runner_up_figure(report, report.config.max_runner_up),
                    sizing_mode="stretch_width",
                ),
                sizing_mode="stretch_width",
            ),
        ]
        if self.open_output.value and self.on_output is not None:
            self.on_output(report.output_path)

    def __panel__(self):
        self.form[:] = [
            pn.Card(
                self.preview,
                title=self.preview_title,
                collapsible=True,
                sizing_mode="stretch_width",
            ),
            pn.FlexBox(self.ranges.row(), self.batch_size, sizing_mode="stretch_width"),
            pn.FlexBox(*self.option_widgets(), sizing_mode="stretch_width"),
            *self.extra_sections(),
            pn.Row(
                self.run_button,
                self.cancel_button,
                pn.Spacer(width=20),
                self.save_config,
                self.export_notebook,
                self.load_config,
                align="end",
            ),
            self.memory_note,
        ]
        return pn.Column(
            self.aligned_panel,
            self.form,
            self.progress,
            self.progress_text,
            self.message,
            self.notification_note,
            self.results,
            sizing_mode="stretch_width",
        )


# ---------------------------------------------------------------------- #
# Slicing
# ---------------------------------------------------------------------- #
class SliceTab(AnalysisTab):
    """Save the selected traces and samples as a new trace file."""

    analysis_name = "slice"
    config_type = SliceConfig
    saves_results = False
    preview_title = "Traces: drag to select the samples to keep"

    def __init__(self, state: ProjectState, on_output=None, **params):
        self.on_output = on_output
        self.step = pn.widgets.IntInput(
            label="Keep every Nth sample", value=1, start=1, width=170,
            description="1 keeps every sample. Higher values shrink the file but drop "
            "samples without filtering: low-pass first (Frequency tab) if the traces "
            "hold frequencies above the new Nyquist frequency.",
        )
        self.output_path = pn.widgets.TextInput(
            label="New trace file (.h5)", sizing_mode="stretch_width", min_width=300
        )
        self.open_output = pn.widgets.Checkbox(label="Open the new file when done", value=False)
        self.size_note = pn.pane.Markdown(margin=(0, 10))
        self._keeps_raw = False  # whether the slice of the loaded file stays int16
        self._output_auto = True
        self._setting_output = False
        super().__init__(state, **params)
        self.run_button.label = "Save slice"
        self.run_button.width = 140
        self.preview.select_help = (
            "**Drag on the plot to select the samples to keep**; drag the band's edges "
            "to adjust it. Set the traces to keep with First/End trace below."
        )
        self.output_path.param.watch(self._on_output_edited, "value")
        for widget in (self.ranges.trace_start, self.ranges.trace_end,
                       self.ranges.sample_start, self.ranges.sample_end, self.step):
            widget.param.watch(self._update_size, "value")
        state.param.watch(self._on_file, "file_path")
        self._on_file()

    def _on_output_edited(self, event) -> None:
        if not self._setting_output:
            self._output_auto = not event.new.strip()

    def _set_output(self, path: str) -> None:
        self._setting_output = True
        try:
            self.output_path.value = path
        finally:
            self._setting_output = False

    def _on_file(self, event=None) -> None:
        self._keeps_raw = False
        if self.state.loaded:
            if self._output_auto:
                self._set_output(str(default_slice_output(self.state.file_path)))
            try:
                with open_for_export(self.state.file_path) as reader:
                    self._keeps_raw = not reader.as_volts and reader.is_raw
            except Exception:
                pass
        self._update_size()

    def _update_size(self, event=None) -> None:
        if not self.state.loaded:
            self.size_note.object = ""
            return
        traces = max(0, (self.ranges.trace_end.value or 0) - (self.ranges.trace_start.value or 0))
        samples = max(0, (self.ranges.sample_end.value or 0) - (self.ranges.sample_start.value or 0))
        kept = -(-samples // max(self.step.value or 1, 1))
        per_value = 2 if self._keeps_raw else 4
        size = memory.format_bytes(traces * kept * per_value)
        self.size_note.object = (
            f"New file: **{traces:,} traces × {kept:,} samples** (≈ {size} of traces, plus "
            "metadata) · " + ("raw int16 codes kept" if per_value == 2 else "float32 volts")
        )

    def option_widgets(self):
        return [self.step]

    def extra_sections(self) -> list:
        return [
            self.size_note,
            pn.Row(self.output_path, self.open_output, sizing_mode="stretch_width"),
        ]

    def build_config(self, **common) -> SliceConfig:
        return SliceConfig(
            **common,
            step=self.step.value or 1,
            output_path=self.output_path.value.strip(),
        )

    def apply_config(self, config: SliceConfig) -> None:
        self.step.value = config.step
        self._output_auto = not config.output_path
        self._set_output(config.resolved_output_path)

    def run_analysis(self, config, on_progress) -> SliceReport:
        return run_slice(config, on_progress=on_progress)

    def show_report(self, report: SliceReport) -> None:
        size = memory.format_bytes(Path(report.output_path).stat().st_size)
        step = f", every {report.config.step} samples" if report.config.step > 1 else ""
        self.results[:] = [
            pn.pane.Markdown(
                f"✅ Saved **{report.trace_count:,} traces × {report.sample_count:,} samples** "
                f"(traces {report.trace_range.start:,}–{report.trace_range.end:,}, samples "
                f"{report.sample_range.start:,}–{report.sample_range.end:,}{step}) to "
                f"`{report.output_path}` ({size}, "
                + ("raw int16" if report.raw else "float32 volts")
                + "). Open it like any trace file."
            )
        ]
        if self.open_output.value and self.on_output is not None:
            self.on_output(report.output_path)


# ---------------------------------------------------------------------- #
# Elastic alignment (DTW)
# ---------------------------------------------------------------------- #
class ElasticTab(AnalysisTab):
    """Warp each trace onto a reference with dynamic time warping.

    For misalignment that changes along the trace (unstable clock, random
    delays), which one shift per trace can't fix. The orange band selects
    the region to align; the output file holds that region, aligned.
    """

    analysis_name = "elastic"
    config_type = ElasticConfig
    saves_results = False
    preview_title = "Traces: drag to select the region to align"

    def __init__(self, state: ProjectState, on_output=None, **params):
        self.on_output = on_output
        self.reference_trace = pn.widgets.IntInput(label="Reference trace", value=0, start=0, width=130)
        self.band = pn.widgets.IntInput(
            label="Max warp (± samples)", value=20, start=1, width=160,
            description="The most any point may move. Cost grows with it; remove large "
            "global shifts with the cross-correlation resync first.",
        )
        self.smooth = pn.widgets.IntInput(
            label="Smoothing (samples)", value=3, start=0, width=150,
            description="Moving average used only to find the warp, so noise doesn't pull "
            "it around. Keep it below a clock period (0 = none).",
        )
        self.penalty = pn.widgets.FloatInput(
            label="Warp penalty", value=1.0, start=0.0, step=0.1, width=120,
            description="Cost of each stretch or squeeze. Higher keeps the warp straighter "
            "where traces already agree (0 = plain DTW).",
        )
        self.refine_iterations = pn.widgets.IntInput(
            label="Refine reference (rounds)", value=2, start=0, end=10, width=180,
            description="Replace the reference trace by the mean of the warped traces, this "
            "many times: less noise, better warps.",
        )
        self.refine_traces = pn.widgets.IntInput(label="Refine with traces", value=200, start=2, width=140)
        self.output_path = pn.widgets.TextInput(
            label="Aligned traces (.h5)", sizing_mode="stretch_width", min_width=300
        )
        self.open_output = pn.widgets.Checkbox(label="Open the aligned traces when done", value=True)
        self.preview_button = pn.widgets.Button(label="Preview alignment", width=160)
        self.preview_note = pn.pane.Markdown(margin=(0, 10))
        self.preview_plots = pn.Column(sizing_mode="stretch_width")
        self.last_preview = None
        self._output_auto = True
        self._setting_output = False
        super().__init__(state, **params)
        self.run_button.label = "Write aligned traces"
        self.run_button.width = 180
        self.preview.select_help = (
            "**Drag on the plot to select the region to align** (whole traces if none). "
            "Start and end it where traces agree: the warp is pinned at both ends."
        )
        self.refine_iterations.param.watch(self._on_refine, "value")
        self.output_path.param.watch(self._on_output_edited, "value")
        self.preview_button.on_click(self._on_preview)
        state.param.watch(self._on_file, "file_path")
        self._on_file()

    def _on_refine(self, event=None) -> None:
        self.refine_traces.disabled = not self.refine_iterations.value

    def _on_output_edited(self, event) -> None:
        if not self._setting_output:
            self._output_auto = not event.new.strip()

    def _set_output(self, path: str) -> None:
        self._setting_output = True
        try:
            self.output_path.value = path
        finally:
            self._setting_output = False

    def _on_file(self, event=None) -> None:
        self.preview_plots.clear()
        self.preview_note.object = ""
        if not self.state.loaded:
            return
        self.reference_trace.end = max(self.state.trace_count - 1, 0)
        if self.reference_trace.value >= self.state.trace_count:
            self.reference_trace.value = 0
        if self._output_auto:
            self._set_output(str(default_elastic_output(self.state.file_path)))

    def _set_running(self, running: bool) -> None:
        super()._set_running(running)
        self.preview_button.disabled = running

    def option_widgets(self):
        return [self.reference_trace, self.band, self.smooth, self.penalty,
                self.refine_iterations, self.refine_traces]

    def memory_widgets(self):
        return [self.band]

    def extra_sections(self) -> list:
        return [
            pn.pane.Markdown(
                "Use this when one shift per trace isn't enough: the start of the region "
                "lines up after resync but the end is still smeared. Each sample of the "
                "reference takes the mean of the trace samples matched to it, so the "
                "output keeps the reference's timing. Writes a new trace file with the "
                "region only."
            ),
            pn.Row(self.output_path, self.open_output, sizing_mode="stretch_width"),
            pn.Row(
                self.preview_button,
                pn.pane.Markdown(
                    "aligns the traces plotted above, without writing anything", margin=(8, 10)
                ),
            ),
            self.preview_note,
            self.preview_plots,
        ]

    # -- config ---------------------------------------------------------- #
    def build_config(self, **common) -> ElasticConfig:
        return ElasticConfig(
            **common,
            reference_trace=self.reference_trace.value,
            band=self.band.value,
            smooth=self.smooth.value or 0,
            penalty=self.penalty.value or 0.0,
            refine_iterations=self.refine_iterations.value or 0,
            refine_traces=self.refine_traces.value or 200,
            output_path=self.output_path.value.strip(),
        )

    def config_from_widgets(self) -> ElasticConfig:
        config = super().config_from_widgets()
        config.check_fits(self.state.trace_count, self.state.sample_count)
        return config

    def apply_config(self, config: ElasticConfig) -> None:
        self.reference_trace.value = config.reference_trace
        self.band.value = config.band
        self.smooth.value = config.smooth
        self.penalty.value = config.penalty
        self.refine_iterations.value = config.refine_iterations
        self.refine_traces.value = config.refine_traces
        self._output_auto = not config.output_path
        self._set_output(config.resolved_output_path)

    # -- preview --------------------------------------------------------- #
    def _on_preview(self, event=None) -> None:
        try:
            config = self.config_from_widgets()
            preview = preview_elastic(
                config, self.preview.first_trace.value, self.preview.trace_count.value
            )
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return
        self.message.visible = False
        self.last_preview = preview
        y_label = "Volts" if self.state.is_raw else "Amplitude"
        figures = []
        for title, data in (("Before", preview.before), ("After", preview.after.warped)):
            fig, _ = trace_figure(
                data,
                preview.indices,
                preview.sample_start,
                y_label=y_label,
                height=300,
                time_axis=self.state.time_axis(),
            )
            fig.title.text = f"{title}: traces {preview.indices[0]}–{preview.indices[-1]}"
            figures.append(pn.pane.Bokeh(fig, sizing_mode="stretch_width"))
        result = preview.after
        reached = int(np.sum(result.at_band(config.band)))
        self.preview_note.object = (
            f"Mean move {result.deviation.mean():.2f} samples (largest {int(result.max_deviation.max())}) · "
            f"path cost {result.cost.min():.2f} … {result.cost.max():.2f} (lower = better match)"
            + (
                f"  \n⚠️ {reached} trace(s) reached the ±{config.band} limit: widen *Max warp*, "
                "or resync first if the traces are shifted as a whole."
                if reached
                else ""
            )
        )
        self.preview_plots[:] = figures

    # -- running --------------------------------------------------------- #
    def run_analysis(self, config, on_progress) -> ElasticReport:
        return run_elastic(config, on_progress=on_progress)

    def show_report(self, report: ElasticReport) -> None:
        size = memory.format_bytes(Path(report.output_path).stat().st_size)
        lines = [
            f"✅ Wrote **{report.trace_count:,}** elastically aligned traces "
            f"(samples {report.sample_range.start:,}–{report.sample_range.end:,}) to "
            f"`{report.output_path}` ({size}).",
            f"Mean move {report.deviation.mean():.2f} samples per trace (median "
            f"{np.median(report.deviation):.2f}) · path cost median {np.median(report.cost):.2f}.",
        ]
        if report.at_band:
            lines.append(
                f"⚠️ {report.at_band:,} traces reached the ±{report.config.band} limit and may be "
                "under-aligned; widen *Max warp* if this is more than a few."
            )
        move_fig = histogram_figure(
            report.deviation, "Mean samples moved per trace", "Samples",
            marker=None,
        )
        cost_fig = histogram_figure(report.cost, "Path cost per trace (lower = better)", "Cost")
        self.results[:] = [
            pn.pane.Markdown("  \n".join(lines)),
            pn.Row(
                pn.pane.Bokeh(move_fig, sizing_mode="stretch_width"),
                pn.pane.Bokeh(cost_fig, sizing_mode="stretch_width"),
                sizing_mode="stretch_width",
            ),
        ]
        if self.open_output.value and self.on_output is not None:
            self.on_output(report.output_path)


# ---------------------------------------------------------------------- #
# Frequency analysis and filtering
# ---------------------------------------------------------------------- #
FILTER_KIND_LABELS = {
    "Low pass": "lowpass",
    "High pass": "highpass",
    "Band pass": "bandpass",
    "Band stop": "bandstop",
    "Notch": "notch",
}
FILTER_DESIGN_LABELS = {
    "Butterworth (flat)": "butter",
    "Chebyshev I (passband ripple)": "cheby1",
    "Chebyshev II (stopband ripple)": "cheby2",
    "Elliptic (steepest)": "ellip",
    "Bessel (keeps pulse shape)": "bessel",
    "FIR (linear phase)": "fir",
}
SPECTRUM_DEFAULT_TRACES = 500


class FrequencyTab(AnalysisTab):
    """Look at the traces' spectrum and filter them.

    *Spectrum* averages the power spectrum of the selected samples over many
    traces (optionally before and after the filter) and shows a spectrogram
    of one trace. *Filter* designs a low/high/band-pass, band-stop or notch
    filter, previews it on the plotted traces, and Run writes the filtered
    traces to a new trace file that every other tab can analyse.
    """

    analysis_name = "filter"
    config_type = FilterConfig
    saves_results = False
    preview_title = "Traces: select the samples to analyse and filter"

    def __init__(self, state: ProjectState, on_output=None, **params):
        self.on_output = on_output  # called with the output path to open it
        self.sample_rate = pn.widgets.FloatInput(
            label="Sample rate (MS/s)", value=0.0, start=0.0, width=150,
            description="From the file when it records its sample period. 0 = unknown: "
            "frequencies are then in cycles per sample (Nyquist = 0.5).",
        )
        # spectrum
        self.spectrum_traces = pn.widgets.IntInput(
            label="Traces to average", value=SPECTRUM_DEFAULT_TRACES, start=1, width=140
        )
        self.welch_segment = pn.widgets.IntInput(
            label="Segment (samples)", value=0, start=0, width=140,
            description="0 = one spectrum of the whole window (finest resolution). A "
            "shorter segment averages overlapping pieces: smoother, coarser.",
        )
        self.with_filtered = pn.widgets.Checkbox(label="Also after the filter", value=True, align="end")
        self.spectrum_button = pn.widgets.Button(label="Compute spectrum", color="primary", width=160, align="end")
        self.spectrogram_trace = pn.widgets.IntInput(label="Spectrogram of trace", value=0, start=0, width=150)
        self.spectrogram_segment = pn.widgets.IntInput(
            label="Window (samples)", value=256, start=8, width=130,
            description="Samples per FFT: longer gives finer frequency, coarser time.",
        )
        self.spectrogram_button = pn.widgets.Button(label="Show spectrogram", width=150, align="end")
        self.spectrum_note = pn.pane.Markdown(margin=(0, 10))
        self.spectrum_plot = pn.Column(sizing_mode="stretch_width")
        self.spectrogram_plot = pn.Column(sizing_mode="stretch_width")
        self.last_spectrum = None
        self._spectrum_spec = None  # the filter the last spectrum was computed with
        # filter
        self.kind = pn.widgets.Select(label="Filter", options=FILTER_KIND_LABELS, value="lowpass", width=130)
        self.design = pn.widgets.Select(
            label="Design", options=FILTER_DESIGN_LABELS, value="butter", width=240
        )
        self.order = pn.widgets.IntInput(
            label="Order", value=4, start=1, width=100,
            description="IIR order (1-20), or the number of taps for FIR (e.g. 101).",
        )
        self.cutoff = pn.widgets.FloatInput(label="Cutoff", value=0.0, start=0.0, width=140)
        self.cutoff_high = pn.widgets.FloatInput(label="High edge", value=0.0, start=0.0, width=140)
        self.ripple = pn.widgets.FloatInput(label="Ripple (dB)", value=1.0, start=0.01, width=110)
        self.attenuation = pn.widgets.FloatInput(label="Stopband (dB)", value=40.0, start=1.0, width=120)
        self.notch_q = pn.widgets.FloatInput(
            label="Q", value=30.0, start=0.1, width=90,
            description="Notch quality: centre frequency / width. Higher = narrower notch.",
        )
        self.zero_phase = pn.widgets.Checkbox(
            label="Zero phase (no time shift)", value=True, align="end",
        )
        self.filter_note = pn.pane.Markdown(margin=(0, 10))
        self.filter_preview_button = pn.widgets.Button(label="Preview filter", width=140)
        self.filter_preview_plots = pn.Column(sizing_mode="stretch_width")
        self.last_preview = None
        self.output_path = pn.widgets.TextInput(
            label="Filtered traces (.h5)", sizing_mode="stretch_width", min_width=300
        )
        self.open_output = pn.widgets.Checkbox(label="Open the filtered traces when done", value=True)
        self._output_auto = True
        self._setting_output = False
        super().__init__(state, **params)
        self.run_button.label = "Write filtered traces"
        self.run_button.width = 180

        self.spectrum_button.on_click(self._on_spectrum)
        self.spectrogram_button.on_click(self._on_spectrogram)
        self.filter_preview_button.on_click(self._on_filter_preview)
        self.output_path.param.watch(self._on_output_edited, "value")
        for widget in self.filter_widgets():
            widget.param.watch(self._on_filter_changed, "value")
        self.sample_rate.param.watch(self._on_rate_changed, "value")
        state.param.watch(self._on_file, "file_path")
        state.param.watch(self._on_interval, "horiz_interval")
        self._default_cutoffs()
        self._on_file()
        self._on_filter_changed()

    def filter_widgets(self) -> list:
        return [self.kind, self.design, self.order, self.cutoff, self.cutoff_high,
                self.ripple, self.attenuation, self.notch_q, self.zero_phase]

    # -- units ----------------------------------------------------------- #
    @property
    def rate_hz(self) -> float:
        """Sample rate in Hz, or 1.0 (cycles per sample) when unknown."""
        rate = self.sample_rate.value or 0.0
        return rate * 1e6 if rate > 0 else 1.0

    @property
    def unit(self) -> tuple[float, str]:
        return frequency_unit(self.rate_hz)

    def _update_labels(self) -> None:
        _, unit = self.unit
        band = self.kind.value in BAND_KINDS
        if self.kind.value == "notch":
            self.cutoff.label = f"Centre ({unit})"
        elif band:
            self.cutoff.label = f"Low edge ({unit})"
        else:
            self.cutoff.label = f"Cutoff ({unit})"
        self.cutoff_high.label = f"High edge ({unit})"

    def _default_cutoffs(self) -> None:
        scale, _ = self.unit
        nyquist = self.rate_hz / 2 / scale
        self.cutoff.value = round(nyquist / 4, 6)
        self.cutoff_high.value = round(nyquist / 2, 6)

    # -- widgets --------------------------------------------------------- #
    def _on_output_edited(self, event) -> None:
        if not self._setting_output:
            self._output_auto = not event.new.strip()

    def _set_output(self, path: str) -> None:
        self._setting_output = True
        try:
            self.output_path.value = path
        finally:
            self._setting_output = False

    def _on_interval(self, event=None) -> None:
        """A sample rate entered for the file is this tab's rate too."""
        if self.state.loaded:
            interval = self.state.horiz_interval
            rate = round(1e-6 / interval, 9) if interval else 0.0
            if rate != self.sample_rate.value:
                self.sample_rate.value = rate

    def _on_file(self, event=None) -> None:
        self.spectrum_plot.clear()
        self.spectrogram_plot.clear()
        self.filter_preview_plots.clear()
        self.spectrum_note.object = ""
        self.last_spectrum = None
        if not self.state.loaded:
            return
        interval = self.state.horiz_interval
        rate = round(1e-6 / interval, 9) if interval else 0.0
        if rate != self.sample_rate.value:
            self.sample_rate.value = rate  # resets the cutoffs
        elif not self._spec_or_none():
            self._default_cutoffs()
        self.spectrum_traces.value = min(SPECTRUM_DEFAULT_TRACES, max(self.state.trace_count, 1))
        self.spectrogram_trace.end = max(self.state.trace_count - 1, 0)
        if self.spectrogram_trace.value >= self.state.trace_count:
            self.spectrogram_trace.value = 0
        if self._output_auto:
            self._set_output(str(default_filter_output(self.state.file_path)))

    def _on_rate_changed(self, event=None) -> None:
        self._default_cutoffs()
        self._on_filter_changed()

    def _on_filter_changed(self, event=None) -> None:
        kind, design = self.kind.value, self.design.value
        iir = kind != "notch"
        self.cutoff_high.visible = kind in BAND_KINDS
        self.design.visible = iir
        self.order.visible = iir
        self.ripple.visible = iir and design in ("cheby1", "ellip")
        self.attenuation.visible = iir and design in ("cheby2", "ellip")
        self.notch_q.visible = kind == "notch"
        if event is not None and event.obj is self.design:
            if design == "fir" and self.order.value <= 20:
                self.order.value = 101
            elif design != "fir" and self.order.value > 20:
                self.order.value = 4
        self._update_labels()
        try:
            spec = self.filter_spec()
        except ValueError as exc:
            self.filter_note.object = f"⚠️ {exc}"
        else:
            self.filter_note.object = f"**{spec.describe()}**" + (
                " · forwards and backwards: no time shift, twice the attenuation (dB)"
                if spec.zero_phase
                else " · causal (one pass): the output is delayed, as by an analog filter"
            )
        self._redraw_spectrum()

    def _set_running(self, running: bool) -> None:
        super()._set_running(running)
        self.spectrum_button.disabled = running
        self.spectrogram_button.disabled = running
        self.filter_preview_button.disabled = running

    # -- config ---------------------------------------------------------- #
    def filter_spec(self) -> FilterSpec:
        scale, _ = self.unit
        band = self.kind.value in BAND_KINDS
        return FilterSpec(
            kind=self.kind.value,
            design=self.design.value,
            order=self.order.value,
            cutoff=(self.cutoff.value or 0.0) * scale,
            cutoff_high=(self.cutoff_high.value or 0.0) * scale if band else None,
            sample_rate=self.rate_hz,
            ripple_db=self.ripple.value,
            attenuation_db=self.attenuation.value,
            notch_q=self.notch_q.value,
            zero_phase=self.zero_phase.value,
        )

    def _spec_or_none(self) -> FilterSpec | None:
        try:
            return self.filter_spec()
        except (ValueError, TypeError):
            return None

    def build_config(self, **common) -> FilterConfig:
        spec = self.filter_spec()
        return FilterConfig(
            **common,
            kind=spec.kind,
            design=spec.design,
            order=spec.order,
            cutoff=spec.cutoff,
            cutoff_high=spec.cutoff_high,
            sample_rate=spec.sample_rate,
            ripple_db=spec.ripple_db,
            attenuation_db=spec.attenuation_db,
            notch_q=spec.notch_q,
            zero_phase=spec.zero_phase,
            output_path=self.output_path.value.strip(),
        )

    def apply_config(self, config: FilterConfig) -> None:
        rate = 0.0 if config.sample_rate == 1.0 else config.sample_rate / 1e6
        self.sample_rate.value = rate
        scale, _ = frequency_unit(config.sample_rate)
        self.kind.value = config.kind
        self.design.value = config.design
        self.order.value = config.order
        self.cutoff.value = config.cutoff / scale
        if config.cutoff_high is not None:
            self.cutoff_high.value = config.cutoff_high / scale
        self.ripple.value = config.ripple_db
        self.attenuation.value = config.attenuation_db
        self.notch_q.value = config.notch_q
        self.zero_phase.value = config.zero_phase
        self._output_auto = not config.output_path
        self._set_output(config.resolved_output_path)
        self._on_filter_changed()

    def option_widgets(self):
        return [self.sample_rate]

    # -- spectrum -------------------------------------------------------- #
    def _selected(self) -> tuple[Range, Range]:
        _require_file(self.state)
        trace_range, sample_range = self.ranges.ranges()
        trace_range = trace_range or Range(0, self.state.trace_count)
        sample_range = sample_range or Range(0, self.state.sample_count)
        for name, value, limit in (
            ("trace", trace_range, self.state.trace_count),
            ("sample", sample_range, self.state.sample_count),
        ):
            if not value.is_valid or value.start < 0 or value.end > limit:
                raise ValueError(f"Invalid {name} range {value.as_tuple}.")
        return trace_range, sample_range

    async def _on_spectrum(self, event=None) -> None:
        try:
            trace_range, sample_range = self._selected()
            spec = self.filter_spec() if self.with_filtered.value else None
        except ValueError as exc:
            self._show_message(str(exc), "danger")
            return
        count = min(self.spectrum_traces.value or 1, trace_range.count)
        traces = Range(trace_range.start, trace_range.start + count)
        segment = self.welch_segment.value or None
        file_path, rate, batch_size = self.state.file_path, self.rate_hz, self.batch_size.value

        def job(on_progress):
            return compute_spectrum(
                file_path, traces, sample_range, rate, segment, spec, batch_size, on_progress
            )

        def done(result):
            self.message.visible = False
            self.last_spectrum = result
            self._spectrum_spec = spec
            self._redraw_spectrum()

        await self.run_job("Computing the spectrum…", job, done, "Spectrum")

    def _redraw_spectrum(self) -> None:
        result = self.last_spectrum
        if result is None:
            return
        spec = self._spec_or_none()
        spectra = {"traces": to_db(result.power)}
        if result.filtered is not None and spec == self._spectrum_spec:
            spectra["filtered"] = to_db(result.filtered)
        scale, unit = frequency_unit(result.sample_rate)
        fig, _ = spectrum_figure(
            result.freqs,
            spectra,
            sample_rate=result.sample_rate,
            response=spec.response if spec is not None and spec.sample_rate == result.sample_rate else None,
            edges=spec.edges if spec is not None else (),
        )
        peak_bin = int(np.argmax(result.power[1:])) + 1 if len(result.power) > 1 else 0
        resolution = (result.freqs[1] - result.freqs[0]) / scale if len(result.freqs) > 1 else 0
        stale = (
            "  \nThe filter changed since: *Compute spectrum* again for the filtered curve."
            if result.filtered is not None and "filtered" not in spectra
            else ""
        )
        self.spectrum_note.object = (
            f"Mean of **{result.trace_count:,}** traces, samples "
            f"{result.sample_range.start:,}–{result.sample_range.end:,} · strongest component "
            f"(above DC) at **{result.freqs[peak_bin] / scale:.4g} {unit}** · resolution "
            f"{resolution:.3g} {unit}. Dashed green: the filter's gain; dotted red: its "
            f"cutoffs. Click a legend entry to hide a curve.{stale}"
        )
        self.spectrum_plot[:] = [pn.pane.Bokeh(fig, sizing_mode="stretch_width")]

    def _on_spectrogram(self, event=None) -> None:
        try:
            _, sample_range = self._selected()
            spec = self.filter_spec() if self.with_filtered.value else None
            result = trace_spectrogram(
                self.state.file_path,
                self.spectrogram_trace.value,
                sample_range,
                self.rate_hz,
                self.spectrogram_segment.value,
                spec,
            )
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return
        self.message.visible = False
        title = f"Spectrogram of trace {result.trace_index}" + (" (filtered)" if spec else "")
        fig = spectrogram_figure(
            result.freqs, result.samples, to_db(result.power),
            sample_rate=self.rate_hz, title=title, time_axis=self.state.time_axis(),
        )
        self.spectrogram_plot[:] = [pn.pane.Bokeh(fig, sizing_mode="stretch_width")]

    # -- filter preview -------------------------------------------------- #
    def _on_filter_preview(self, event=None) -> None:
        try:
            config = self.config_from_widgets()
            preview = preview_filter(
                config, self.preview.first_trace.value, self.preview.trace_count.value
            )
        except Exception as exc:
            self._show_message(str(exc), "danger")
            return
        self.message.visible = False
        self.last_preview = preview
        y_label = "Volts" if self.state.is_raw else "Amplitude"
        figures = []
        for title, data in (("Before", preview.before), ("After", preview.after)):
            fig, _ = trace_figure(
                data,
                preview.indices,
                preview.sample_start,
                y_label=y_label,
                height=300,
                time_axis=self.state.time_axis(),
            )
            fig.title.text = f"{title}: traces {preview.indices[0]}–{preview.indices[-1]}"
            figures.append(pn.pane.Bokeh(fig, sizing_mode="stretch_width"))
        self.filter_preview_plots[:] = figures

    # -- running --------------------------------------------------------- #
    def run_analysis(self, config, on_progress) -> FilterReport:
        return run_filter(config, on_progress=on_progress)

    def show_report(self, report: FilterReport) -> None:
        size = memory.format_bytes(Path(report.output_path).stat().st_size)
        self.results[:] = [
            pn.pane.Markdown(
                f"✅ Wrote **{report.trace_count:,}** filtered traces "
                f"(samples {report.sample_range.start:,}–{report.sample_range.end:,}, "
                f"{report.config.filter_spec.describe()}) to `{report.output_path}` ({size}). "
                "Open it like any trace file to analyse the filtered traces."
            )
        ]
        if self.open_output.value and self.on_output is not None:
            self.on_output(report.output_path)

    def __panel__(self):
        spectrum = pn.Card(
            pn.pane.Markdown(
                "Average power spectrum of the selected samples: clock harmonics, "
                "switching noise and interference show up as peaks. Pick a filter "
                "below to see its gain on top."
            ),
            pn.FlexBox(
                self.spectrum_traces, self.welch_segment, self.with_filtered,
                self.spectrum_button, align_items="flex-end", sizing_mode="stretch_width",
            ),
            self.spectrum_note,
            self.spectrum_plot,
            pn.FlexBox(
                self.spectrogram_trace, self.spectrogram_segment, self.spectrogram_button,
                align_items="flex-end", sizing_mode="stretch_width",
            ),
            self.spectrogram_plot,
            title="Spectrum",
            collapsible=True,
            sizing_mode="stretch_width",
        )
        filter_card = pn.Card(
            pn.FlexBox(*self.filter_widgets(), align_items="flex-end", sizing_mode="stretch_width"),
            self.filter_note,
            pn.Row(
                self.filter_preview_button,
                pn.pane.Markdown(
                    "filters the traces plotted above, without writing anything", margin=(8, 10)
                ),
            ),
            self.filter_preview_plots,
            pn.Row(self.output_path, self.open_output, sizing_mode="stretch_width"),
            pn.Row(
                self.run_button,
                self.cancel_button,
                pn.Spacer(width=20),
                self.save_config,
                self.export_notebook,
                self.load_config,
                align="end",
            ),
            self.memory_note,
            title="Filter",
            collapsible=True,
            sizing_mode="stretch_width",
        )
        return pn.Column(
            pn.Card(self.preview, title=self.preview_title, collapsible=True, sizing_mode="stretch_width"),
            pn.FlexBox(self.ranges.row(), self.batch_size, self.sample_rate, sizing_mode="stretch_width"),
            self.progress,
            self.progress_text,
            self.message,
            self.notification_note,
            spectrum,
            filter_card,
            self.results,
            sizing_mode="stretch_width",
        )


# ---------------------------------------------------------------------- #
# AES key schedule
# ---------------------------------------------------------------------- #
def _round_label(key_length: int, key_round: int) -> str:
    if key_length == 32:
        return f"K{key_round} | K{key_round + 1}" + (" (master)" if key_round == 0 else "")
    return f"K{key_round}" + (" (master)" if key_round == 0 else "")


def refresh_target_options(
    select, include_keyed: bool = False, data_field: str | None = None
) -> None:
    """Re-list the targets in ``select`` (after custom targets or the known
    data changed), keeping the chosen one if it still exists."""
    options = target_options(include_keyed=include_keyed, data_field=data_field)
    current = merged_target(select.value)
    select.options = options
    select.value = current if current in options.values() else "SboxOutput"


class CustomTargetsTab(pn.viewable.Viewer):
    """Write your own target (intermediate value) in Python and use it in
    CPA and SNR like the built-in ones."""

    help_text = (
        "Write a class that subclasses `Target`; its `calculate` gets the known "
        "data rows (`known_data`, traces × 16 bytes), the byte position and one key "
        "guess, and returns one byte value (0-255) per trace. `np`, `Target`, `SBOX`, "
        "`INV_SBOX`, `shift_rows`, `inverse_shift_rows`, `mix_columns` and "
        "`inverse_mix_columns` are already imported. The first line of the class "
        "docstring is shown next to its name in the Target lists.  \n"
        "**Add** checks the class on random data, then adds it to the Target lists of "
        "the CPA and SNR tabs. Targets are kept for the next session, and exported "
        "notebooks include their code. The code runs as ordinary Python on this "
        "computer: only add code you wrote or trust."
    )

    def __init__(self, on_change=None, **params):
        super().__init__(**params)
        self.on_change = on_change
        self.editor = pn.widgets.CodeEditor(
            value=custom_targets.TEMPLATE,
            language="python",
            height=280,
            sizing_mode="stretch_width",
        )
        self.check_button = pn.widgets.Button(label="Check", width=100)
        self.add_button = pn.widgets.Button(label="Add / update target", color="primary", width=170)
        self.new_button = pn.widgets.Button(label="New", width=80)
        self.targets = pn.widgets.Select(label="Custom targets", options=[], size=6, width=300)
        self.edit_button = pn.widgets.Button(label="Edit", width=80)
        self.remove_button = pn.widgets.Button(label="Remove", color="danger", width=90)
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")

        self.check_button.on_click(self._on_check)
        self.add_button.on_click(self._on_add)
        self.new_button.on_click(self._on_new)
        self.edit_button.on_click(self._on_edit)
        self.remove_button.on_click(self._on_remove)
        self._refresh_list()

    def _show(self, text: str, kind: str) -> None:
        self.message.object = text
        self.message.alert_type = kind
        self.message.visible = True

    def _refresh_list(self) -> None:
        names = list(custom_targets.custom_targets())
        self.targets.options = names
        if names and self.targets.value not in names:
            self.targets.value = names[-1]
        for button in (self.edit_button, self.remove_button):
            button.disabled = not names

    def _changed(self) -> None:
        self._refresh_list()
        if self.on_change is not None:
            self.on_change()

    def _on_check(self, event=None) -> None:
        try:
            custom = custom_targets.compile_target(self.editor.value)
        except ValueError as exc:
            self._show(str(exc), "danger")
            return
        self._show(f"`{custom.name}` works on test data. Press **Add** to use it.", "success")

    def _on_add(self, event=None) -> None:
        try:
            custom = custom_targets.compile_target(self.editor.value)
            replacing = custom_targets.is_custom(custom.name)
            custom_targets.define_target(self.editor.value)
        except ValueError as exc:
            self._show(str(exc), "danger")
            return
        self.targets.value = None
        self._changed()
        self.targets.value = custom.name
        verb = "Updated" if replacing else "Added"
        self._show(
            f"{verb} target `{custom.name}`; choose it in the CPA or SNR tab's Target list.",
            "success",
        )

    def _on_new(self, event=None) -> None:
        self.editor.value = custom_targets.TEMPLATE
        self.message.visible = False

    def _on_edit(self, event=None) -> None:
        custom = custom_targets.custom_targets().get(self.targets.value)
        if custom is not None:
            self.editor.value = custom.source
            self.message.visible = False

    def _on_remove(self, event=None) -> None:
        name = self.targets.value
        if not name:
            return
        try:
            custom_targets.remove_target(name)
        except ValueError as exc:
            self._show(str(exc), "danger")
            return
        self._changed()
        self._show(f"Removed target `{name}`.", "info")

    def __panel__(self):
        return pn.Column(
            pn.pane.Markdown(self.help_text),
            self.editor,
            pn.Row(self.new_button, self.check_button, self.add_button),
            self.message,
            pn.Row(self.targets, pn.Column(self.edit_button, self.remove_button)),
            sizing_mode="stretch_width",
        )


_COPY_ICON = (
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{}</svg>'
)
_COPY_SHAPE = _COPY_ICON.format(
    '<rect x="9" y="9" width="12" height="12" rx="2"/>'
    '<path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>'
)
_COPIED_SHAPE = _COPY_ICON.format('<path d="M5 12l5 5L20 7"/>')

# Runs in the browser, on the click itself: browsers may refuse clipboard access
# after a round trip to Python. navigator.clipboard only exists on localhost and
# https, so the app opened from another machine needs the textarea.
_COPY_SCRIPT = """
const button = this, text = button.dataset.copy;
const done = () => {
  button.classList.add('copied');
  button.children[0].style.display = 'none';
  button.children[1].style.display = '';
  setTimeout(() => {
    button.classList.remove('copied');
    button.children[0].style.display = '';
    button.children[1].style.display = 'none';
  }, 1200);
};
const fallback = () => {
  const area = document.createElement('textarea');
  area.value = text;
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.appendChild(area);
  area.select();
  if (document.execCommand('copy')) done();
  area.remove();
};
if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, fallback);
else fallback();
"""


def copy_button_html(text: str, label: str) -> str:
    """An icon button for an HTML table cell that copies ``text``."""
    return (
        f'<button type="button" title="{escape(label)}" aria-label="{escape(label)}" '
        f'data-copy="{escape(text)}" onclick="{escape(_COPY_SCRIPT)}" '
        'style="border:0;background:none;color:inherit;cursor:pointer;padding:0 4px;'
        'line-height:0;vertical-align:middle">'
        f'<span>{_COPY_SHAPE}</span><span style="display:none;color:#2ca02c">{_COPIED_SHAPE}</span>'
        "</button>"
    )


class KeyScheduleTab(pn.viewable.Viewer):
    """Expand an AES-128/256 key (or a recovered round key) into every round key."""

    def __init__(self, state: ProjectState, **params):
        super().__init__(**params)
        self.key = KeyInput(state, label="Key (hex, 16 or 32 bytes)", width=480)
        self.key_round = pn.widgets.Select(
            label="The key is",
            options={_round_label(16, r): r for r in key_rounds(16)},
            value=0,
            width=180,
            description="Which round key(s) you entered: the master key, or e.g. "
            "the last round key recovered by a CPA on the ciphertext.",
        )
        self.message = pn.pane.Alert(visible=False, sizing_mode="stretch_width")
        self.table = pn.widgets.Tabulator(
            pd.DataFrame(columns=["Round", "Round key", "Copy"]),
            show_index=False,
            disabled=True,
            formatters={"Copy": {"type": "html"}},
            visible=False,
            layout="fit_data_table",
        )
        self.master = pn.pane.Markdown(margin=(0, 10))
        self.key.text.param.watch(self._update, "value")
        self.key_round.param.watch(self._update, "value")

    def _parse(self, text: str) -> bytes:
        cleaned = "".join(text.split()).replace(":", "").replace(",", "")
        if cleaned.lower().startswith("0x"):
            cleaned = cleaned[2:]
        try:
            key = bytes.fromhex(cleaned)
        except ValueError:
            raise ValueError("The key must be hex digits.") from None
        if len(key) not in (16, 32):
            raise ValueError(
                f"The key is {len(key)} bytes: AES-128 needs 16, AES-256 needs 32."
            )
        return key

    def _set_round_options(self, key_length: int) -> None:
        options = {_round_label(key_length, r): r for r in key_rounds(key_length)}
        if self.key_round.options != options:
            value = self.key_round.value
            self.key_round.options = options
            if value not in options.values():
                self.key_round.value = 0

    def _clear(self) -> None:
        self.table.visible = False
        self.master.object = ""

    def _update(self, event=None) -> None:
        text = (self.key.text.value or "").strip()
        self.message.visible = False
        if not text:
            self._clear()
            return
        try:
            key = self._parse(text)
            self._set_round_options(len(key))
            keys = round_keys(key, self.key_round.value)
        except ValueError as exc:
            self._clear()
            self.message.object = str(exc)
            self.message.alert_type = "warning"
            self.message.visible = True
            return
        size = "AES-128" if len(key) == 16 else "AES-256"
        master = keys[0] + keys[1] if len(key) == 32 else keys[0]
        self.master.object = f"**{size}** master key: `{master.hex(' ').upper()}`"
        self.table.value = pd.DataFrame(
            {
                "Round": [f"K{r}" for r in range(len(keys))],
                "Round key": [k.hex(" ").upper() for k in keys],
                # without spaces, so it can be pasted into other tools too
                "Copy": [copy_button_html(k.hex().upper(), f"Copy K{r}") for r, k in enumerate(keys)],
            }
        )
        self.table.visible = True

    def __panel__(self):
        return pn.Column(
            pn.Row(self.key.row(), self.key_round, align="end"),
            self.message,
            self.master,
            self.table,
            sizing_mode="stretch_width",
        )


# ---------------------------------------------------------------------- #
# The app
# ---------------------------------------------------------------------- #
class ScapyterApp(pn.viewable.Viewer):
    def __init__(self, file_path: str | None = None, **params):
        super().__init__(**params)
        self.target_problems = custom_targets.load_saved()
        self.state = ProjectState()
        self.project = ProjectPanel(self.state)
        self.viewer = TraceViewer(self.state)
        self.metadata = MetadataInspector(self.state)
        self.tvla = TvlaTab(self.state)
        self.snr = SnrTab(self.state)
        self.cpa = CpaTab(self.state)
        self.chosen = ChosenTab(self.state)
        self.resync = ResyncTab(self.state, on_output=self.project.load)
        self.elastic = ElasticTab(self.state, on_output=self.project.load)
        self.slice = SliceTab(self.state, on_output=self.project.load)
        self.frequency = FrequencyTab(self.state, on_output=self.project.load)
        self.key_schedule = KeyScheduleTab(self.state)
        self.custom_targets = CustomTargetsTab(on_change=self._on_targets_changed)
        self.notifications = NotificationsTab()
        if self.target_problems:
            self.custom_targets._show(
                "Some saved custom targets could not be defined:  \n"
                + "  \n".join(f"- {p}" for p in self.target_problems),
                "warning",
            )
        if file_path:
            self.project.load(str(file_path))

    def _on_targets_changed(self) -> None:
        self.cpa.data_source.relabel_targets()
        self.snr.data_source.relabel_targets()

    def __panel__(self):
        return pn.Column(
            pn.pane.Markdown("## scapyter"),
            self.project,
            pn.Tabs(
                (
                    "Traces",
                    pn.Column(
                        self.viewer,
                        pn.Card(
                            self.metadata,
                            title="Metadata: what each field holds",
                            collapsible=True,
                            sizing_mode="stretch_width",
                        ),
                        sizing_mode="stretch_width",
                    ),
                ),
                ("Slice", self.slice),
                (
                    "Resync",
                    pn.Tabs(
                        ("Shift (cross-correlation)", self.resync),
                        ("Elastic (DTW)", self.elastic),
                        dynamic=False,
                        sizing_mode="stretch_width",
                    ),
                ),
                ("Frequency", self.frequency),
                ("TVLA", self.tvla),
                ("SNR", self.snr),
                ("CPA", self.cpa),
                ("Chosen input", self.chosen),
                ("Key schedule", self.key_schedule),
                ("Custom targets", self.custom_targets),
                ("Notifications", self.notifications),
                dynamic=False,
                sizing_mode="stretch_width",
            ),
            sizing_mode="stretch_width",
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="scapyter side-channel analysis GUI")
    parser.add_argument("file", nargs="?", help="trace file (.h5) to open")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    pn.extension("tabulator", notifications=True, sizing_mode="stretch_width")
    pn.serve(
        lambda: ScapyterApp(args.file).__panel__(),
        port=args.port,
        show=not args.no_browser,
        title="scapyter",
    )


if __name__ == "__main__":
    main()
