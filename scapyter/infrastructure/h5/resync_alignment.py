"""Resync alignment files: aligned traces without copying them.

An alignment file is a small HDF5 file next to a trace file. It records, for
each trace kept, its index in the trace file and the shift that aligns it.
``ResyncedReader`` reads the original file and applies the shifts as traces
are read, so every analysis sees aligned traces while the capture itself is
never modified or duplicated::

    reader = open_project_file("traces.resync.h5")   # an aligned view
    reader.get_batch(Range(0, 100), Range(500, 900))

Layout::

    /                   attrs: format, version, source_file (relative),
                               source_file_abs, source_trace_count,
                               source_sample_count, fingerprint, pad_mode,
                               config (JSON, optional)
    /source_trace       int64, index in the trace file of each kept trace
    /shift              int64, samples the trace is moved left (right if < 0);
                        float64 for sub-sample alignment (format version 2):
                        traces are then interpolated as they are read
    /score              float32, match quality (NCC) of each kept trace

The fingerprint (shape plus a hash of a few samples) catches an alignment file
being used with a different or modified trace file.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.signal_processing.resync.shift import CUBIC_MARGIN, is_integral, shifted_window
from scapyter.domain.value_object import Batch, Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader

FORMAT = "scapyter-resync"
VERSION = 2  # 2 adds fractional shifts; files with whole shifts are still written as 1
PAD_MODES = ("edge", "zero")
_FINGERPRINT_SAMPLES = 4096  # per probed trace, from each end


def is_resync_file(path: str | Path) -> bool:
    path = Path(path).expanduser()
    if not path.is_file() or not h5py.is_hdf5(path):
        return False
    with h5py.File(path, "r") as hf:
        return hf.attrs.get("format") == FORMAT


def fingerprint(path: str | Path) -> str:
    """Shape plus a hash of the ends of the first, middle and last traces."""
    with h5py.File(Path(path).expanduser(), "r") as hf:
        traces = hf["traces"]
        n, s = traces.shape
        digest = hashlib.sha256(f"{n}x{s}:{traces.dtype}".encode())
        k = min(_FINGERPRINT_SAMPLES, s)
        for row in sorted({0, n // 2, n - 1}) if n else ():
            digest.update(np.ascontiguousarray(traces[row, :k]).tobytes())
            digest.update(np.ascontiguousarray(traces[row, s - k :]).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ResyncAlignment:
    source_trace: np.ndarray  # increasing indices into the trace file
    shift: np.ndarray
    score: np.ndarray
    pad_mode: str
    source_trace_count: int
    source_sample_count: int
    fingerprint: str
    config_json: str = ""

    def __post_init__(self):
        source = np.asarray(self.source_trace, dtype=np.int64)
        object.__setattr__(self, "source_trace", source)
        shift = np.asarray(self.shift)
        shift = shift.astype(np.int64) if is_integral(shift) else shift.astype(np.float64)
        object.__setattr__(self, "shift", shift)
        object.__setattr__(self, "score", np.asarray(self.score, dtype=np.float32))
        if not (len(source) == len(self.shift) == len(self.score)):
            raise ValueError("source_trace, shift and score must have the same length")
        if self.pad_mode not in PAD_MODES:
            raise ValueError(f"pad_mode must be one of {PAD_MODES}, got {self.pad_mode!r}")
        if len(source) and (
            np.any(np.diff(source) <= 0)
            or source[0] < 0
            or source[-1] >= self.source_trace_count
        ):
            raise ValueError("source_trace must be increasing indices within the trace file")

    @property
    def trace_count(self) -> int:
        return len(self.source_trace)

    @property
    def fractional(self) -> bool:
        """Sub-sample shifts: traces are interpolated, so they come out as
        floats (and raw ADC codes can't be kept)."""
        return self.shift.dtype.kind == "f"

    # -- files ------------------------------------------------------------ #
    def save(self, path: str | Path, source_file: str | Path) -> Path:
        """Write the alignment for ``source_file`` to ``path`` (replacing it)."""
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        source_abs = Path(source_file).expanduser().resolve()
        partial = path.with_name(path.name + ".part")
        try:
            with h5py.File(partial, "w") as hf:
                hf.attrs["format"] = FORMAT
                hf.attrs["version"] = VERSION if self.fractional else 1
                hf.attrs["source_file"] = os.path.relpath(source_abs, path.parent.resolve())
                hf.attrs["source_file_abs"] = str(source_abs)
                hf.attrs["source_trace_count"] = self.source_trace_count
                hf.attrs["source_sample_count"] = self.source_sample_count
                hf.attrs["fingerprint"] = self.fingerprint
                hf.attrs["pad_mode"] = self.pad_mode
                hf.attrs["config"] = self.config_json
                hf.create_dataset("source_trace", data=self.source_trace)
                hf.create_dataset("shift", data=self.shift)
                hf.create_dataset("score", data=self.score)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path) -> tuple["ResyncAlignment", Path]:
        """The alignment and the path of its trace file."""
        path = Path(path).expanduser()
        with h5py.File(path, "r") as hf:
            if hf.attrs.get("format") != FORMAT:
                raise ValueError(f"{path.name} is not a resync alignment file")
            version = int(hf.attrs["version"])
            if version > VERSION:
                raise ValueError(
                    f"{path.name} was written by a newer scapyter (alignment format v{version})"
                )
            alignment = cls(
                source_trace=hf["source_trace"][()],
                shift=hf["shift"][()],
                score=hf["score"][()],
                pad_mode=str(hf.attrs["pad_mode"]),
                source_trace_count=int(hf.attrs["source_trace_count"]),
                source_sample_count=int(hf.attrs["source_sample_count"]),
                fingerprint=str(hf.attrs["fingerprint"]),
                config_json=str(hf.attrs.get("config", "")),
            )
            relative = path.parent / str(hf.attrs["source_file"])
            absolute = Path(str(hf.attrs["source_file_abs"]))
        # next to the alignment first, so a folder can be moved as a whole
        for candidate in (relative, absolute):
            if candidate.exists():
                return alignment, candidate.resolve()
        raise FileNotFoundError(
            f"Trace file for {path.name} not found (looked for {relative} and {absolute})"
        )

    def check_source(self, source_file: str | Path) -> None:
        if fingerprint(source_file) != self.fingerprint:
            raise ValueError(
                f"{Path(source_file).name} is not the trace file this alignment was "
                "made for (or it has been modified since); run resync again."
            )


class ResyncedReader(ProjectFileReader):
    """A trace file seen through an alignment: shifted, with dropped traces
    left out. Behaves like ``H5ProjectFileReader``; trace numbers count only
    the kept traces."""

    def __init__(
        self,
        alignment: ResyncAlignment,
        source: H5ProjectFileReader,
        file_path: str = "",
    ):
        shape = (source.trace_count, source.sample_count)
        if shape != (alignment.source_trace_count, alignment.source_sample_count):
            source.close()
            raise ValueError(
                f"The alignment is for a {alignment.source_trace_count} x "
                f"{alignment.source_sample_count} trace file, not {shape[0]} x {shape[1]}"
            )
        self.alignment = alignment
        self.source = source
        self.file_path = file_path
        self.source_path = source.file_path

    # -- shape and metadata ---------------------------------------------- #
    @property
    def trace_count(self) -> int:
        return self.alignment.trace_count

    @property
    def sample_count(self) -> int:
        return self.source.sample_count

    @property
    def metadata_names(self) -> list[str]:
        return self.source.metadata_names

    def metadata_layout(self, name: str):
        return self.source.metadata_layout(name)

    @property
    def is_raw(self) -> bool:
        return self.source.is_raw

    @property
    def scaling(self):
        return self.source.scaling

    @property
    def as_volts(self) -> bool:
        return self.source.as_volts

    @property
    def horiz_interval(self) -> float | None:
        return self.source.horiz_interval

    @property
    def time_origin(self) -> float | None:
        return self.source.time_origin

    def _rows(self, trace_range: Range) -> np.ndarray:
        if trace_range.start < 0 or trace_range.end > self.trace_count or trace_range.start > trace_range.end:
            raise ValueError(
                f"trace range {trace_range.as_tuple} is outside the {self.trace_count} aligned traces"
            )
        return self.alignment.source_trace[trace_range.start : trace_range.end]

    def get_metadata(self, name: str, trace_range: Range):
        rows = self._rows(trace_range)
        if len(rows) == 0:
            return self.source.get_metadata(name, Range(0, 0))
        block = self.source.get_metadata(name, Range(int(rows[0]), int(rows[-1]) + 1))
        return np.asarray(block)[rows - rows[0]]

    def get_previous_metadata(self, name: str, trace_range: Range) -> np.ndarray:
        """As ``H5ProjectFileReader.get_previous_metadata``: the trace captured
        before, even if the alignment dropped that one."""
        rows = self._rows(trace_range)
        if len(rows) == 0:
            return self.source.get_previous_metadata(name, Range(0, 0))
        block = self.source.get_previous_metadata(name, Range(int(rows[0]), int(rows[-1]) + 1))
        return block[rows - rows[0]]

    # -- traces ------------------------------------------------------------ #
    def get_single_batch(self, index: int, sample_range: Range | None = None) -> Batch:
        return self.get_batch(Range(index, index + 1), sample_range)

    def get_batch(self, trace_range: Range, sample_range: Range | None = None) -> Batch:
        n_samples = self.sample_count
        sample_range = sample_range or Range(0, n_samples)
        a, b = sample_range.start, sample_range.end
        if a < 0 or b > n_samples or a > b:
            raise ValueError(f"sample range {sample_range.as_tuple} is outside the trace")
        rows = self._rows(trace_range)
        shifts = self.alignment.shift[trace_range.start : trace_range.end]
        indices = range(trace_range.start, trace_range.end)

        if len(rows) == 0:
            empty = self.source.get_batch(Range(0, 0), sample_range)
            return Batch(indices=indices, traces=empty.traces, metadata=empty.metadata)

        # One read covering every trace's shifted window (plus the samples
        # interpolation needs). It includes sample 0 / the last sample
        # whenever a window runs off that end (edge fill).
        before, after = CUBIC_MARGIN if self.alignment.fractional else (0, 0)
        lo = int(np.clip(np.floor(a + shifts.min()) - before, 0, n_samples - 1))
        hi = int(np.clip(np.floor(b + shifts.max()) + 1 + after, lo + 1, n_samples))
        block = self.source.get_batch(Range(int(rows[0]), int(rows[-1]) + 1), Range(lo, hi))
        select = rows - rows[0]
        contiguous = len(rows) == rows[-1] - rows[0] + 1
        traces = block.traces if contiguous else block.traces[select]

        dtype = np.result_type(traces.dtype, np.float32) if self.alignment.fractional else traces.dtype
        out = np.empty((len(rows), b - a), dtype=dtype)
        zero = self.alignment.pad_mode == "zero"
        for i, shift in enumerate(shifts):
            shifted_window(traces[i], lo, a + shift, b - a, n_samples, zero, out=out[i])

        metadata = {
            name: (values if contiguous else np.asarray(values)[select])
            for name, values in block.metadata.items()
        }
        return Batch(indices=indices, traces=out, metadata=metadata)

    def close(self):
        self.source.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def open_for_export(path: str | Path):
    """Open a trace or alignment file for copying its traces: as stored (raw
    ADC codes stay raw), unless sub-sample shifts make them floats (volts)."""
    reader = open_project_file(path, as_volts=False)
    if getattr(reader, "alignment", None) is not None and reader.alignment.fractional:
        reader.close()
        reader = open_project_file(path, as_volts=True)
    return reader


def open_project_file(path: str | Path, as_volts: bool = True):
    """Open a trace file, or an alignment file as aligned traces."""
    path = str(Path(path).expanduser())
    if is_resync_file(path):
        alignment, source_path = ResyncAlignment.load(path)
        alignment.check_source(source_path)
        return ResyncedReader(alignment, H5ProjectFileReader(str(source_path), as_volts), path)
    return H5ProjectFileReader(path, as_volts)
