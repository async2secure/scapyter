"""Inspect a trace file's metadata, and check a field can be the known data.

Only metadata is read (never traces), in chunks, so this stays quick for
large captures::

    with open_project_file("traces.h5") as reader:
        for info in inspect_metadata(reader):
            print(info.name, info.width, info.varying_columns)
        check_known_data(reader, "masked_input", "SboxOutput", (0, 1, 2))
"""

from dataclasses import dataclass

import numpy as np

from scapyter.domain.value_object import Range

SCAN_CHUNK = 100_000  # traces of metadata per read
DISTINCT_LIMIT = 1_000_000  # count distinct rows only up to this many traces

# targets that rearrange the whole 16-byte block (ShiftRows), so need every column
FULL_BLOCK_TARGETS = frozenset(
    {
        "InverseShiftRowInvSboxOutput",
        "ShiftRowsInvSboxXor",
        "DecryptLastRoundHD",
        "DecryptRound13HD",
    }
)


@dataclass(frozen=True)
class FieldLayout:
    """What a field looks like, known without reading its values."""

    name: str
    stored_name: str  # name in the file (e.g. "plain_text" for "plaintext")
    shape: tuple[int, ...]  # per trace: () one value, (16,) a block
    dtype: np.dtype

    @property
    def width(self) -> int:
        """Values per trace (columns)."""
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def is_integer(self) -> bool:
        return np.issubdtype(self.dtype, np.integer) or self.dtype == np.bool_


@dataclass(frozen=True)
class FieldInfo:
    layout: FieldLayout
    scanned: Range  # traces the statistics below cover
    minimum: float | None  # None for non-numeric fields
    maximum: float | None
    varying: np.ndarray | None  # bool per column: changes between traces
    distinct: int | None  # distinct rows (None if too many traces to count)

    @property
    def name(self) -> str:
        return self.layout.name

    @property
    def varying_columns(self) -> list[int]:
        return [] if self.varying is None else np.flatnonzero(self.varying).tolist()


def field_layout(reader, name: str) -> FieldLayout:
    stored, shape, dtype = reader.metadata_layout(name)
    return FieldLayout(name=name, stored_name=stored, shape=shape, dtype=np.dtype(dtype))


def _as_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return values.reshape(len(values), -1)


def _chunks(trace_range: Range):
    for start in range(trace_range.start, trace_range.end, SCAN_CHUNK):
        yield Range(start, min(start + SCAN_CHUNK, trace_range.end))


def inspect_field(reader, name: str, trace_range: Range | None = None) -> FieldInfo:
    layout = field_layout(reader, name)
    trace_range = trace_range or Range(0, reader.trace_count)
    numeric = np.issubdtype(layout.dtype, np.number) or layout.dtype == np.bool_
    count_distinct = trace_range.count <= DISTINCT_LIMIT

    minimum = maximum = first = varying = None
    distinct_rows = []
    for chunk in _chunks(trace_range):
        rows = _as_rows(reader.get_metadata(name, chunk))
        if len(rows) == 0:
            continue
        if first is None:
            first = rows[0]
            varying = np.zeros(rows.shape[1], bool)
        varying |= np.any(rows != first, axis=0)
        if numeric:
            lo, hi = rows.min(), rows.max()
            minimum = lo if minimum is None else min(minimum, lo)
            maximum = hi if maximum is None else max(maximum, hi)
        if count_distinct:
            distinct_rows.append(np.unique(rows, axis=0))

    distinct = None
    if count_distinct:
        distinct = len(np.unique(np.concatenate(distinct_rows), axis=0)) if distinct_rows else 0
    as_float = (lambda v: None if v is None else float(v))
    return FieldInfo(
        layout=layout,
        scanned=trace_range,
        minimum=as_float(minimum),
        maximum=as_float(maximum),
        varying=varying,
        distinct=distinct,
    )


def inspect_metadata(reader, trace_range: Range | None = None) -> list[FieldInfo]:
    return [inspect_field(reader, name, trace_range) for name in reader.metadata_names]


def columns_needed(target: str, byte_locations) -> int:
    if target in FULL_BLOCK_TARGETS:
        return 16
    return max(byte_locations) + 1


def layout_problem(layout: FieldLayout, target: str, byte_locations) -> str | None:
    """Why ``layout`` can't be the known data, judged without reading values."""
    return _layout_problem(
        layout, columns_needed(target, byte_locations), target in FULL_BLOCK_TARGETS
    )


def block_layout_problem(layout: FieldLayout) -> str | None:
    """Why ``layout`` can't be a chosen-input attack's known data (a whole
    16-byte block per trace), judged without reading values."""
    return _layout_problem(layout, 16, full_block=True)


def _layout_problem(layout: FieldLayout, needed: int, full_block: bool) -> str | None:
    if not layout.is_integer:
        return f"holds {layout.dtype} values, needs bytes (0-255)"
    if len(layout.shape) != 1:
        if not layout.shape:
            return "has one value per trace, needs a row of bytes"
        return f"has {len(layout.shape)} dimensions per trace, needs one row of bytes"
    if layout.width < needed:
        what = "one value" if layout.width == 1 else f"{layout.width} values"
        reason = "the whole block" if full_block else f"byte {needed - 1}"
        return f"has {what} per trace, needs {needed} for {reason}"
    return None


def check_known_data(reader, name: str, target: str, byte_locations, trace_range=None) -> None:
    """Raise ValueError if field ``name`` can't feed ``target`` for these bytes."""
    if name not in reader.metadata_names:
        raise ValueError(
            f"The trace file has no {name!r} metadata. Available: {reader.metadata_names}"
        )
    layout = field_layout(reader, name)
    problem = layout_problem(layout, target, byte_locations)
    if problem is None and layout.dtype != np.uint8:
        # other integer types: the values must still fit in a byte
        info = inspect_field(reader, name, trace_range)
        if info.minimum is not None and (info.minimum < 0 or info.maximum > 255):
            problem = f"has values {info.minimum:g}..{info.maximum:g}, needs 0-255"
    if problem is not None:
        raise ValueError(f"Metadata field {name!r} can't be the known data: it {problem}.")


def format_values(values) -> list[str]:
    """One display string per trace: hex for byte rows, plain otherwise."""
    rows = np.asarray(values)
    if rows.ndim == 1:
        return [str(v) for v in rows.tolist()]
    rows = rows.reshape(len(rows), -1)
    is_bytes = rows.dtype == np.uint8 or (
        np.issubdtype(rows.dtype, np.integer) and rows.size and rows.min() >= 0 and rows.max() <= 255
    )
    if is_bytes:
        return [row.astype(np.uint8).tobytes().hex(" ") for row in rows]
    return [" ".join(str(v) for v in row.tolist()) for row in rows]


def describe_columns(columns: list[int], width: int) -> str:
    """``[0, 1, 2, 5]`` -> ``"0-2, 5"``; all/none spelled out."""
    if width and len(columns) == width:
        return "all" if width > 1 else "yes"
    if not columns:
        return "none" if width > 1 else "no"
    parts, start = [], columns[0]
    for prev, cur in zip(columns, columns[1:] + [None]):
        if cur != prev + 1 if cur is not None else True:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = cur
    return ", ".join(parts)
