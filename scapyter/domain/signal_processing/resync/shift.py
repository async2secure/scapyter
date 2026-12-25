"""Shifting traces by whole or fractional numbers of samples.

``out[k] = trace[first + k]``. Positions before the trace take its first
sample (``zero_fill=False``) or 0, positions after it its last sample or 0.
A fractional position is interpolated with the 4-tap cubic convolution
kernel (Keys, a = -0.5): exact for straight lines and smooth curves, and
only slightly low-pass near the Nyquist frequency (unlike linear
interpolation, which averages neighbouring samples).
"""

import numpy as np

# samples needed before / after a window to interpolate a fractional shift
CUBIC_MARGIN = (1, 2)


def is_integral(shifts) -> bool:
    shifts = np.asarray(shifts)
    return shifts.dtype.kind in "iu" or bool(np.all(shifts == np.round(shifts)))


def cubic_weights(fraction: float) -> np.ndarray:
    """Weights of samples x[-1], x[0], x[1], x[2] for the value at x[fraction]."""
    t = float(fraction)
    a = -0.5
    return np.array(
        [
            a * t**3 - 2 * a * t**2 + a * t,
            (a + 2) * t**3 - (a + 3) * t**2 + 1,
            -(a + 2) * t**3 + (2 * a + 3) * t**2 - a * t,
            -a * t**3 + a * t**2,
        ]
    )


def shifted_window(
    row: np.ndarray,
    row_start: int,
    first: float,
    width: int,
    n_samples: int,
    zero_fill: bool = False,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """``width`` samples of a trace from (possibly fractional) position
    ``first``. ``row`` holds the trace's samples from ``row_start``; it must
    cover every position the window needs, clipped to [0, n_samples), plus
    ``CUBIC_MARGIN`` around it when ``first`` is fractional."""
    if out is None:
        dtype = row.dtype if float(first).is_integer() else np.result_type(row.dtype, np.float32)
        out = np.empty(width, dtype=dtype)
    whole = int(np.floor(first))
    fraction = float(first) - whole
    if fraction == 0.0:
        _integer_window(row, row_start, whole, n_samples, zero_fill, out)
        return out
    positions = np.arange(whole - CUBIC_MARGIN[0], whole + width + CUBIC_MARGIN[1])
    values = row[np.clip(positions, 0, n_samples - 1) - row_start].astype(np.float64)
    if zero_fill:
        values[(positions < 0) | (positions >= n_samples)] = 0.0
    w = cubic_weights(fraction)
    out[:] = w[0] * values[:-3] + w[1] * values[1:-2] + w[2] * values[2:-1] + w[3] * values[3:]
    return out


def _integer_window(row, row_start, first, n_samples, zero_fill, out) -> None:
    width = len(out)
    head = min(max(0, -first), width)  # before sample 0
    tail_start = max(head, min(width, n_samples - first))  # from sample n_samples on
    if tail_start > head:
        out[head:tail_start] = row[first + head - row_start : first + tail_start - row_start]
    if head:
        out[:head] = 0 if zero_fill else row[0 - row_start]
    if tail_start < width:
        out[tail_start:] = 0 if zero_fill else row[n_samples - 1 - row_start]


def shift_trace(trace: np.ndarray, shift: float, pad_mode: str = "edge") -> np.ndarray:
    """Move ``trace`` left by ``shift`` samples (right if negative), no
    wraparound. Fractional shifts are interpolated (see module docs)."""
    trace = np.asarray(trace)
    return shifted_window(trace, 0, shift, len(trace), len(trace), pad_mode == "zero")
