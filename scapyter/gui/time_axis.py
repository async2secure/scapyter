"""Sample numbers as oscilloscope time.

A trace file may record its sample period (``horiz_interval``) and the time
of sample 0 relative to the trigger (``trigger_offset_s``). With both, sample
``n`` was taken at ``origin + n * interval`` seconds from the trigger, the
time an oscilloscope shows under its grid. Plots keep sample numbers as their
x coordinates and only label the axis in time, with ticks one division apart
from the first sample (``-98 ms, -88 ms, … 2 ms`` at 10 ms/div), as on the
scope screen.
"""

import math
import re
from dataclasses import dataclass

DIVISIONS = 10  # horizontal divisions across the screen, as on a scope
MANTISSAS = (1, 2, 5)  # time/div steps: 1, 2, 5, 10, 20, 50, ...

TIME_UNITS = ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns"), (1e-12, "ps"))
_UNIT_SCALES = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ns": 1e-9, "ps": 1e-12}
_TIME_RE = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ]*)\s*$")


@dataclass(frozen=True)
class TimeAxis:
    """Sample ``n`` is at ``origin + n * interval`` seconds.

    ``from_trigger`` says whether ``origin`` is the time of sample 0 relative
    to the trigger (recorded or entered); without it times count from the
    first sample.
    """

    interval: float
    origin: float = 0.0
    from_trigger: bool = False

    def __post_init__(self):
        if not (self.interval > 0 and math.isfinite(self.interval)):
            raise ValueError("The sample period must be a positive number of seconds.")
        if not math.isfinite(self.origin):
            raise ValueError("The time of the first sample must be a finite number.")

    @classmethod
    def from_file(cls, interval: float | None, origin: float | None) -> "TimeAxis | None":
        """The time axis of a file, or None when its sample period is unknown."""
        if not interval or interval <= 0:
            return None
        return cls(interval, origin or 0.0, from_trigger=origin is not None)

    def time(self, sample: float) -> float:
        return self.origin + sample * self.interval

    def sample(self, time: float) -> float:
        return (time - self.origin) / self.interval

    @property
    def trigger_sample(self) -> float | None:
        """Where the trigger is, in samples (it may be outside the record)."""
        return self.sample(0.0) if self.from_trigger else None

    @property
    def label(self) -> str:
        return "Time from trigger" if self.from_trigger else "Time from first sample"

    def describe(self) -> str:
        text = f"{format_rate(1 / self.interval)} ({format_time(self.interval)}/sample)"
        if self.from_trigger:
            text += f", first sample at {format_time(self.origin)}"
        return text


def division(span: float, divisions: int = DIVISIONS) -> float:
    """The 1-2-5 time/div that fits ``span`` seconds in ``divisions`` divisions."""
    span = abs(span)
    if not span > 0 or not math.isfinite(span):
        return 0.0
    raw = span / divisions
    magnitude = 10 ** math.floor(math.log10(raw))
    for mantissa in (*MANTISSAS, 10):
        # small tolerance so 10 ms / 10 gives 1 ms, not 2 ms
        if raw <= mantissa * magnitude * (1 + 1e-9):
            return mantissa * magnitude
    return 10 * magnitude


def time_unit(seconds: float) -> tuple[float, str]:
    """The largest unit in which ``seconds`` is at least 1 (seconds at most)."""
    seconds = abs(seconds)
    for scale, unit in TIME_UNITS:
        if seconds >= scale * (1 - 1e-9):
            return scale, unit
    return TIME_UNITS[-1]


def format_time(seconds: float, step: float | None = None) -> str:
    """``-0.098`` -> ``"-98 ms"``; with ``step`` (the tick spacing) just enough
    decimals to tell neighbouring ticks apart."""
    if seconds == 0 and step is None:
        return "0 s"
    scale, unit = time_unit(max(abs(seconds), step or 0.0))
    value = seconds / scale
    if step:
        decimals = max(0, math.ceil(-math.log10(step / scale) - 1e-9))
        text = f"{value:.{decimals}f}"
    else:
        text = f"{value:.6g}"
    if float(text) == 0:
        text = text.lstrip("-")
    return f"{text} {unit}"


def format_rate(hertz: float) -> str:
    for scale, unit in ((1e9, "GS/s"), (1e6, "MS/s"), (1e3, "kS/s")):
        if hertz >= scale:
            return f"{hertz / scale:g} {unit}"
    return f"{hertz:g} S/s"


def parse_time(text: str) -> float | None:
    """``"-98ms"``, ``"-98 ms"``, ``"-2.5 us"``, ``"-0.098"`` (seconds) -> seconds;
    ``""`` -> None."""
    if not text or not text.strip():
        return None
    match = _TIME_RE.match(text)
    if not match:
        raise ValueError(f"Cannot read the time {text!r}; write e.g. -98 ms, -2.5 us or 0.")
    number, unit = match.groups()
    scale = _UNIT_SCALES.get(unit or "s")
    if scale is None:
        raise ValueError(f"Unknown time unit {unit!r}; use s, ms, us, ns or ps.")
    return float(number) * scale
