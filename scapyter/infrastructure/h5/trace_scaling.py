from dataclasses import dataclass

import numpy as np
from h5py import AttributeManager

# HDF5 file-level attribute names shared by the project reader and writer.
TRACE_FORMAT_ATTR = "trace_format"
VERTICAL_GAIN_ATTR = "vertical_gain"
VERTICAL_OFFSET_ATTR = "vertical_offset"
ADC_BITS_ATTR = "adc_bits"
HORIZ_INTERVAL_ATTR = "horiz_interval"
# Time of sample 0 relative to the trigger, in seconds (negative = before the
# trigger), as an oscilloscope reports it. Same name as the trace collector's.
TIME_ORIGIN_ATTR = "trigger_offset_s"
# Other names some collectors use for the sample period, read as a fallback.
SAMPLE_INTERVAL_FALLBACK_ATTRS = ("sample_interval_s",)

RAW_INT16_FORMAT = "int16_raw"


@dataclass(frozen=True)
class TraceScaling:
    """Conversion from stored integer ADC codes to volts.

    volts = code * gain - offset   (LeCroy convention)
    """

    gain: float
    offset: float
    adc_bits: int | None = None

    def to_volts(self, codes: np.ndarray) -> np.ndarray:
        return codes.astype(np.float32) * np.float32(self.gain) - np.float32(
            self.offset
        )

    def to_attrs(self, attrs: AttributeManager) -> None:
        attrs[TRACE_FORMAT_ATTR] = RAW_INT16_FORMAT
        attrs[VERTICAL_GAIN_ATTR] = self.gain
        attrs[VERTICAL_OFFSET_ATTR] = self.offset
        if self.adc_bits is not None:
            attrs[ADC_BITS_ATTR] = self.adc_bits

    @classmethod
    def from_attrs(cls, attrs: AttributeManager) -> "TraceScaling | None":
        """Return the file's scaling, or None if its traces are stored as-is."""
        trace_format = attrs.get(TRACE_FORMAT_ATTR, "")
        if isinstance(trace_format, bytes):
            trace_format = trace_format.decode()

        if trace_format == "":
            return None

        if trace_format != RAW_INT16_FORMAT:
            raise ValueError(f"Unsupported trace_format {trace_format!r}")

        missing = [
            name
            for name in (VERTICAL_GAIN_ATTR, VERTICAL_OFFSET_ATTR)
            if name not in attrs
        ]
        if missing:
            raise ValueError(
                f"trace_format is {RAW_INT16_FORMAT!r} but attributes {missing} are missing"
            )

        adc_bits = attrs.get(ADC_BITS_ATTR)
        return cls(
            gain=float(attrs[VERTICAL_GAIN_ATTR]),
            offset=float(attrs[VERTICAL_OFFSET_ATTR]),
            adc_bits=None if adc_bits is None else int(adc_bits),
        )
