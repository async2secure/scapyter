"""Digital filters and power spectra for side-channel traces.

Frequencies are in Hz for a given ``sample_rate`` (samples per second). When
a file does not record its sample period, use ``sample_rate=1``: frequencies
are then in cycles per sample and the Nyquist frequency is 0.5.

    spec = FilterSpec(kind="bandpass", cutoff=5e6, cutoff_high=30e6, sample_rate=250e6)
    filtered = spec.apply(traces)          # traces: (n_traces, n_samples)
    freqs, psd = power_spectrum(traces, sample_rate=250e6)

Each trace is filtered on its own (along the sample axis), so traces can be
filtered in batches with identical results.
"""

from dataclasses import dataclass

import numpy as np
from scipy import signal

FILTER_KINDS = ("lowpass", "highpass", "bandpass", "bandstop", "notch")
# IIR designs (second-order sections) and a windowed-sinc FIR
FILTER_DESIGNS = ("butter", "cheby1", "cheby2", "ellip", "bessel", "fir")
BAND_KINDS = ("bandpass", "bandstop")
MAX_IIR_ORDER = 20
MAX_FIR_TAPS = 4001


@dataclass(frozen=True)
class FilterSpec:
    """What filter to apply.

    kind: lowpass, highpass, bandpass, bandstop or notch.
    design: butter (flat passband), cheby1 (passband ripple, steeper),
        cheby2 (stopband ripple), ellip (steepest, ripple in both), bessel
        (best-preserved pulse shape), or fir (windowed sinc, linear phase).
        Ignored for notch, which is always a second-order IIR notch.
    order: IIR order (1-20), or the number of FIR taps (odd numbers are used
        for highpass/bandstop, which need them).
    cutoff: the cutoff frequency (lowpass/highpass), the band's low edge
        (bandpass/bandstop), or the notch centre.
    cutoff_high: the band's high edge (bandpass/bandstop only).
    ripple_db: passband ripple of cheby1/ellip.
    attenuation_db: stopband attenuation of cheby2/ellip.
    notch_q: quality factor of the notch (centre / -3 dB bandwidth).
    zero_phase: filter forwards and backwards so features do not move in
        time (doubles the attenuation in dB). Off filters causally, as an
        analog front end would, which delays the signal.
    """

    kind: str = "lowpass"
    design: str = "butter"
    order: int = 4
    cutoff: float = 0.1
    cutoff_high: float | None = None
    sample_rate: float = 1.0
    ripple_db: float = 1.0
    attenuation_db: float = 40.0
    notch_q: float = 30.0
    zero_phase: bool = True

    def __post_init__(self):
        object.__setattr__(self, "order", int(self.order))
        object.__setattr__(self, "cutoff", float(self.cutoff))
        object.__setattr__(self, "sample_rate", float(self.sample_rate))
        if self.cutoff_high is not None:
            object.__setattr__(self, "cutoff_high", float(self.cutoff_high))
        if self.kind not in FILTER_KINDS:
            raise ValueError(f"kind must be one of {FILTER_KINDS}, got {self.kind!r}")
        if self.design not in FILTER_DESIGNS:
            raise ValueError(f"design must be one of {FILTER_DESIGNS}, got {self.design!r}")
        if not self.sample_rate > 0:
            raise ValueError("sample_rate must be greater than 0")

        nyquist = self.nyquist
        if not 0 < self.cutoff < nyquist:
            raise ValueError(
                f"cutoff {self.cutoff:g} must be between 0 and the Nyquist frequency {nyquist:g}"
            )
        if self.kind in BAND_KINDS:
            if self.cutoff_high is None:
                raise ValueError(f"a {self.kind} filter needs cutoff_high (the band's high edge)")
            if not self.cutoff < self.cutoff_high < nyquist:
                raise ValueError(
                    f"cutoff_high {self.cutoff_high:g} must be above cutoff {self.cutoff:g} "
                    f"and below the Nyquist frequency {nyquist:g}"
                )
        elif self.cutoff_high is not None:
            raise ValueError(f"a {self.kind} filter takes a single cutoff; leave cutoff_high empty")

        if self.kind == "notch":
            if not self.notch_q > 0:
                raise ValueError("notch_q must be greater than 0")
        elif self.design == "fir":
            if not 3 <= self.order <= MAX_FIR_TAPS:
                raise ValueError(f"a FIR filter needs 3 to {MAX_FIR_TAPS} taps (order)")
        elif not 1 <= self.order <= MAX_IIR_ORDER:
            raise ValueError(f"order must be between 1 and {MAX_IIR_ORDER}")
        if self.design in ("cheby1", "ellip") and not self.ripple_db > 0:
            raise ValueError("ripple_db must be greater than 0")
        if self.design in ("cheby2", "ellip") and not self.attenuation_db > 0:
            raise ValueError("attenuation_db must be greater than 0")

    @property
    def nyquist(self) -> float:
        return self.sample_rate / 2

    @property
    def is_fir(self) -> bool:
        return self.design == "fir" and self.kind != "notch"

    @property
    def edges(self) -> list[float]:
        """The cutoff frequencies, in Hz."""
        return [self.cutoff] if self.cutoff_high is None else [self.cutoff, self.cutoff_high]

    def describe(self) -> str:
        names = {
            "butter": "Butterworth",
            "cheby1": "Chebyshev I",
            "cheby2": "Chebyshev II",
            "ellip": "elliptic",
            "bessel": "Bessel",
        }
        if self.kind == "notch":
            return f"notch (Q {self.notch_q:g})"
        if self.is_fir:
            return f"{self.kind} FIR, {self.taps} taps"
        return f"{self.kind} {names[self.design]}, order {self.order}"

    # ------------------------------------------------------------------ #
    # Design
    # ------------------------------------------------------------------ #
    @property
    def taps(self) -> int:
        """FIR length; highpass/bandstop FIRs need an odd number of taps."""
        if self.kind in ("highpass", "bandstop") and self.order % 2 == 0:
            return self.order + 1
        return self.order

    def coefficients(self) -> tuple[str, np.ndarray]:
        """("sos", second-order sections) for IIR filters, ("fir", taps) for FIR."""
        fs = self.sample_rate
        if self.kind == "notch":
            b, a = signal.iirnotch(self.cutoff, self.notch_q, fs=fs)
            return "sos", signal.tf2sos(b, a)
        btype = {"lowpass": "lowpass", "highpass": "highpass",
                 "bandpass": "bandpass", "bandstop": "bandstop"}[self.kind]
        edges = self.edges if self.kind in BAND_KINDS else self.cutoff
        if self.is_fir:
            pass_zero = {"lowpass": True, "highpass": False,
                         "bandpass": False, "bandstop": True}[self.kind]
            return "fir", signal.firwin(self.taps, edges, pass_zero=pass_zero, fs=fs)
        if self.design == "butter":
            sos = signal.butter(self.order, edges, btype=btype, fs=fs, output="sos")
        elif self.design == "cheby1":
            sos = signal.cheby1(self.order, self.ripple_db, edges, btype=btype, fs=fs, output="sos")
        elif self.design == "cheby2":
            sos = signal.cheby2(self.order, self.attenuation_db, edges, btype=btype, fs=fs, output="sos")
        elif self.design == "ellip":
            sos = signal.ellip(
                self.order, self.ripple_db, self.attenuation_db, edges, btype=btype, fs=fs, output="sos"
            )
        else:  # bessel, normalised so the cutoff is the -3 dB point
            sos = signal.bessel(self.order, edges, btype=btype, fs=fs, output="sos", norm="mag")
        return "sos", sos

    # ------------------------------------------------------------------ #
    # Use
    # ------------------------------------------------------------------ #
    def apply(self, traces: np.ndarray) -> np.ndarray:
        """Filter each row of ``traces``; returns float64 of the same shape."""
        traces = np.atleast_2d(np.asarray(traces, dtype=np.float64))
        samples = traces.shape[1]
        kind, coefficients = self.coefficients()
        if kind == "sos":
            if not self.zero_phase:
                return signal.sosfilt(coefficients, traces, axis=1)
            # scipy's default padding (for the start-up transient) must be
            # shorter than the trace
            padlen = min(3 * (2 * len(coefficients) + 1), samples - 1)
            return signal.sosfiltfilt(coefficients, traces, axis=1, padlen=padlen)
        if not self.zero_phase:
            return signal.lfilter(coefficients, [1.0], traces, axis=1)
        padlen = min(3 * len(coefficients), samples - 1)
        return signal.filtfilt(coefficients, [1.0], traces, axis=1, padlen=padlen)

    def response(self, freqs: np.ndarray) -> np.ndarray:
        """Magnitude response |H(f)| at ``freqs`` (Hz), as the traces see it:
        squared when filtering forwards and backwards."""
        freqs = np.asarray(freqs, dtype=np.float64)
        kind, coefficients = self.coefficients()
        if kind == "sos":
            _, h = signal.sosfreqz(coefficients, worN=freqs, fs=self.sample_rate)
        else:
            _, h = signal.freqz(coefficients, worN=freqs, fs=self.sample_rate)
        magnitude = np.abs(h)
        return magnitude**2 if self.zero_phase else magnitude


# ---------------------------------------------------------------------- #
# Spectra
# ---------------------------------------------------------------------- #
def spectrum_segment(sample_count: int, segment: int | None) -> int:
    """Welch segment length: the whole window unless a shorter one is asked."""
    if segment is None or segment <= 0 or segment >= sample_count:
        return sample_count
    return max(int(segment), 8)


def power_spectrum(
    traces: np.ndarray,
    sample_rate: float = 1.0,
    segment: int | None = None,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectral density (V²/Hz) of each trace, Welch-averaged
    over segments of ``segment`` samples (None: one periodogram of the whole
    trace). Each segment's mean is removed first. Returns (freqs, psd) with
    psd of shape (n_traces, len(freqs))."""
    traces = np.atleast_2d(np.asarray(traces, dtype=np.float64))
    nperseg = spectrum_segment(traces.shape[1], segment)
    freqs, psd = signal.welch(
        traces, fs=sample_rate, window=window, nperseg=nperseg, axis=1, detrend="constant"
    )
    return freqs, psd


class SpectrumAccumulator:
    """Mean power spectrum over traces given in batches."""

    def __init__(self, sample_rate: float = 1.0, segment: int | None = None):
        self.sample_rate = float(sample_rate)
        self.segment = segment
        self.freqs: np.ndarray | None = None
        self._sum: np.ndarray | None = None
        self.count = 0

    def update(self, traces: np.ndarray) -> None:
        freqs, psd = power_spectrum(traces, self.sample_rate, self.segment)
        if self._sum is None:
            self.freqs, self._sum = freqs, np.zeros_like(freqs)
        self._sum += psd.sum(axis=0)
        self.count += len(psd)

    def mean(self) -> np.ndarray:
        if not self.count:
            raise ValueError("No traces were added")
        return self._sum / self.count


def spectrogram(
    trace: np.ndarray,
    sample_rate: float = 1.0,
    segment: int = 256,
    max_columns: int = 800,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Short-time power spectrum of one trace: (freqs, times in samples,
    power of shape (len(freqs), len(times))). Segments overlap so that there
    are at most about ``max_columns`` time steps."""
    trace = np.asarray(trace, dtype=np.float64).ravel()
    nperseg = min(max(int(segment), 8), len(trace))
    hop = max(nperseg // 4, int(np.ceil((len(trace) - nperseg) / max_columns)), 1)
    noverlap = max(nperseg - hop, 0)
    freqs, times, power = signal.spectrogram(
        trace, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density", mode="psd",
    )
    return freqs, times * sample_rate, power


def to_db(power: np.ndarray, floor: float = 1e-30) -> np.ndarray:
    return 10 * np.log10(np.maximum(np.asarray(power, dtype=np.float64), floor))
