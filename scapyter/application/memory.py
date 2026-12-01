"""Memory planning for long records (tens of millions of samples per trace).

Two things grow with the record length:

* per-batch working memory: a batch of traces is read, converted to float64
  and copied a few times, so it costs about ``BYTES_PER_BATCH_SAMPLE`` per
  sample per trace. ``fit_batch_size`` shrinks the batch (down to one trace)
  so that stays under ``BATCH_BUDGET``.
* accumulators that live for the whole run: one float64 per sample for each
  statistic, and for CPA one per sample *per key guess per byte*. These do
  not shrink with the batch; only a narrower sample range or fewer
  bytes/guesses help. ``estimate_*`` return the expected peak so the GUI can
  refuse a run that would not fit.
"""

import os
from dataclasses import dataclass

BATCH_BUDGET = 256 * 2**20  # bytes of per-batch working memory
BYTES_PER_BATCH_SAMPLE = 48  # float32 read + float64 copies in the services
DEFAULT_AVAILABLE = 4 * 2**30  # when the OS can't tell us
USABLE_FRACTION = 0.6  # of available RAM a single run may plan to use


def fit_batch_size(requested: int, sample_count: int) -> int:
    """Largest batch <= requested whose working memory fits BATCH_BUDGET."""
    per_trace = max(sample_count, 1) * BYTES_PER_BATCH_SAMPLE
    return max(1, min(requested, BATCH_BUDGET // per_trace))


def available_memory() -> int:
    """Bytes of RAM currently available (MemAvailable on Linux)."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return DEFAULT_AVAILABLE


def memory_limit() -> int:
    return int(available_memory() * USABLE_FRACTION)


@dataclass(frozen=True)
class MemoryEstimate:
    accumulators: int  # live for the whole run
    batch: int  # per-batch working memory

    @property
    def total(self) -> int:
        return self.accumulators + self.batch


def _batch_bytes(batch_size: int, sample_count: int) -> int:
    return fit_batch_size(batch_size, sample_count) * sample_count * BYTES_PER_BATCH_SAMPLE


def estimate_tvla(sample_count: int, batch_size: int) -> MemoryEstimate:
    # 4 running sums + shift + t-scores
    return MemoryEstimate(6 * 8 * sample_count, _batch_bytes(batch_size, sample_count))


def estimate_cpa(
    byte_count: int, guess_count: int, sample_count: int, batch_size: int, functions_per_byte: int = 1
) -> MemoryEstimate:
    correlation = functions_per_byte * byte_count * guess_count * sample_count * 8
    # accumulators + numerator/denominator/result while computing,
    # plus mean/variance of the traces
    return MemoryEstimate(3 * correlation + 3 * 8 * sample_count, _batch_bytes(batch_size, sample_count))


def format_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if count < 1024 or unit == "TB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    raise AssertionError
