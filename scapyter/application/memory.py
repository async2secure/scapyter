"""Memory estimates for a run (informational only; nothing is limited).

Two things grow with the record length:

* per-batch working memory: a batch of traces is read, converted to float64
  and copied a few times, so it costs about ``BYTES_PER_BATCH_SAMPLE`` per
  sample per trace.
* accumulators that live for the whole run: one float64 per sample for each
  statistic, and for CPA one per sample *per key guess per byte*.
"""

from dataclasses import dataclass

BYTES_PER_BATCH_SAMPLE = 48  # float32 read + float64 copies in the services


@dataclass(frozen=True)
class MemoryEstimate:
    accumulators: int  # live for the whole run
    batch: int  # per-batch working memory

    @property
    def total(self) -> int:
        return self.accumulators + self.batch


def _batch_bytes(batch_size: int, sample_count: int) -> int:
    return batch_size * sample_count * BYTES_PER_BATCH_SAMPLE


def estimate_tvla(sample_count: int, batch_size: int, step_count: int = 1) -> MemoryEstimate:
    # 4 running sums + shift + t-scores of every progressive step
    return MemoryEstimate(
        (5 + step_count) * 8 * sample_count, _batch_bytes(batch_size, sample_count)
    )


def estimate_resync(trace_count: int, sample_count: int, batch_size: int) -> MemoryEstimate:
    # shift + score + keep flag per trace; a batch is read, aligned and shifted
    return MemoryEstimate(17 * trace_count, _batch_bytes(batch_size, sample_count))


def estimate_filter(sample_count: int, batch_size: int) -> MemoryEstimate:
    # a batch is read, filtered (float64, forwards and backwards) and written
    return MemoryEstimate(0, _batch_bytes(batch_size, sample_count))


def estimate_elastic(sample_count: int, band: int, batch_size: int, threads: int) -> MemoryEstimate:
    # per trace being warped: one byte per DTW cell for the backtrack
    working = min(batch_size, threads) * sample_count * (2 * band + 1)
    return MemoryEstimate(0, _batch_bytes(batch_size, sample_count) + working)


def estimate_cpa(
    byte_count: int, guess_count: int, sample_count: int, batch_size: int, functions_per_byte: int = 1
) -> MemoryEstimate:
    correlation = functions_per_byte * byte_count * guess_count * sample_count * 8
    # accumulators + numerator/denominator/result while computing,
    # plus mean/variance of the traces
    return MemoryEstimate(3 * correlation + 3 * 8 * sample_count, _batch_bytes(batch_size, sample_count))


def estimate_snr(
    byte_count: int, class_count: int, sample_count: int, batch_size: int
) -> MemoryEstimate:
    # per byte: a sum and a sum of squares per class, then means/variances
    accumulators = 2 * byte_count * class_count * sample_count * 8
    return MemoryEstimate(
        2 * accumulators + 3 * 8 * sample_count, _batch_bytes(batch_size, sample_count)
    )


def format_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if count < 1024 or unit == "TB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    raise AssertionError
