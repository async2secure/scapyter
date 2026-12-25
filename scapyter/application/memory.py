"""Memory estimates for a run (informational only; nothing is limited).

Two things grow with the record length:

* per-batch working memory: a batch of traces is read, converted to float64
  and copied a few times, so it costs about ``BYTES_PER_BATCH_SAMPLE`` per
  sample per trace.
* accumulators that live for the whole run: one float64 per sample for each
  statistic, and for CPA one per sample *per key guess per byte*. Chosen-input
  attacks also keep one per sample per distinct input of a trace block.
"""

from dataclasses import dataclass

from scapyter.domain.analysis.correlation.bivariate_cpa import BLOCK_VALUES
from scapyter.domain.analysis.correlation.input_sum_correlation import WORKERS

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
    byte_count: int, guess_count: int, sample_count: int, batch_size: int, order: int = 1
) -> MemoryEstimate:
    correlation = byte_count * guess_count * sample_count * 8
    # accumulators + numerator/denominator/result while computing,
    # plus mean/variance of the traces
    accumulators = 3 * correlation + 3 * 8 * sample_count
    if order == 2:
        # a second matrix per byte, plus shift and four power sums per byte
        accumulators += correlation + 5 * byte_count * 8 * sample_count
    return MemoryEstimate(accumulators, _batch_bytes(batch_size, sample_count))


def estimate_bivariate_cpa(
    byte_count: int, guess_count: int, trace_count: int, first_samples: int, second_samples: int
) -> MemoryEstimate:
    # both windows of every trace: standardized, reordered for the current byte,
    # and once more while preparing or squared; the modeled leakage twice
    traces = trace_count * 8 * (3 * (first_samples + second_samples) + 2 * guess_count)
    # correlation and partner sample per guess and sample of the first window
    results = byte_count * guess_count * first_samples * 16
    # a few work arrays of (guesses or classes) x pairs per thread, at least one
    # sample of the first window wide
    block = WORKERS * 4 * 8 * max(BLOCK_VALUES, 256 * second_samples)
    return MemoryEstimate(traces + results, block)


def estimate_chosen(
    byte_count: int, guess_count: int, input_count: int, sample_count: int, batch_size: int
) -> MemoryEstimate:
    """Assumes the inputs of a group repeat, as in a chosen-input capture.
    Mostly random inputs need 32 more correlation matrices per byte."""
    # a trace sum per distinct input, a correlation matrix per attacked byte,
    # plus mean/variance/shift of the traces
    rows = input_count + byte_count * guess_count + 3
    return MemoryEstimate(8 * rows * sample_count, _batch_bytes(batch_size, sample_count))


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
