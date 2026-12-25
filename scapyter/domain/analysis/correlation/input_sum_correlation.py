"""Sum of |correlation| over several leakage models, for inputs that repeat.

A modeled leakage depends only on a trace's known data. Traces with the same
known data can therefore be summed first and correlated once at the end:
with C distinct inputs, the matrix products cost C rows instead of one row
per trace. A chosen-input block varies a single byte, so C <= 256 however
many traces it has.

Inputs that do not repeat still work: once more than ``max_inputs`` distinct
ones are held, their sums are folded into per-guess totals (which need
guesses x samples values for every model) and collecting starts again.

The matrix products run on several CPU threads, each with its own block of
samples, or for ``compute`` optionally on a GPU.
"""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from scapyter.domain.analysis.correlation.gpu import GpuSumAbs
from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.leakage_model.leakage_model import LeakageModel

# above the 256 values of one varying byte, with room for a few stray inputs
MAX_INPUTS = 512
# samples correlated at once: keeps the working arrays small and in CPU cache
CHUNK_SAMPLES = 4096
# a GPU needs larger blocks to be kept busy (about 200 MB of its memory each)
GPU_CHUNK_SAMPLES = 65536


# one thread per physical core; hyperthreads do not speed up matrix products
WORKERS = max(1, (os.cpu_count() or 2) // 2)
MIN_CHUNK_SAMPLES = 128  # smaller blocks cost more to hand out than they gain


def _in_parallel(job: Callable[[slice], None], chunks: list[slice]) -> None:
    """Run ``job`` for every chunk on up to ``WORKERS`` threads.

    BLAS is held to one thread meanwhile: splitting each of the many small
    products over all cores makes the threads wait for each other instead.
    """
    with threadpool_limits(1, user_api="blas"), ThreadPoolExecutor(WORKERS) as pool:
        for _ in pool.map(job, chunks):
            pass  # re-raises a job's exception


class _ModelTotals:
    """What is kept of one model's inputs after they have been folded."""

    def __init__(self, guess_count: int, sample_count: int):
        self.m = np.zeros(guess_count)
        self.m2 = np.zeros(guess_count)
        self.xm = np.zeros((guess_count, sample_count))


class InputSumCorrelation:
    """Accumulates traces per distinct input.

    ``models`` maps a key (e.g. the key byte) to the leakage models whose
    absolute correlations are added up by ``compute(key)``. All models of a
    key must share the same key guesses.
    """

    def __init__(
        self,
        models: dict[int, list[LeakageModel]],
        max_inputs: int = MAX_INPUTS,
        chunk_samples: int = CHUNK_SAMPLES,
    ):
        self._models = models
        self._max_inputs = max_inputs
        self._chunk_samples = chunk_samples
        self._statistics = TraceStatisticsAccumulator()
        # First batch's mean, subtracted from every trace so that a large DC
        # offset does not cancel catastrophically in the covariance.
        self._shift: np.ndarray | None = None

        self._index: dict[bytes, int] = {}  # known data -> position in the lists
        self._inputs: list[np.ndarray] = []
        self._sums: list[np.ndarray] = []  # sum of (trace - shift) per input
        self._counts: list[int] = []

        self._totals: dict[int, list[_ModelTotals]] | None = None
        self._folded_x: np.ndarray | None = None  # sum of the folded traces

    def update(self, traces: np.ndarray, known_data: np.ndarray) -> None:
        traces = np.asarray(traces, dtype=np.float64)
        known_data = np.asarray(known_data)
        if traces.size == 0:
            raise ValueError("Traces cannot be empty.")
        if len(traces) != len(known_data):
            raise ValueError(
                f"Batch size mismatch: {len(traces)} traces, "
                f"but known data for {len(known_data)}."
            )

        self._statistics.update(traces)
        if self._shift is None:
            self._shift = traces.mean(axis=0)

        for trace, known in zip(traces - self._shift, known_data):
            key = known.tobytes()
            position = self._index.get(key)
            if position is None:
                if len(self._sums) >= self._max_inputs:
                    self._fold()
                self._index[key] = len(self._sums)
                self._inputs.append(known.copy())
                self._sums.append(trace.copy())
                self._counts.append(1)
            else:
                self._sums[position] += trace
                self._counts[position] += 1

    def compute(self, key: int, torch=None) -> np.ndarray:
        """Sum of |correlation| over the key's models, (guesses, samples).

        Can be called at any time; accumulating may continue afterwards.
        With ``torch`` (from ``gpu.usable_gpu``) the products run on the GPU
        and the result is float32 instead of float64; GpuUnavailable is
        raised if its memory runs out.
        """
        statistics = self._statistics.compute()
        n = statistics.processed_traces
        # Constant samples have no correlation: they get 0, not a division by 0.
        varying = statistics.variance > 0
        x_scale = np.zeros_like(statistics.variance)
        x_scale[varying] = 1 / (n * np.sqrt(statistics.variance[varying]))

        counts = np.asarray(self._counts, dtype=np.float64)
        prepared = []  # per model: standardized leakage, mean, scale, totals
        for i, leakage in enumerate(self._leakages(key)):
            m_sum, m2_sum = counts @ leakage, counts @ np.square(leakage)
            totals = None if self._totals is None else self._totals[key][i]
            if totals is not None:
                m_sum, m2_sum = m_sum + totals.m, m2_sum + totals.m2
            mean = m_sum / n
            variance = m2_sum / n - mean**2
            scale = np.zeros_like(variance)
            scale[variance > 0] = 1 / np.sqrt(variance[variance > 0])
            prepared.append(((leakage - mean) * scale, mean, scale, totals))

        def offset(mean, scale, totals, chunk):
            """The folded inputs' share of the correlation."""
            if totals is None:
                return None
            folded = totals.xm[:, chunk] - np.outer(mean, self._folded_x[chunk])
            return folded * scale[:, None] * x_scale[chunk]

        shape = (len(prepared[0][1]), len(x_scale))
        if torch is not None:
            sum_abs = GpuSumAbs(torch, [leakage for leakage, *_ in prepared])
            result = np.zeros(shape, dtype=np.float32)
            for chunk in self._chunks(max(self._chunk_samples, GPU_CHUNK_SAMPLES)):
                offsets = (offset(*rest, chunk) for _, *rest in prepared)
                result[:, chunk] = sum_abs(self._sums_of(chunk) * x_scale[chunk], offsets)
        else:
            result = np.zeros(shape)

            def correlate(chunk: slice) -> None:
                sums = self._sums_of(chunk) * x_scale[chunk]
                total = np.zeros((shape[0], sums.shape[1]))
                corr = np.empty_like(total)
                for leakage, *rest in prepared:
                    np.matmul(leakage.T, sums, out=corr)
                    folded = offset(*rest, chunk)
                    if folded is not None:
                        corr += folded
                    total += np.abs(corr, out=corr)
                result[:, chunk] = total

            _in_parallel(correlate, self._cpu_chunks())
        result[:, ~varying] = 0.0
        return result

    # ------------------------------------------------------------------ #
    def _leakages(self, key: int) -> list[np.ndarray]:
        """Modeled leakage of the held inputs, (inputs, guesses) per model."""
        inputs = np.stack(self._inputs)
        return [model.calculate(inputs).astype(np.float64) for model in self._models[key]]

    def _chunks(self, size: int) -> list[slice]:
        sample_count = len(self._shift)
        return [slice(a, min(a + size, sample_count)) for a in range(0, sample_count, size)]

    def _cpu_chunks(self) -> list[slice]:
        """Blocks of up to ``chunk_samples``, smaller ones for short traces so
        that every worker still gets one."""
        share = max(MIN_CHUNK_SAMPLES, -(-len(self._shift) // WORKERS))
        return self._chunks(min(self._chunk_samples, share))

    def _sums_of(self, chunk: slice) -> np.ndarray:
        """(inputs, samples) block of the per-input sums."""
        return np.stack([row[chunk] for row in self._sums])

    def _fold(self) -> None:
        """Move the held inputs into the per-guess totals and start afresh."""
        counts = np.asarray(self._counts, dtype=np.float64)
        leakages = {key: self._leakages(key) for key in self._models}
        if self._totals is None:
            sample_count = len(self._shift)
            self._folded_x = np.zeros(sample_count)
            self._totals = {
                key: [_ModelTotals(m.shape[1], sample_count) for m in per_model]
                for key, per_model in leakages.items()
            }

        pairs = [
            (leakage, totals)
            for key, per_model in leakages.items()
            for leakage, totals in zip(per_model, self._totals[key])
        ]
        for leakage, totals in pairs:
            totals.m += counts @ leakage
            totals.m2 += counts @ np.square(leakage)

        def fold(chunk: slice) -> None:
            sums = self._sums_of(chunk)
            self._folded_x[chunk] += sums.sum(axis=0)
            for leakage, totals in pairs:
                totals.xm[:, chunk] += leakage.T @ sums

        _in_parallel(fold, self._cpu_chunks())

        self._index, self._inputs, self._sums, self._counts = {}, [], [], []
