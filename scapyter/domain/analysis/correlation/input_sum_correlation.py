"""Sum of |correlation| over several leakage models, for inputs that repeat.

A modeled leakage depends only on a trace's known data. Traces with the same
known data can therefore be summed first and correlated once at the end:
with C distinct inputs, the matrix products cost C rows instead of one row
per trace. A chosen-input block varies a single byte, so C <= 256 however
many traces it has.

Inputs that do not repeat still work: once more than ``max_inputs`` distinct
ones are held, their sums are folded into per-guess totals (which need
guesses x samples values for every model) and collecting starts again.
"""

import numpy as np

from scapyter.domain.analysis.correlation.trace_statistics_accumulator import (
    TraceStatisticsAccumulator,
)
from scapyter.domain.leakage_model.leakage_model import LeakageModel

# above the 256 values of one varying byte, with room for a few stray inputs
MAX_INPUTS = 512
# samples correlated at once: keeps the working arrays small and in CPU cache
CHUNK_SAMPLES = 4096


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

    def compute(self, key: int) -> np.ndarray:
        """Sum of |correlation| over the key's models, (guesses, samples).

        Can be called at any time; accumulating may continue afterwards.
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

        result = np.zeros((len(prepared[0][1]), len(x_scale)))
        for chunk, sums in self._sum_chunks():
            sums *= x_scale[chunk]
            for leakage, mean, scale, totals in prepared:
                corr = leakage.T @ sums
                if totals is not None:
                    folded = totals.xm[:, chunk] - np.outer(mean, self._folded_x[chunk])
                    corr += folded * scale[:, None] * x_scale[chunk]
                result[:, chunk] += np.abs(corr, out=corr)
        result[:, ~varying] = 0.0
        return result

    # ------------------------------------------------------------------ #
    def _leakages(self, key: int) -> list[np.ndarray]:
        """Modeled leakage of the held inputs, (inputs, guesses) per model."""
        inputs = np.stack(self._inputs)
        return [model.calculate(inputs).astype(np.float64) for model in self._models[key]]

    def _sum_chunks(self):
        """(slice, (inputs, samples) block of the per-input sums) pairs."""
        sample_count = len(self._shift)
        for start in range(0, sample_count, self._chunk_samples):
            chunk = slice(start, min(start + self._chunk_samples, sample_count))
            yield chunk, np.stack([row[chunk] for row in self._sums])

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
        for chunk, sums in self._sum_chunks():
            self._folded_x[chunk] += sums.sum(axis=0)
            for leakage, totals in pairs:
                totals.xm[:, chunk] += leakage.T @ sums

        self._index, self._inputs, self._sums, self._counts = {}, [], [], []
