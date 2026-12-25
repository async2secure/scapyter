"""Bivariate second-order CPA: correlates the leakage model with the centred
product (x1 - mean1)(x2 - mean2) of a sample from each of two windows.

This finds the key of a masked implementation that handles its two shares
(v ^ m and m) at different times: one window covers the first share, the other
the second. Every pair of samples is tried, so the windows must be small.

Both windows of all traces are held in memory. Only the strongest partner in
the second window is kept for each key guess and sample of the first, so the
result has the shape of an ordinary CPA result.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from scapyter.domain.analysis.correlation.input_sum_correlation import WORKERS
from scapyter.domain.leakage_model.leakage_model import LeakageModel
from scapyter.domain.progress import ProgressCallback, track
from scapyter.domain.progress_range.progress_range import get_progress_batch
from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.value_object import (
    CpaByteResult,
    DataSource,
    Range,
    RangeParameters,
    field_name,
)

# traces are summed per distinct leakage row up to this many rows; a target that
# uses one byte of known data has at most 256
MAX_CLASSES = 512
# values in the (classes or guesses) x pairs arrays of one block: 8 MB each.
# Blocks run on WORKERS threads with one BLAS thread each, like the chosen-input
# attack: one product split over all cores makes the threads wait for each other
BLOCK_VALUES = 1_000_000
# relative variance below which a guess, sample or product is constant
TOLERANCE = 1e-12


@dataclass(frozen=True)
class BivariateByteResult(CpaByteResult):
    """``corr_matrix`` is (guesses, samples of the first window): the correlation
    with the strongest partner, whose absolute sample is in ``partner_samples``."""

    partner_samples: np.ndarray

    def best_pair(self, row: int, sample_start: int) -> tuple[int, int]:
        """Absolute samples of the highest |correlation| of key guess ``row``."""
        i = int(np.abs(self.corr_matrix[row]).argmax())
        return sample_start + i, int(self.partner_samples[row, i])


def noise_level(trace_count: int, tests: int) -> float:
    """About the highest |correlation| that noise alone gives in ``tests`` tries."""
    return min(1.0, float(np.sqrt(2 * np.log(2 * tests) / trace_count)))


def _standardize(values: np.ndarray) -> np.ndarray:
    """Columns with mean 0 and variance 1; constant columns become 0."""
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0)
    centred = values - mean
    variance = np.square(centred).mean(axis=0)
    constant = variance <= TOLERANCE**2 * mean**2
    variance[constant] = 1.0
    centred /= np.sqrt(variance)
    centred[:, constant] = 0.0
    return centred


class _ByteProducts:
    """Correlates one byte's leakage with products of the standardized windows."""

    def __init__(self, leakage: np.ndarray, first, second, max_classes: int):
        self._n = len(leakage)
        leakage = np.ascontiguousarray(leakage, dtype=np.float64)
        index: dict[bytes, int] = {}
        classes = np.array([index.setdefault(row.tobytes(), len(index)) for row in leakage])
        z = _standardize(leakage)
        self._bounds = None
        if len(index) <= max_classes:
            order = np.argsort(classes, kind="stable")
            self._bounds = np.concatenate(
                [[0], np.cumsum(np.bincount(classes, minlength=len(index)))]
            )
            first, second = first[order], second[order]
            z = z[order][self._bounds[:-1]]  # one row per class
        self._z, self._first, self._second = z, first, second
        self._second_squared = np.square(second)  # shared by all threads

    def strongest(self, chunk: slice) -> tuple[np.ndarray, np.ndarray]:
        """Correlation with, and index of, the strongest partner of the samples
        in ``chunk``, both (guesses, samples in chunk)."""
        corr = self._correlate(chunk)
        partner = np.abs(corr).argmax(axis=2)
        return np.take_along_axis(corr, partner[:, :, None], axis=2)[:, :, 0], partner

    def _correlate(self, chunk: slice) -> np.ndarray:
        """(guesses, samples in chunk, second window)."""
        a, b = self._first[:, chunk], self._second
        shape = (self._z.shape[1], a.shape[1], b.shape[1])
        if self._bounds is not None:
            sums = np.empty((len(self._z), *shape[1:]))
            for k, (start, end) in enumerate(zip(self._bounds[:-1], self._bounds[1:])):
                np.matmul(a[start:end].T, b[start:end], out=sums[k])
            mean = sums.sum(axis=0) / self._n
            corr = (self._z.T @ sums.reshape(len(sums), -1)).reshape(shape)
        else:
            mean = a.T @ b / self._n
            corr = np.empty(shape)
            for i in range(shape[1]):
                corr[:, i] = self._z.T @ (a[:, i : i + 1] * b)
        mean_square = np.square(a).T @ self._second_squared / self._n
        variance = mean_square - mean**2
        constant = variance <= TOLERANCE * mean_square
        variance[constant] = 1.0
        corr /= self._n * np.sqrt(variance)
        corr[:, constant] = 0.0
        return corr


class BivariateCpaService:
    """The sample range of ``range_parameters`` is the first window."""

    def __init__(
        self,
        project_file_reader: ProjectFileReader,
        range_parameters: RangeParameters,
        second_window: Range,
        data_source: DataSource | str,
        max_classes: int = MAX_CLASSES,
        block_values: int = BLOCK_VALUES,
    ):
        self._reader = project_file_reader
        self._trace_range = range_parameters.trace_range
        self._windows = (range_parameters.sample_range, second_window)
        self._data_source = data_source
        self._max_classes = max_classes
        self._block_values = block_values

    def run(
        self,
        leakage_models: list[LeakageModel],
        batch_size: int = 50,
        on_progress: ProgressCallback | None = None,
    ) -> list[BivariateByteResult]:
        first_window, second_window = self._windows
        _, batches = get_progress_batch(
            batch_size=batch_size,
            progress_steps=self._trace_range.count,
            trace_range=self._trace_range,
        )
        size = max(1, self._block_values // (256 * second_window.count))
        chunks = [
            slice(i, min(i + size, first_window.count))
            for i in range(0, first_window.count, size)
        ]
        steps = [(None, batch) for batch in batches]
        steps += [(model, chunk) for model in leakage_models for chunk in chunks]

        # (traces, first window), (traces, second window)
        windows = [
            np.empty((self._trace_range.count, w.count), dtype=np.float32) for w in self._windows
        ]
        known_parts, results = [], []
        known = products = strongest = None
        pool = ThreadPoolExecutor(WORKERS)
        blas = threadpool_limits(1, user_api="blas")
        try:
            for model, part in track(
                steps, desc="Bivariate CPA", unit="step", on_progress=on_progress
            ):
                if model is None:
                    known_parts.append(self._read(part, windows))
                    continue
                if known is None:
                    known = np.concatenate(known_parts)
                    windows = [_standardize(traces) for traces in windows]
                if part.start == 0:  # the first block of a byte: start all of them
                    products = strongest = None  # free the previous byte's copy first
                    products = _ByteProducts(model.calculate(known), *windows, self._max_classes)
                    strongest = pool.map(products.strongest, chunks)
                    shape = (len(list(model.key_byte_guesses)), first_window.count)
                    result = BivariateByteResult(
                        byte_index=model.byte_location,
                        key_candidates=model.key_byte_guesses,
                        corr_matrix=np.zeros(shape),
                        partner_samples=np.zeros(shape, dtype=np.int64),
                    )
                    results.append(result)
                corr, partner = next(strongest)
                result.corr_matrix[:, part] = corr
                result.partner_samples[:, part] = second_window.start + partner
        finally:
            pool.shutdown(cancel_futures=True)  # when cancelled: skip what is queued
            blas.restore_original_limits()
        return results

    def _read(self, batch_range: Range, windows: list[np.ndarray]) -> np.ndarray:
        """Fill the batch's rows of both windows; returns its known data."""
        start = self._trace_range.start
        rows = slice(batch_range.start - start, batch_range.end - start)
        for traces, window in zip(windows, self._windows):
            batch = self._reader.get_batch(batch_range, sample_range=window)
            traces[rows] = batch.traces
        return np.asarray(batch.metadata[field_name(self._data_source)])
