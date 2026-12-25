"""Bivariate second-order CPA: correlates the leakage model with the centred
product (x1 - mean1)(x2 - mean2) of a sample from each of two windows.

This finds the key of a masked implementation that handles its two shares
(v ^ m and m) at different times: one window covers the first share, the other
the second. Every pair of samples is tried, so the windows must be small.

Both windows of all traces are held in memory. Only the strongest partner in
the second window is kept for each key guess and sample of the first, so the
result has the shape of an ordinary CPA result.

The products can run on the CPU (the default: distinct inputs are summed first,
then the sums are correlated on several threads) or, for the heavier cases such
as large windows or a full-block target, on the GPU in float32 (see ``use_gpu``
on the service). The two give the same result up to float precision.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from scapyter.domain.analysis.correlation.gpu import GpuUnavailable, usable_gpu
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
# with use_gpu=None, the GPU is used from this many sample pairs on (first window
# x second window). Below it the threaded CPU path is already fast.
AUTO_GPU_PAIRS = 1_000_000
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
    """Correlates one byte's leakage with products of the standardized windows.

    On the CPU distinct leakage rows are summed first (a one-byte target has at
    most 256). With ``torch`` the per-trace values are kept on the GPU instead
    and correlated there in float32.
    """

    def __init__(self, leakage: np.ndarray, first, second, max_classes: int, torch=None):
        self._n = len(leakage)
        self._torch = torch
        z = _standardize(leakage)  # (traces, guesses), mean 0 and variance 1
        if torch is not None:
            try:
                self._z = torch.from_numpy(np.ascontiguousarray(z, np.float32)).to("cuda")
                self._first = self._to_gpu(first)
                self._second = self._to_gpu(second)
                self._second_squared = self._second * self._second
            except torch.cuda.OutOfMemoryError as exc:
                raise GpuUnavailable("the GPU ran out of memory") from exc
            return

        leakage = np.ascontiguousarray(leakage, dtype=np.float64)
        index: dict[bytes, int] = {}
        classes = np.array([index.setdefault(row.tobytes(), len(index)) for row in leakage])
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

    def _to_gpu(self, values: np.ndarray):
        return self._torch.from_numpy(np.ascontiguousarray(values, np.float32)).to("cuda")

    def strongest(self, chunk: slice) -> tuple[np.ndarray, np.ndarray]:
        """Correlation with, and index of, the strongest partner of the samples
        in ``chunk``, both (guesses, samples in chunk)."""
        if self._torch is not None:
            return self._strongest_gpu(chunk)
        corr = self._correlate(chunk)
        partner = np.abs(corr).argmax(axis=2)
        return np.take_along_axis(corr, partner[:, :, None], axis=2)[:, :, 0], partner

    def _correlate(self, chunk: slice) -> np.ndarray:
        """(guesses, samples in chunk, second window), on the CPU."""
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

    def _strongest_gpu(self, chunk: slice) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        try:
            a, b = self._first[:, chunk], self._second
            n = self._n
            corr = torch.empty((self._z.shape[1], a.shape[1], b.shape[1]), device="cuda")
            for i in range(a.shape[1]):
                # sum over traces of z * a_i * b = z.T @ (a_i * b)
                corr[:, i] = (self._z * a[:, i : i + 1]).T @ b
            mean = (a.T @ b) / n
            mean_square = (a * a).T @ self._second_squared / n
            variance = mean_square - mean * mean
            constant = variance <= TOLERANCE * mean_square
            variance = torch.where(constant, torch.ones_like(variance), variance)
            corr /= n * torch.sqrt(variance)
            corr[:, constant] = 0.0
            partner = corr.abs().argmax(dim=2)
            best = torch.gather(corr, 2, partner.unsqueeze(2)).squeeze(2)
            return best.cpu().numpy(), partner.cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise GpuUnavailable("the GPU ran out of memory") from exc


class BivariateCpaService:
    """The sample range of ``range_parameters`` is the first window.

    ``use_gpu`` correlates on the GPU (needs PyTorch with CUDA) in float32: True
    always, False never, None (the default) from ``AUTO_GPU_PAIRS`` pairs on.
    Without a usable GPU the CPU is used; ``gpu_problem`` then says why if the
    GPU was asked for, and ``used_gpu`` whether any result came from it.
    """

    def __init__(
        self,
        project_file_reader: ProjectFileReader,
        range_parameters: RangeParameters,
        second_window: Range,
        data_source: DataSource | str,
        max_classes: int = MAX_CLASSES,
        block_values: int = BLOCK_VALUES,
        use_gpu: bool | None = None,
    ):
        self._reader = project_file_reader
        self._trace_range = range_parameters.trace_range
        self._windows = (range_parameters.sample_range, second_window)
        self._data_source = data_source
        self._max_classes = max_classes
        self._block_values = block_values
        self._use_gpu = use_gpu
        self.gpu_problem: str | None = None  # why the last run fell back to the CPU
        self.used_gpu = False  # whether the last run got any result from the GPU

    def _find_gpu(self):
        """The torch module if a GPU is wanted and usable, else None."""
        self.gpu_problem, self.used_gpu = None, False
        wanted = self._use_gpu
        if wanted is None:
            first, second = self._windows
            wanted = first.count * second.count >= AUTO_GPU_PAIRS
        if not wanted:
            return None
        try:
            return usable_gpu()
        except GpuUnavailable as exc:
            if self._use_gpu:  # not having a GPU is only a problem if asked for
                self.gpu_problem = str(exc)
            return None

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
        known = leakage = blocks = result = None
        self._torch = self._find_gpu()
        self._pool = self._blas = None
        try:
            # Each step does one block of work, so progress moves and Cancel
            # (raised from on_progress) is noticed after every block.
            for model, part in track(
                steps, desc="Bivariate CPA", unit="step", on_progress=on_progress
            ):
                if model is None:
                    known_parts.append(self._read(part, windows))
                    continue
                if known is None:
                    known = np.concatenate(known_parts)
                    windows = [_standardize(traces) for traces in windows]
                if part.start == 0:  # the first block of a byte
                    blocks = None  # free the previous byte's copy of the windows first
                    leakage = model.calculate(known)
                    blocks = self._blocks(leakage, windows, chunks)
                    position = 0
                    shape = (len(list(model.key_byte_guesses)), first_window.count)
                    result = BivariateByteResult(
                        byte_index=model.byte_location,
                        key_candidates=model.key_byte_guesses,
                        corr_matrix=np.zeros(shape),
                        partner_samples=np.zeros(shape, dtype=np.int64),
                    )
                    results.append(result)
                try:
                    corr, partner = next(blocks)
                except GpuUnavailable as exc:  # e.g. out of memory part-way through
                    self.gpu_problem = str(exc)
                    self._torch = None  # the rest of the run stays on the CPU
                    blocks = self._blocks(leakage, windows, chunks[position:])
                    corr, partner = next(blocks)
                if self._torch is not None:
                    self.used_gpu = True
                position += 1
                result.corr_matrix[:, part] = corr
                result.partner_samples[:, part] = second_window.start + partner
        finally:
            if self._pool is not None:
                self._pool.shutdown(cancel_futures=True)  # when cancelled: skip what is queued
                self._blas.restore_original_limits()
        return results

    def _blocks(self, leakage: np.ndarray, windows: list[np.ndarray], chunks: list[slice]):
        """Yields ``strongest`` of each chunk in turn. On the GPU each block is
        computed when asked for; on the CPU all are handed to the threads at
        once and yielded as they finish, in order."""
        if self._torch is not None:
            try:
                products = _ByteProducts(leakage, *windows, self._max_classes, torch=self._torch)
            except GpuUnavailable as exc:
                self.gpu_problem = str(exc)
                self._torch = None  # the rest of the run stays on the CPU
            else:
                return (products.strongest(chunk) for chunk in chunks)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(WORKERS)
            self._blas = threadpool_limits(1, user_api="blas")
        products = _ByteProducts(leakage, *windows, self._max_classes)
        return self._pool.map(products.strongest, chunks)

    def _read(self, batch_range: Range, windows: list[np.ndarray]) -> np.ndarray:
        """Fill the batch's rows of both windows; returns its known data."""
        start = self._trace_range.start
        rows = slice(batch_range.start - start, batch_range.end - start)
        for traces, window in zip(windows, self._windows):
            batch = self._reader.get_batch(batch_range, sample_range=window)
            traces[rows] = batch.traces
        return np.asarray(batch.metadata[field_name(self._data_source)])
