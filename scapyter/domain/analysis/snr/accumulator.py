"""Streaming signal-to-noise ratio over classes of a known intermediate value.

Traces are grouped by a label (e.g. the S-box output of a key byte, or its
Hamming weight). Per sample::

    signal = Var_x( E[trace | label = x] )     variance of the class means
    noise  = E_x( Var[trace | label = x] )     mean within-class variance
    SNR    = signal / noise

Both are weighted by how often each class occurs, so signal + noise is the
total variance of the traces. Only per-class counts, sums and sums of squares
are kept, so traces can be fed in batches of any size.

With N traces and C classes, a sample with no leakage still shows an SNR of
about (C - 1) / N (the class means are themselves noisy): see ``noise_floor``.
"""

import numpy as np


class SnrAccumulator:
    def __init__(self) -> None:
        self._shift: np.ndarray | None = None  # first batch mean, for precision
        self._counts = np.zeros(0, dtype=np.int64)
        self._sums: np.ndarray | None = None  # (classes, samples)
        self._squares: np.ndarray | None = None

    @property
    def trace_count(self) -> int:
        return int(self._counts.sum())

    @property
    def class_count(self) -> int:
        """Number of label values seen so far."""
        return int(np.count_nonzero(self._counts))

    def update(self, traces: np.ndarray, labels: np.ndarray) -> None:
        """Add ``traces`` (n, samples) with integer ``labels`` (n,) >= 0."""
        traces = np.atleast_2d(traces)
        labels = np.asarray(labels).reshape(-1)
        if len(labels) != len(traces):
            raise ValueError(f"{len(traces)} traces but {len(labels)} labels")
        if len(traces) == 0:
            return
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("labels must be integers")
        if labels.min() < 0:
            raise ValueError("labels must not be negative")

        x = traces.astype(np.float64)
        if self._shift is None:
            self._shift = x.mean(axis=0)
            self._sums = np.zeros((0, x.shape[1]))
            self._squares = np.zeros((0, x.shape[1]))
        elif x.shape[1] != len(self._shift):
            raise ValueError(
                f"traces have {x.shape[1]} samples, earlier batches had {len(self._shift)}"
            )
        x -= self._shift

        self._grow(int(labels.max()) + 1)
        order = np.argsort(labels, kind="stable")
        sorted_labels = labels[order]
        x = x[order]
        keys, starts, counts = np.unique(sorted_labels, return_index=True, return_counts=True)
        self._counts[keys] += counts
        self._sums[keys] += np.add.reduceat(x, starts, axis=0)
        self._squares[keys] += np.add.reduceat(x * x, starts, axis=0)

    def _grow(self, classes: int) -> None:
        have = len(self._counts)
        if classes <= have:
            return
        extra = classes - have
        samples = self._sums.shape[1]
        self._counts = np.concatenate([self._counts, np.zeros(extra, np.int64)])
        self._sums = np.vstack([self._sums, np.zeros((extra, samples))])
        self._squares = np.vstack([self._squares, np.zeros((extra, samples))])

    def signal_and_noise(self) -> tuple[np.ndarray, np.ndarray]:
        if self._shift is None:
            raise ValueError("no traces were added")
        seen = self._counts > 0
        counts = self._counts[seen][:, None].astype(np.float64)
        total = counts.sum()
        means = self._sums[seen] / counts
        variances = np.maximum(self._squares[seen] / counts - means * means, 0.0)

        weights = counts / total
        overall = (weights * means).sum(axis=0)
        signal = (weights * (means - overall) ** 2).sum(axis=0)
        noise = (weights * variances).sum(axis=0)
        return signal, noise

    def snr(self) -> np.ndarray:
        """SNR per sample; 0 where the traces don't vary within classes."""
        signal, noise = self.signal_and_noise()
        scale = noise.max() if noise.size else 0.0
        out = np.zeros_like(signal)
        ok = noise > 1e-12 * scale
        out[ok] = signal[ok] / noise[ok]
        return out

    @property
    def noise_floor(self) -> float:
        """SNR expected from noise alone, (C - 1) / N."""
        n = self.trace_count
        return (self.class_count - 1) / n if n else 0.0
