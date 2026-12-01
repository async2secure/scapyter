"""Trace lines read from the project file on demand.

For records of tens of millions of samples, a handful of traces no longer fit
comfortably in memory (10 traces x 25M samples x float32 = 1 GB). This source
reads only what the current view needs:

* zoomed out: the file is scanned in chunks and reduced to a min/max envelope
  of ~2000 points per trace, so memory is bounded by the chunk size;
* zoomed in to fewer samples than the plot resolution: just that window is
  read, at full resolution.

Recent windows are cached, so zooming back out or switching overlay/stacked
does not re-read the file.
"""

from collections import OrderedDict

import numpy as np

from scapyter.domain.value_object import Range
from scapyter.gui.plotting import CHUNK_SAMPLES, envelope
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader


class FileTraceSource:
    def __init__(
        self,
        file_path: str,
        trace_range: Range,
        sample_range: Range,
        with_mean: bool = False,
        chunk_samples: int = CHUNK_SAMPLES,
        cache_size: int = 8,
    ):
        self.file_path = file_path
        self.trace_range = trace_range
        self.x_start, self.x_end = sample_range.start, sample_range.end
        self.has_mean = with_mean
        self.chunk_samples = chunk_samples
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self.reads = 0  # samples read per trace, for tests and diagnostics

    @property
    def n_lines(self) -> int:
        return self.trace_range.count + (1 if self.has_mean else 0)

    def window(self, start: int, end: int, max_points: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = max(self.x_start, int(start)), min(self.x_end, int(end))
        key = (start, end, max_points)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        with H5ProjectFileReader(self.file_path) as reader:

            def read(a: int, b: int) -> np.ndarray:
                self.reads += b - a
                traces = reader.get_batch(self.trace_range, sample_range=Range(a, b)).traces
                if self.has_mean:
                    mean = traces.mean(axis=0, dtype=np.float64).astype(traces.dtype)
                    traces = np.vstack([traces, mean])
                return traces

            result = envelope(read, self.n_lines, start, end, max_points, self.chunk_samples)

        self._cache[key] = result
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result
