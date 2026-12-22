from dataclasses import replace

import numpy as np

from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.value_object import Batch, Range


class PreviousTraceReader(ProjectFileReader):
    """Reader for targets with ``uses_previous_trace``.

    The metadata field ``field`` of every batch becomes an array of shape
    (traces, bytes, 2): ``[..., 0]`` is the trace's own value and ``[..., 1]``
    that of the trace captured just before it. It is looked up in the file, so
    it does not depend on the batch size or on where the trace range starts.
    Everything else is passed on to ``reader``.
    """

    def __init__(self, reader, field: str):
        self._reader = reader
        self._field = field

    def __getattr__(self, name):
        return getattr(self._reader, name)

    def get_batch(self, trace_range: Range, sample_range: Range | None = None) -> Batch:
        batch = self._reader.get_batch(trace_range, sample_range=sample_range)
        current = np.asarray(batch.metadata[self._field])
        previous = self._reader.get_previous_metadata(self._field, trace_range)
        pairs = np.stack([current, previous], axis=-1)
        return replace(batch, metadata={**batch.metadata, self._field: pairs})

    def get_single_batch(self, index: int, sample_range: Range | None = None) -> Batch:
        return self.get_batch(Range(index, index + 1), sample_range)
