import os
from dataclasses import replace

import h5py
import numpy as np

from scapyter.domain.repository.project_file_reader import ProjectFileReader
from scapyter.domain.value_object import Range, Batch
from scapyter.infrastructure.h5.trace_scaling import HORIZ_INTERVAL_ATTR, TraceScaling


class H5ProjectFileReader(ProjectFileReader):
    TAG_ALIASES = {
        "plaintext": ["plaintext", "plain_text"],
        "ciphertext": ["ciphertext", "cipher_text"],
        "key": ["key", "secret_key"],
    }

    def __init__(self, file_path: str, as_volts: bool = True):
        """
        as_volts:
            If the file stores raw int16 ADC codes (see TraceScaling), return
            traces converted to volts as float32. Set False to get the raw
            codes (half the memory). Ignored for files stored as floats.
        """
        self.file_path = file_path
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Trace file not found: {file_path}")

        self._hf = h5py.File(file_path, "r")
        self._validate_structure()
        try:
            self.scaling = TraceScaling.from_attrs(self._hf.attrs)
        except ValueError:
            self.close()
            raise
        self.as_volts = as_volts and self.scaling is not None
        self._map = self._build_metadata_map()

    def _validate_structure(self):
        if "traces" not in self._hf or "metadata" not in self._hf:
            self.close()
            raise ValueError(
                "Invalid HDF5 format: Missing 'traces' or 'metadata' groups."
            )

    def _build_metadata_map(self) -> dict[str, h5py.Dataset]:
        """Maps logical names to HDF5 datasets."""
        mapping = {}
        aliased = set()
        meta_group = self._hf["metadata"]
        available_keys = list(meta_group.keys())

        # Map Aliases
        for logical, aliases in self.TAG_ALIASES.items():
            found = next((a for a in aliases if a in available_keys), None)
            if found:
                mapping[logical] = meta_group[found]
                aliased.add(found)

        # Map anything else as-is
        for key in available_keys:
            if key not in aliased and key not in mapping:
                mapping[key] = meta_group[key]

        return mapping

    def get_single_batch(self, index: int, sample_range: Range | None = None) -> Batch:
        """The core Repository method: Returns a Domain Entity."""
        return self.get_batch(
            trace_range=Range(index, index + 1),
            sample_range=sample_range,
        )

    def get_batch(
        self,
        trace_range: Range,
        sample_range: Range | None = None,
    ) -> Batch:
        """
        High-performance bulk loader.
        Requests data in contiguous blocks to minimize HDF5 I/O overhead.
        """
        # 1. Bulk read traces: One I/O operation instead of N

        if sample_range is None:
            sample_range = Range(0, self.sample_count)

        samples_block = self._hf["traces"][
            trace_range.start : trace_range.end, sample_range.start : sample_range.end
        ]

        # 2. Bulk read all metadata
        metadata_block = {}
        for name, dataset in self._map.items():
            # metadata_block['plaintext'] = dataset[start:end]
            metadata_block[name] = dataset[trace_range.start : trace_range.end]

        batch = Batch(
            indices=range(trace_range.start, trace_range.end),
            traces=samples_block,
            metadata=metadata_block,
        )
        if self.as_volts:
            batch = replace(batch, traces=self.scaling.to_volts(batch.traces))
        return batch

    def get_metadata(self, name: str, trace_range: Range):
        """Reads one metadata column without loading any traces."""
        if name not in self._map:
            raise ValueError(
                f"Metadata field '{name}' not found. " f"Available: {sorted(self._map)}"
            )
        return self._map[name][trace_range.start : trace_range.end]

    def metadata_layout(self, name: str) -> tuple[str, tuple[int, ...], np.dtype]:
        """(name stored in the file, shape per trace, dtype) of a metadata
        field, without reading it."""
        if name not in self._map:
            raise ValueError(
                f"Metadata field '{name}' not found. " f"Available: {sorted(self._map)}"
            )
        dataset = self._map[name]
        return dataset.name.rsplit("/", 1)[-1], tuple(dataset.shape[1:]), dataset.dtype

    @property
    def metadata_names(self) -> list[str]:
        """Metadata fields available in get_batch, without reading any traces."""
        return sorted(self._map)

    @property
    def is_raw(self) -> bool:
        """True if the file stores integer ADC codes with a TraceScaling."""
        return self.scaling is not None

    @property
    def horiz_interval(self) -> float | None:
        """Sample period in seconds, if the file records it."""
        value = self._hf.attrs.get(HORIZ_INTERVAL_ATTR)
        return None if value is None else float(value)

    @property
    def trace_count(self) -> int:
        return self._hf["traces"].shape[0]

    @property
    def sample_count(self) -> int:
        return self._hf["traces"].shape[1]

    def close(self):
        self._hf.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
