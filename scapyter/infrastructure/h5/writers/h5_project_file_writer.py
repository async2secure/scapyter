import h5py
import numpy as np

from scapyter.domain.value_object import Batch
from scapyter.infrastructure.h5.trace_scaling import (
    HORIZ_INTERVAL_ATTR,
    TIME_ORIGIN_ATTR,
    TraceScaling,
)


class H5ProjectFileWriter:
    """Writes traces and metadata to a project HDF5 file, batch by batch.

    By default traces are stored as float32. Pass ``scaling`` to store raw
    int16 ADC codes instead; the scaling is saved as file attributes so that
    ``H5ProjectFileReader`` converts back to volts automatically.
    """

    FLOAT_TRACE_DTYPE = np.dtype("f4")
    RAW_TRACE_DTYPE = np.dtype("i2")

    def __init__(
        self,
        file_path: str,
        total_traces: int,
        scaling: TraceScaling | None = None,
        horiz_interval: float | None = None,
        time_origin: float | None = None,
    ):
        self.file_path = file_path
        self.total_traces = total_traces
        self.scaling = scaling
        self.horiz_interval = horiz_interval
        self.time_origin = time_origin
        self.trace_dtype = (
            self.RAW_TRACE_DTYPE if scaling is not None else self.FLOAT_TRACE_DTYPE
        )
        self._batch_cursor = 0

    def save_batch(self, batch: Batch):
        if self.scaling is not None and batch.traces.dtype != self.RAW_TRACE_DTYPE:
            raise TypeError(
                f"expected int16 ADC codes when scaling is set, got {batch.traces.dtype}"
            )

        with h5py.File(self.file_path, "a") as hf:
            # 1. Handle Traces (and file-level attributes on first write)
            if "traces" not in hf:
                sample_count = batch.traces.shape[1]
                hf.create_dataset(
                    "traces",
                    (self.total_traces, sample_count),
                    maxshape=(None, sample_count),
                    dtype=self.trace_dtype,
                    chunks=True,
                )
                if self.scaling is not None:
                    self.scaling.to_attrs(hf.attrs)
                if self.horiz_interval is not None:
                    hf.attrs[HORIZ_INTERVAL_ATTR] = self.horiz_interval
                if self.time_origin is not None:
                    hf.attrs[TIME_ORIGIN_ATTR] = self.time_origin

            # 2. Handle Dynamic Metadata (Plaintext, Ciphertext, Nonce, etc.)
            for meta_key, data in batch.metadata.items():
                # Map domain key to HDF5 path (e.g., 'nonce' -> 'metadata/nonce')
                path = f"metadata/{meta_key}"

                if path not in hf:
                    # Create dataset if first time seeing this metadata.
                    # Keep the per-trace shape and dtype of the incoming data
                    # (1-D flags stay 1-D, wide counters are not clipped to u1).
                    data = np.asarray(data)
                    hf.create_dataset(
                        path,
                        (self.total_traces, *data.shape[1:]),
                        maxshape=(None, *data.shape[1:]),
                        dtype=data.dtype,
                        chunks=True,
                    )

                # Write the slice
                start = self._batch_cursor
                end = start + len(data)
                hf[path][start:end] = data

            # Write the traces slice
            hf["traces"][
                self._batch_cursor : self._batch_cursor + len(batch.traces)
            ] = batch.traces

            # Update cursor for the next batch
            self._batch_cursor += len(batch.traces)

    @property
    def written(self) -> int:
        """Number of traces saved so far."""
        return self._batch_cursor

    def finish(self) -> None:
        """Shrink the datasets to the traces actually written.

        Needed when fewer than ``total_traces`` were saved (e.g. some traces
        were dropped); harmless otherwise.
        """
        if self._batch_cursor == self.total_traces:
            return
        with h5py.File(self.file_path, "a") as hf:
            if "traces" in hf:
                hf["traces"].resize(self._batch_cursor, axis=0)
            for dataset in hf.get("metadata", {}).values():
                dataset.resize(self._batch_cursor, axis=0)


def write_time_axis(
    file_path: str, horiz_interval: float | None, time_origin: float | None
) -> None:
    """Record (or, with None, remove) the sample period and the time of
    sample 0 relative to the trigger in an existing trace file."""
    with h5py.File(file_path, "a") as hf:
        for name, value in ((HORIZ_INTERVAL_ATTR, horiz_interval), (TIME_ORIGIN_ATTR, time_origin)):
            if value is None:
                hf.attrs.pop(name, None)
            else:
                hf.attrs[name] = float(value)
