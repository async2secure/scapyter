"""Optional GPU (PyTorch with CUDA) for the heavy matrix products.

PyTorch is not a dependency of scapyter: it is imported only when a GPU is
asked for, and callers fall back to the CPU when ``usable_gpu`` says no.
"""

import numpy as np


class GpuUnavailable(RuntimeError):
    """No usable GPU; the message says why."""


def usable_gpu():
    """The torch module, checked to run on a CUDA device.

    Raises:
        GpuUnavailable: if PyTorch is missing or cannot use a GPU.
    """
    try:
        import torch
    except (ImportError, OSError) as exc:  # OSError: broken CUDA libraries
        raise GpuUnavailable(f"PyTorch could not be loaded ({exc})") from exc
    if not torch.cuda.is_available():
        raise GpuUnavailable("PyTorch found no CUDA GPU")
    try:
        torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")
    except RuntimeError as exc:  # e.g. a GPU too old for this PyTorch build
        raise GpuUnavailable(f"the GPU cannot be used ({exc})") from exc
    return torch


class GpuSumAbs:
    """Sum over models of |leakage.T @ sums + offset| in float32 on the GPU."""

    def __init__(self, torch, leakages: list[np.ndarray]):
        self._torch = torch
        self._leakages = [self._to_gpu(leakage.T) for leakage in leakages]

    def __call__(self, sums: np.ndarray, offsets) -> np.ndarray:
        """``offsets`` yields one (guesses, samples) array, or None, per model."""
        try:
            x = self._to_gpu(sums)
            total = 0
            for leakage, offset in zip(self._leakages, offsets):
                corr = leakage @ x
                if offset is not None:
                    corr += self._to_gpu(offset)
                total = total + corr.abs_()
            return total.cpu().numpy()
        except self._torch.cuda.OutOfMemoryError as exc:
            raise GpuUnavailable("the GPU ran out of memory") from exc

    def _to_gpu(self, values: np.ndarray):
        values = np.ascontiguousarray(values, dtype=np.float32)
        try:
            return self._torch.from_numpy(values).to("cuda")
        except self._torch.cuda.OutOfMemoryError as exc:
            raise GpuUnavailable("the GPU ran out of memory") from exc
