from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TvlaResult:
    t_scores: np.ndarray
    trace_start: int
    trace_end: int
    sample_start: int
    sample_end: int

    @property
    def trace_count(self) -> int:
        return self.trace_end - self.trace_start

    @property
    def max_abs_t(self) -> float:
        return float(np.max(np.abs(self.t_scores)))
