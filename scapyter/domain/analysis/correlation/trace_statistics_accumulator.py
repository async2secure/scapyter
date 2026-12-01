import numpy as np

from scapyter.domain.analysis.correlation.value_objects.trace_statistics import (
    TraceStatistics,
)


class TraceStatisticsAccumulator:
    """Streaming per-sample mean/variance.

    Uses Chan et al.'s parallel update (mean + sum of squared deviations)
    instead of E[x^2] - E[x]^2, which loses precision when traces carry a
    large DC offset relative to their spread.
    """

    def __init__(self):
        self.mean = None
        self.m2 = None
        self.processed_traces = 0

    def update(self, traces):
        traces = np.asarray(traces, dtype=np.float64)
        batch_n = traces.shape[0]
        if batch_n == 0:
            return

        batch_mean = traces.mean(axis=0)
        batch_m2 = np.square(traces - batch_mean).sum(axis=0)

        if self.mean is None:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            n = self.processed_traces
            total = n + batch_n
            delta = batch_mean - self.mean
            self.mean = self.mean + delta * (batch_n / total)
            self.m2 = self.m2 + batch_m2 + np.square(delta) * (n * batch_n / total)

        self.processed_traces += batch_n

    def compute(self) -> TraceStatistics:
        variance = self.m2 / self.processed_traces
        return TraceStatistics(self.mean.copy(), variance, self.processed_traces)
