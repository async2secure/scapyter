from unittest.mock import MagicMock

import numpy as np
import pytest

from scapyter.application.analysis.correlation.multiple_correlation_service import (
    MultiCorrelationService,
)
from scapyter.application.analysis_runner import build_correlation_functions
from scapyter.application.config import CpaConfig
from scapyter.application.trace.trace_batch_service import TraceBatchService
from scapyter.domain.analysis.tvla.service import TvlaService
from scapyter.domain.progress import AnalysisCancelled, track
from scapyter.domain.value_object import DataSource, Range, RangeParameters
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader


def test_track_reports_after_each_item():
    calls = []
    seen = []
    for item in track("abc", desc="x", on_progress=lambda d, t: calls.append((d, t))):
        seen.append((item, len(calls)))

    assert calls == [(0, 3), (1, 3), (2, 3), (3, 3)]
    # progress for an item is reported only after the consumer handled it
    assert seen == [("a", 1), ("b", 2), ("c", 3)]


def test_track_without_callback_yields_everything():
    assert list(track(range(5), desc="x")) == [0, 1, 2, 3, 4]


def test_tvla_service_reports_progress(tvla_file):
    calls = []
    with H5ProjectFileReader(tvla_file) as reader:
        service = TvlaService(reader, RangeParameters(Range(0, 400), Range(0, 40)))
        service.calculate(batch_size=50, on_progress=lambda d, t: calls.append((d, t)))

    assert calls[0] == (0, 8)
    assert calls[-1] == (8, 8)


def test_tvla_progression_reports_steps(tvla_file):
    calls = []
    with H5ProjectFileReader(tvla_file) as reader:
        service = TvlaService(reader, RangeParameters(Range(0, 400), Range(0, 40)))
        results = service.calculate_trace_progression(
            step_size=100, on_progress=lambda d, t: calls.append((d, t))
        )
    assert len(results) == 4
    assert calls[-1] == (4, 4)


def test_multi_correlation_reports_progress(aes_file):
    calls = []
    config = CpaConfig(file_path=aes_file, byte_locations=(0,))
    with H5ProjectFileReader(aes_file) as reader:
        service = MultiCorrelationService(
            TraceBatchService(RangeParameters(Range(0, 600), Range(0, 60)), reader),
            DataSource.PLAINTEXT,
        )
        service.run(
            build_correlation_functions(config),
            batch_size=100,
            on_progress=lambda d, t: calls.append((d, t)),
        )
    assert calls[-1] == (6, 6)


def test_raising_from_callback_cancels(tvla_file):
    def cancel_after_two(done, total):
        if done == 2:
            raise AnalysisCancelled()

    reader = H5ProjectFileReader(tvla_file)
    service = TvlaService(reader, RangeParameters(Range(0, 400), Range(0, 40)))
    spy = MagicMock(wraps=reader.get_batch)
    reader.get_batch = spy

    with pytest.raises(AnalysisCancelled):
        service.calculate(batch_size=50, on_progress=cancel_after_two)
    assert spy.call_count == 2
    reader.close()
