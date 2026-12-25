import numpy as np
import pytest
from scipy import stats

from scapyter.application.analysis_runner import run_cpa, run_tvla
from scapyter.application.config import CpaConfig, TvlaConfig
from scapyter.domain.value_object import Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from tests.conftest import KEY, LEAK_SAMPLE


def test_run_cpa_recovers_the_key(aes_file):
    report = run_cpa(CpaConfig(file_path=aes_file, known_key=KEY.hex()))

    assert bytes(report.recovered_bytes[b] for b in range(16)) == KEY
    assert all(rank == 0 for rank in report.known_key_ranks.values())

    result = report.result_for(5)
    best_row = result.corr_matrix[KEY[5]]
    assert np.argmax(np.abs(best_row)) == LEAK_SAMPLE + 5


def test_run_cpa_respects_ranges_and_bytes(aes_file):
    report = run_cpa(
        CpaConfig(
            file_path=aes_file,
            trace_range=Range(0, 400),
            sample_range=Range(LEAK_SAMPLE, LEAK_SAMPLE + 4),
            byte_locations=(2, 0),
        )
    )
    assert [r.byte_index for r in report.results] == [2, 0]
    assert report.result_for(0).corr_matrix.shape == (256, 4)
    assert report.known_key_ranks is None
    with pytest.raises(KeyError):
        report.result_for(7)


def test_run_cpa_rejects_ranges_outside_file(aes_file):
    with pytest.raises(ValueError, match="exceeds"):
        run_cpa(CpaConfig(file_path=aes_file, trace_range=Range(0, 10_000)))


def test_run_tvla_matches_scipy(tvla_file):
    report = run_tvla(TvlaConfig(file_path=tvla_file, batch_size=64))

    with H5ProjectFileReader(tvla_file) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
    is_fixed = (batch.plaintexts == np.arange(16, dtype=np.uint8)).all(axis=1)
    traces = batch.traces.astype(np.float64)
    expected = stats.ttest_ind(
        traces[is_fixed], traces[~is_fixed], equal_var=False
    ).statistic

    np.testing.assert_allclose(report.result.t_scores, expected, rtol=1e-6)
    assert not report.passed
    assert set(report.leaking_samples) == {10, 11, 12}
    assert report.max_abs_t > 4.5


def test_run_tvla_with_explicit_fixed_value_and_sample_window(tvla_file):
    report = run_tvla(
        TvlaConfig(
            file_path=tvla_file,
            sample_range=Range(20, 40),
            fixed_value=bytes(range(16)).hex(),
        )
    )
    assert report.result.sample_start == 20
    assert report.passed
