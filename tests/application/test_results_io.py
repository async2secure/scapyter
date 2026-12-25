import h5py
import numpy as np
import pytest

from scapyter.application.analysis_runner import run_chosen, run_cpa, run_tvla
from scapyter.application.config import ChosenConfig, CpaConfig, TvlaConfig
from scapyter.application.results_io import describe_results, load_report, save_report
from scapyter.domain.value_object import Range
from tests.conftest import KEY, make_chosen_file


def quiet(done, total):
    pass


def test_tvla_round_trip(tvla_file, tmp_path):
    report = run_tvla(TvlaConfig(file_path=tvla_file, trace_range=Range(10, 390)), on_progress=quiet)
    path = save_report(report, tmp_path / "tvla.h5")
    loaded = load_report(path)

    assert loaded.config == report.config
    assert loaded.result.trace_start == 10 and loaded.result.trace_end == 390
    np.testing.assert_array_equal(loaded.result.t_scores, report.result.t_scores)
    np.testing.assert_array_equal(loaded.leaking_samples, report.leaking_samples)


def test_cpa_round_trip(aes_file, tmp_path):
    config = CpaConfig(
        file_path=aes_file,
        sample_range=Range(10, 50),
        byte_locations=(0, 3, 7),
        known_key=KEY.hex(),
        key_guesses="known+10",
    )
    report = run_cpa(config, on_progress=quiet)
    loaded = load_report(save_report(report, tmp_path / "cpa.h5"))

    assert loaded.config == config
    assert loaded.range_parameters == report.range_parameters
    assert loaded.sample_start == 10
    for original, copy in zip(report.results, loaded.results):
        assert copy.byte_index == original.byte_index
        assert list(copy.key_candidates) == list(original.key_candidates)
        assert copy.corr_matrix.dtype == np.float32
        np.testing.assert_allclose(copy.corr_matrix, original.corr_matrix, atol=1e-6)
    assert loaded.recovered_bytes == report.recovered_bytes
    assert loaded.known_key_ranks == report.known_key_ranks


def test_cpa_can_keep_float64(aes_file, tmp_path):
    report = run_cpa(CpaConfig(file_path=aes_file, byte_locations=(0,)), on_progress=quiet)
    loaded = load_report(save_report(report, tmp_path / "cpa.h5", corr_dtype=np.float64))
    np.testing.assert_array_equal(loaded.results[0].corr_matrix, report.results[0].corr_matrix)


def test_chosen_round_trip_keeps_groups(tmp_path):
    master = bytes(range(16))
    trace_file = make_chosen_file(tmp_path / "cp.h5", "chosen_plaintext", master, per_block=60)
    config = ChosenConfig(file_path=trace_file, known_key=master.hex(), key_guesses="known+5")
    report = run_chosen(config, on_progress=quiet)
    loaded = load_report(save_report(report, tmp_path / "chosen.h5"))

    assert loaded.groups == report.groups
    assert loaded.recovered_bytes == report.recovered_bytes
    assert loaded.score_label == report.score_label


def test_save_replaces_the_file_and_leaves_no_partial(aes_file, tmp_path):
    path = tmp_path / "out" / "cpa.h5"
    first = run_cpa(CpaConfig(file_path=aes_file, byte_locations=(0, 1)), on_progress=quiet)
    second = run_cpa(CpaConfig(file_path=aes_file, byte_locations=(5,)), on_progress=quiet)
    save_report(first, path)
    save_report(second, path)

    assert [r.byte_index for r in load_report(path).results] == [5]
    assert list(path.parent.iterdir()) == [path]
    assert describe_results(path)["analysis"] == "cpa"


def test_load_rejects_other_files(aes_file, tvla_file, tmp_path):
    with pytest.raises(ValueError, match="not a scapyter results file"):
        load_report(aes_file)
    with pytest.raises(FileNotFoundError):
        load_report(tmp_path / "missing.h5")

    report = run_tvla(TvlaConfig(file_path=tvla_file), on_progress=quiet)
    path = save_report(report, tmp_path / "tvla.h5")
    with h5py.File(path, "a") as hf:
        hf.attrs["version"] = 99
    with pytest.raises(ValueError, match="newer"):
        load_report(path)
