import os

import matplotlib
import nbformat
import numpy as np

from scapyter.application.analysis_runner import run_cpa, run_tvla
from scapyter.application.config import CpaConfig, TvlaConfig
from scapyter.application.notebook_export import (
    PLOT_TAG,
    config_to_notebook,
    notebook_to_bytes,
)
from scapyter.domain.value_object import Range
from tests.conftest import KEY

matplotlib.use("Agg")


def execute(notebook, include_plots=False):
    """Run the notebook's code cells in one namespace and return it."""
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        if PLOT_TAG in cell.metadata.get("tags", []) and not include_plots:
            continue
        source = "\n".join(
            line for line in cell.source.splitlines() if not line.startswith("%")
        )
        exec(compile(source, "<notebook>", "exec"), namespace)
    return namespace


def test_tvla_notebook_reproduces_runner(tvla_file):
    config = TvlaConfig(file_path=tvla_file, sample_range=Range(0, 30), threshold=4.0)
    notebook = config_to_notebook(config)
    nbformat.validate(notebook)

    namespace = execute(notebook)

    expected = run_tvla(config)
    np.testing.assert_allclose(namespace["result"].t_scores, expected.result.t_scores)
    np.testing.assert_array_equal(namespace["leaking_samples"], expected.leaking_samples)


def test_tvla_notebook_with_fixed_value(tvla_file):
    config = TvlaConfig(file_path=tvla_file, fixed_value=bytes(range(16)).hex())
    namespace = execute(config_to_notebook(config))
    np.testing.assert_allclose(namespace["result"].t_scores, run_tvla(config).result.t_scores)


def test_cpa_notebook_reproduces_runner(aes_file, capsys):
    config = CpaConfig(
        file_path=aes_file,
        trace_range=Range(0, 500),
        byte_locations=(0, 7),
        known_key=KEY.hex(),
    )
    namespace = execute(config_to_notebook(config), include_plots=True)

    expected = run_cpa(config)
    for got, want in zip(namespace["results"], expected.results):
        assert got.byte_index == want.byte_index
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)

    out = capsys.readouterr().out
    assert f"recovered: {KEY[0]:02X} {KEY[7]:02X}" in out
    assert "correct key rank: 0" in out


def test_notebook_mentions_config_and_serializes(aes_file):
    config = CpaConfig(file_path=aes_file, byte_locations=(1,))
    notebook = config_to_notebook(config)
    assert '"byte_locations"' in notebook.cells[0].source
    data = notebook_to_bytes(notebook)
    assert nbformat.reads(data.decode(), as_version=4).cells[1].source == notebook.cells[1].source


def test_chosen_notebook_reproduces_runner(example_chosen_file, capsys):
    from scapyter.application.analysis_runner import run_chosen
    from scapyter.application.config import ChosenConfig

    key = "5f82c2d9cfeb0fa321d7d982f8bd1045"
    for groups in ((), [{"byte_locations": [2], "trace_range": [200, 300]}]):
        config = ChosenConfig(
            file_path=example_chosen_file, sample_range=(0, 25), known_key=key, groups=groups
        )
        notebook = config_to_notebook(config)
        nbformat.validate(notebook)
        namespace = execute(notebook, include_plots=True)

        expected = run_chosen(config)
        got = sorted(namespace["results"], key=lambda r: r.byte_index)
        want = sorted(expected.results, key=lambda r: r.byte_index)
        assert [r.byte_index for r in got] == [r.byte_index for r in want]
        for g, w in zip(got, want):
            np.testing.assert_allclose(g.corr_matrix, w.corr_matrix)
    assert "correct key rank: 0" in capsys.readouterr().out


def test_chosen_notebook_with_round_key(tmp_path):
    from scapyter.application.config import ChosenConfig
    from scapyter.domain.analysis.correlation.key_ranking import best_guess
    from scapyter.domain.key_scheduler import AesKeyScheduler
    from tests.conftest import make_chosen_file

    master = bytes.fromhex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")
    k14 = AesKeyScheduler(0, 14, master).schedule()
    path = make_chosen_file(tmp_path / "r13.h5", "chosen_ciphertext_round13", master, k14)
    config = ChosenConfig(
        file_path=path,
        mode="chosen_ciphertext_round13",
        round_key=k14.hex(),
        known_key=master.hex(),
        sample_range=(0, 16),
    )
    namespace = execute(config_to_notebook(config))

    recovered = bytes(best_guess(r) for r in sorted(namespace["results"], key=lambda r: r.byte_index))
    assert recovered == config.expected_key


def test_restricted_key_guesses_are_written_out(aes_file, example_chosen_file):
    from scapyter.application.analysis_runner import run_chosen
    from scapyter.application.config import ChosenConfig

    config = CpaConfig(file_path=aes_file, byte_locations=(0, 3), known_key=KEY.hex(), key_guesses="known+2")
    notebook = config_to_notebook(config)
    assert "key_guesses = {" in notebook.cells[2].source
    namespace = execute(notebook)
    for got, want in zip(namespace["results"], run_cpa(config).results):
        assert list(got.key_candidates) == list(want.key_candidates)
        np.testing.assert_allclose(got.corr_matrix, want.corr_matrix)

    chosen = ChosenConfig(
        file_path=example_chosen_file,
        sample_range=(0, 25),
        key_guesses="0x50-0x5F",
        groups=[{"byte_locations": [0], "trace_range": [0, 100]}],
    )
    namespace = execute(config_to_notebook(chosen))
    got = namespace["results"][0]
    assert list(got.key_candidates) == list(range(0x50, 0x60))
    np.testing.assert_allclose(got.corr_matrix, run_chosen(chosen).results[0].corr_matrix)
