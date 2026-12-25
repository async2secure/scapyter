"""Progressive TVLA through the config, runner, results file, notebook and plots."""

import matplotlib
import numpy as np
import pytest

from scapyter.application.analysis_runner import estimate_memory, run_tvla
from scapyter.application.config import TvlaConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.application.results_io import load_report, save_report
from scapyter.domain.tvla.value_objects import TvlaResult
from scapyter.domain.value_object import Range
from scapyter.infrastructure.repositories.tvla.tvla_repository import TvlaResultRepository
from scapyter.ui.tvla_plotter import TvlaPlotter

matplotlib.use("Agg")


def quiet(done, total):
    pass


@pytest.fixture
def config(tvla_file):
    # 350 traces that do not start at 0, with a partial last step
    return TvlaConfig(file_path=tvla_file, trace_range=Range(50, 400), step_size=100)


def assert_same_steps(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert (a.trace_start, a.trace_end) == (b.trace_start, b.trace_end)
        assert (a.sample_start, a.sample_end) == (b.sample_start, b.sample_end)
        np.testing.assert_allclose(a.t_scores, b.t_scores)


def test_config_round_trip_and_validation(config):
    assert config_from_json(config.to_json()) == config
    assert TvlaConfig(file_path="x").step_size is None
    with pytest.raises(ValueError, match="step_size"):
        TvlaConfig(file_path="x", step_size=0)


def test_each_step_matches_a_separate_run(config, tvla_file):
    report = run_tvla(config, on_progress=quiet)
    assert [s.trace_count for s in report.progression] == [100, 200, 300, 350]
    assert report.result is report.progression[-1]
    separate = [
        run_tvla(TvlaConfig(file_path=tvla_file, trace_range=Range(50, end)), on_progress=quiet).result
        for end in (150, 250, 350, 400)
    ]
    assert_same_steps(report.progression, separate)


def test_first_leaking_step(tvla_file):
    kwargs = dict(file_path=tvla_file, step_size=20)
    report = run_tvla(TvlaConfig(**kwargs), on_progress=quiet)
    first = report.first_leaking_step
    assert first.max_abs_t > 4.5
    assert all(s.max_abs_t <= 4.5 for s in report.progression if s.trace_end < first.trace_end)
    report = run_tvla(TvlaConfig(**kwargs, threshold=1000), on_progress=quiet)
    assert report.first_leaking_step is None


def test_too_few_traces_is_explained(tvla_file):
    config = TvlaConfig(
        file_path=tvla_file, trace_range=Range(0, 2), step_size=1, fixed_value=bytes(range(16)).hex()
    )
    with pytest.raises(ValueError, match="at least two traces"):
        run_tvla(config, on_progress=quiet)


def test_memory_counts_every_step(config):
    assert estimate_memory(config, 400, 1000).accumulators == (5 + 4) * 8 * 1000


def test_results_file_round_trip(config, tmp_path):
    report = run_tvla(config, on_progress=quiet)
    loaded = load_report(save_report(report, tmp_path / "r.h5"))
    assert loaded.config == config
    assert_same_steps(loaded.progression, report.progression)
    np.testing.assert_array_equal(loaded.result.t_scores, report.result.t_scores)


def test_repository_round_trip(config, tmp_path):
    steps = run_tvla(config, on_progress=quiet).progression
    repository = TvlaResultRepository()
    repository.save_progression(tmp_path / "p.npz", list(steps))
    assert_same_steps(repository.load_progression(tmp_path / "p.npz"), steps)


def test_notebook_reproduces_runner(config):
    namespace = {}
    for cell in config_to_notebook(config).cells:
        if cell.cell_type == "code":
            exec(cell.source.replace("%matplotlib inline", ""), namespace)
    report = run_tvla(config, on_progress=quiet)
    assert_same_steps(namespace["results"], report.progression)
    assert namespace["result"] is namespace["results"][-1]


def test_plot_uses_trace_counts_not_end_positions():
    steps = [TvlaResult(np.array([-t, 1.0]), 1000, end, 0, 2) for t, end in ((2.0, 1250), (6.0, 1500))]
    line = TvlaPlotter().plot_progression(steps, show=False).lines[0]
    np.testing.assert_array_equal(line.get_xdata(), [250, 500])
    np.testing.assert_array_equal(line.get_ydata(), [2.0, 6.0])
