"""use_gpu: same results as the CPU, and a clear fallback without a GPU."""

import sys

import numpy as np
import pytest

from scapyter.application.analysis.correlation.chosen_analysis import chosen_analysis_service
from scapyter.application.analysis_runner import run_chosen
from scapyter.application.config import ChosenConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.analysis.correlation.gpu import GpuUnavailable, usable_gpu
from scapyter.domain.analysis.correlation.input_sum_correlation import InputSumCorrelation
from tests.conftest import make_chosen_file
from tests.domain.analysis.correlation.test_input_sum_correlation import attack_for, make_data

KEY = bytes(range(16))


@pytest.fixture(scope="module")
def torch():
    try:
        return usable_gpu()
    except GpuUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture
def config(tmp_path):
    path = make_chosen_file(tmp_path / "chosen.h5", "chosen_plaintext", KEY)
    return ChosenConfig(file_path=path, known_key=KEY.hex(), use_gpu=True)


def quiet(done, total):
    pass


@pytest.mark.parametrize("max_inputs", [512, 100])  # 100: inputs get folded
@pytest.mark.parametrize("kind", ["chosen", "random"])
def test_gpu_matches_cpu(torch, monkeypatch, kind, max_inputs):
    from scapyter.domain.analysis.correlation import input_sum_correlation

    monkeypatch.setattr(input_sum_correlation, "GPU_CHUNK_SAMPLES", 10)  # several chunks
    traces, known = make_data(kind)
    traces[:, 7] = 3  # a constant sample
    models = attack_for("chosen_plaintext").build_models(0)
    correlation = InputSumCorrelation({0: models}, max_inputs, chunk_samples=8)
    correlation.update(traces, known)
    on_gpu, on_cpu = correlation.compute(0, torch), correlation.compute(0)
    assert on_gpu.dtype == np.float32
    np.testing.assert_allclose(on_gpu, on_cpu, atol=2e-5)
    np.testing.assert_array_equal(on_gpu[:, 7], 0)


def test_gpu_run_recovers_the_key(torch, config):
    report = run_chosen(config, on_progress=quiet)
    assert report.gpu_problem is None
    assert all(r.corr_matrix.dtype == np.float32 for r in report.results)
    assert bytes(v for _, v in sorted(report.recovered_bytes.items())) == KEY


@pytest.mark.parametrize("missing", ["torch", "device"])
def test_without_a_gpu_the_cpu_is_used(config, monkeypatch, missing):
    if missing == "torch":
        monkeypatch.setitem(sys.modules, "torch", None)
    else:
        def no_gpu():
            raise GpuUnavailable("PyTorch found no CUDA GPU")

        monkeypatch.setattr(chosen_analysis_service, "usable_gpu", no_gpu)
    report = run_chosen(config, on_progress=quiet)
    assert "PyTorch" in report.gpu_problem
    assert bytes(v for _, v in sorted(report.recovered_bytes.items())) == KEY


def test_running_out_of_gpu_memory_falls_back(config, monkeypatch):
    compute = InputSumCorrelation.compute

    def out_of_memory(self, key, torch=None):
        if torch is not None:
            raise GpuUnavailable("the GPU ran out of memory")
        return compute(self, key)

    monkeypatch.setattr(chosen_analysis_service, "usable_gpu", lambda: "torch")
    monkeypatch.setattr(InputSumCorrelation, "compute", out_of_memory)
    report = run_chosen(config, on_progress=quiet)
    assert "out of memory" in report.gpu_problem
    assert len(report.results) == 16


def test_config_and_notebook_carry_the_setting(config):
    assert config_from_json(config.to_json()) == config
    assert not ChosenConfig(file_path="x").use_gpu
    source = "\n".join(c.source for c in config_to_notebook(config).cells if c.cell_type == "code")
    assert "use_gpu=True" in source


def test_gui_reports_the_fallback(config, monkeypatch):
    pytest.importorskip("panel")
    import asyncio

    from scapyter.gui.app import ScapyterApp

    monkeypatch.setitem(sys.modules, "torch", None)
    tab = ScapyterApp(config.file_path).chosen
    tab.set_config(config)
    assert tab.use_gpu.value
    asyncio.run(tab._on_run())
    assert tab.report is not None
    assert tab.message.visible and "Ran on the CPU" in tab.message.object
