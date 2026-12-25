"""use_gpu for bivariate CPA: same results as the CPU, and a clear fallback
without a GPU."""

import sys
from dataclasses import replace

import numpy as np
import pytest

from scapyter.application.analysis_runner import build_leakage_models, run_cpa
from scapyter.application.config import CpaConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.domain.analysis.correlation import bivariate_cpa
from scapyter.domain.analysis.correlation.bivariate_cpa import (
    BivariateCpaService,
    GpuUnavailable,
    usable_gpu,
)
from scapyter.domain.value_object import Range, RangeParameters
from tests.application.test_bivariate_cpa import DELAY, WINDOWS, config_for, path  # noqa: F401
from tests.application.test_second_order_cpa import BYTES, known_key_peaks
from tests.conftest import KEY


@pytest.fixture(scope="module")
def torch():
    try:
        return usable_gpu()
    except GpuUnavailable as exc:
        pytest.skip(str(exc))


def quiet(done, total):
    pass


# -- engine: GPU matches the CPU ------------------------------------------ #
@pytest.mark.parametrize("max_classes", [512, 3])  # grouped on the CPU, and not
@pytest.mark.parametrize("offset", [0.0, 1000.0])
def test_gpu_matches_cpu(torch, max_classes, offset):
    from types import SimpleNamespace

    rng = np.random.default_rng(8)
    n = 700
    traces = (rng.gamma(2.0, 1.0, (n, 14)) + offset).astype(np.float32)
    traces[:, 2] = offset + 0.1  # constant sample
    traces[:, 3] = traces[:, 11] = offset + np.tile([-1, 1], n // 2)  # constant product
    known = rng.integers(0, 9, (n, 1), dtype=np.uint8)
    model = SimpleNamespace(
        byte_location=0,
        key_byte_guesses=[0, 1, 2],
        calculate=lambda k: np.column_stack([k[:, 0], np.full(len(k), 7), (k[:, 0] * 5) % 9]),
    )
    reader = SimpleNamespace(
        get_batch=lambda t, sample_range: SimpleNamespace(
            traces=traces[t.to_slice, sample_range.to_slice], metadata={"rand": known[t.to_slice]}
        )
    )
    first, second = Range(1, 7), Range(4, 13)

    def correlate(use_gpu, **extra):
        [r] = BivariateCpaService(
            reader, RangeParameters(Range(0, n), first), second, "rand",
            use_gpu=use_gpu, **extra,
        ).run([model], batch_size=64, on_progress=quiet)
        return r

    on_cpu = correlate(False, max_classes=max_classes)
    on_gpu = correlate(True)
    np.testing.assert_allclose(on_gpu.corr_matrix, on_cpu.corr_matrix, atol=2e-5)
    np.testing.assert_array_equal(on_gpu.corr_matrix[1], 0)  # constant guess
    np.testing.assert_array_equal(on_gpu.corr_matrix[:, 2 - first.start], 0)  # constant sample


def test_gpu_run_recovers_the_key(torch, path):  # noqa: F811
    report = run_cpa(config_for(path, use_gpu=True), on_progress=quiet)
    assert report.used_gpu and report.gpu_problem is None
    assert set(report.known_key_ranks.values()) == {0}
    for i, byte in enumerate(BYTES):
        pair = report.result_for(byte).best_pair(KEY[byte], report.sample_start)
        assert pair[1] - pair[0] == DELAY


# -- the automatic choice ------------------------------------------------- #
@pytest.mark.parametrize("use_gpu", [None, True, False])
@pytest.mark.parametrize("threshold", [195, 196])  # the windows make 13 x 15 = 195 pairs
def test_automatic_choice_follows_the_pair_count(torch, path, monkeypatch, use_gpu, threshold):  # noqa: F811
    monkeypatch.setattr(bivariate_cpa, "AUTO_GPU_PAIRS", threshold)
    report = run_cpa(config_for(path, use_gpu=use_gpu), on_progress=quiet)
    assert report.used_gpu == (threshold <= 195 if use_gpu is None else use_gpu)
    assert report.gpu_problem is None
    assert set(report.known_key_ranks.values()) == {0}


# -- falling back to the CPU ---------------------------------------------- #
@pytest.mark.parametrize("missing", ["torch", "device"])
def test_without_a_gpu_the_cpu_is_used(path, monkeypatch, missing):  # noqa: F811
    if missing == "torch":
        monkeypatch.setitem(sys.modules, "torch", None)
    else:
        def no_gpu():
            raise GpuUnavailable("PyTorch found no CUDA GPU")

        monkeypatch.setattr(bivariate_cpa, "usable_gpu", no_gpu)
    report = run_cpa(config_for(path, use_gpu=True), on_progress=quiet)
    assert "PyTorch" in report.gpu_problem and not report.used_gpu
    assert set(report.known_key_ranks.values()) == {0}  # the CPU still recovers it


def test_automatic_choice_without_a_gpu_is_not_a_problem(path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(bivariate_cpa, "AUTO_GPU_PAIRS", 1)
    monkeypatch.setitem(sys.modules, "torch", None)
    report = run_cpa(config_for(path, use_gpu=None), on_progress=quiet)
    assert not report.used_gpu and report.gpu_problem is None
    assert set(report.known_key_ranks.values()) == {0}


def test_running_out_of_gpu_memory_falls_back(path, monkeypatch):  # noqa: F811
    """A GPU is claimed, but building its engine runs out of memory: the whole
    run finishes on the CPU and still recovers the key."""
    fake_torch = object()
    monkeypatch.setattr(BivariateCpaService, "_find_gpu", lambda self: fake_torch)

    real_init = bivariate_cpa._ByteProducts.__init__

    def failing_init(self, leakage, first, second, max_classes, torch=None):
        if torch is fake_torch:
            raise GpuUnavailable("the GPU ran out of memory")
        real_init(self, leakage, first, second, max_classes)

    monkeypatch.setattr(bivariate_cpa._ByteProducts, "__init__", failing_init)
    report = run_cpa(config_for(path, use_gpu=True), on_progress=quiet)
    assert "out of memory" in report.gpu_problem and not report.used_gpu
    assert set(report.known_key_ranks.values()) == {0}  # the CPU finished the job


# -- config, notebook, GUI ------------------------------------------------ #
def test_config_carries_use_gpu():
    for use_gpu in (True, False, None):
        config = config_for("x.h5", use_gpu=use_gpu)
        assert config_from_json(config.to_json()) == config
        assert config.use_gpu is use_gpu
    with pytest.raises(ValueError, match="use_gpu applies to bivariate"):
        CpaConfig("x.h5", use_gpu=True)  # no second window
    old = CpaConfig("x.h5").to_dict()
    del old["use_gpu"]  # saved before there was a GPU option
    assert CpaConfig.from_dict(old).use_gpu is None


@pytest.mark.parametrize("use_gpu, expected", [(True, "use_gpu=True"), (False, "use_gpu=False"), (None, None)])
def test_notebook_carries_use_gpu(use_gpu, expected):
    config = config_for("x.h5", use_gpu=use_gpu)
    source = "\n".join(c.source for c in config_to_notebook(config).cells if c.cell_type == "code")
    assert (expected in source) if expected else ("use_gpu" not in source)


def test_gui_compute_on(path):  # noqa: F811
    pytest.importorskip("panel")
    from scapyter.gui.app import ScapyterApp

    tab = ScapyterApp(path).cpa
    assert not tab.compute_on.visible  # first order
    assert tab.config_from_widgets().use_gpu is None  # first order carries nothing
    tab.order.value = "bivariate"
    assert tab.compute_on.visible
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = 20, 35
    tab._copy_window2()
    tab.ranges.sample_start.value, tab.ranges.sample_end.value = 5, 18
    for value, use_gpu in (("gpu", True), ("cpu", False), ("auto", None)):
        tab.compute_on.value = value
        assert tab.config_from_widgets().use_gpu is use_gpu
    for use_gpu, value in ((True, "gpu"), (False, "cpu"), (None, "auto")):
        tab.set_config(config_for(path, use_gpu=use_gpu))
        assert tab.compute_on.value == value


def test_gui_reports_the_cpu_fallback(path, monkeypatch):  # noqa: F811
    pytest.importorskip("panel")
    import asyncio

    from scapyter.gui.app import ScapyterApp

    monkeypatch.setitem(sys.modules, "torch", None)
    tab = ScapyterApp(path).cpa
    tab.set_config(config_for(path, use_gpu=True))
    assert tab.compute_on.value == "gpu"
    asyncio.run(tab._on_run())
    assert tab.report is not None, tab.message.object
    assert "Ran on the CPU" in tab.results[0].object
