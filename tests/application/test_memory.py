import pytest

from scapyter.application import memory
from scapyter.application.analysis_runner import estimate_memory, run_tvla
from scapyter.application.config import ChosenConfig, CpaConfig, TvlaConfig


def test_fit_batch_size_shrinks_for_long_records():
    assert memory.fit_batch_size(200, 1_000) == 200
    per_trace = 25_000_000 * memory.BYTES_PER_BATCH_SAMPLE
    assert per_trace > memory.BATCH_BUDGET
    assert memory.fit_batch_size(200, 25_000_000) == 1
    assert memory.fit_batch_size(200, 100_000) == memory.BATCH_BUDGET // (100_000 * 48)


def test_available_memory_is_positive():
    assert memory.available_memory() > 0
    assert memory.memory_limit() < memory.available_memory()


def test_format_bytes():
    assert memory.format_bytes(512) == "512 B"
    assert memory.format_bytes(3 * 2**30) == "3.0 GB"


def test_estimates_scale_with_guesses_bytes_and_samples():
    full = estimate_memory(CpaConfig(file_path="x"), 1000, 25_000_000)
    known = estimate_memory(
        CpaConfig(file_path="x", known_key="00" * 16, key_guesses="known"), 1000, 25_000_000
    )
    assert full.accumulators > 200 * 2**30  # 16 x 256 x 25M x 8 x 3
    assert known.accumulators * 200 < full.accumulators
    assert known.batch == 25_000_000 * memory.BYTES_PER_BATCH_SAMPLE  # one trace

    window = estimate_memory(CpaConfig(file_path="x", sample_range=(0, 1000)), 1000, 25_000_000)
    assert window.total < 128 * 2**20  # 16 x 256 x 1000 x 8 x 3 ~ 98 MB + one batch

    chosen = estimate_memory(
        ChosenConfig(file_path="x", groups=[{"byte_locations": [0, 1], "trace_range": [0, 10]}]),
        1000,
        5000,
    )
    assert chosen.accumulators == 3 * 32 * 2 * 256 * 5000 * 8 + 3 * 8 * 5000

    tvla = estimate_memory(TvlaConfig(file_path="x"), 1000, 25_000_000)
    assert tvla.accumulators == 6 * 8 * 25_000_000


def test_runner_reads_fewer_traces_per_batch_for_long_records(tvla_file, monkeypatch):
    monkeypatch.setattr(memory, "BATCH_BUDGET", 40 * memory.BYTES_PER_BATCH_SAMPLE * 10)
    calls = []
    run_tvla(TvlaConfig(file_path=tvla_file, batch_size=200), on_progress=lambda d, t: calls.append(t))
    # 40 samples -> 10 traces per batch -> 400 traces in 40 batches
    assert calls[-1] == 40


def test_runners_refuse_runs_that_do_not_fit(aes_file, monkeypatch):
    from scapyter.application.analysis_runner import NotEnoughMemory, run_cpa

    monkeypatch.setattr(memory, "memory_limit", lambda: 256 * 2**10)  # run needs ~0.9 MB
    config = CpaConfig(file_path=aes_file, byte_locations=(0,))
    with pytest.raises(NotEnoughMemory, match="fewer key guesses"):
        run_cpa(config)
    assert run_cpa(config, check_memory=False).results[0].corr_matrix.shape == (256, 60)
