from scapyter.application import memory
from scapyter.application.analysis_runner import estimate_memory, run_tvla
from scapyter.application.config import ChosenConfig, CpaConfig, TvlaConfig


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
    assert known.batch == 200 * 25_000_000 * memory.BYTES_PER_BATCH_SAMPLE

    window = estimate_memory(CpaConfig(file_path="x", sample_range=(0, 1000)), 1000, 25_000_000)
    assert window.total < 128 * 2**20  # 16 x 256 x 1000 x 8 x 3 ~ 98 MB + one batch

    chosen = estimate_memory(
        ChosenConfig(file_path="x", groups=[{"byte_locations": [0, 1], "trace_range": [0, 10]}]),
        1000,
        5000,
    )
    # 10 inputs, a 256-guess result for each of 2 bytes, 3 trace statistics
    assert chosen.accumulators == (10 + 2 * 256 + 3) * 8 * 5000

    tvla = estimate_memory(TvlaConfig(file_path="x"), 1000, 25_000_000)
    assert tvla.accumulators == 6 * 8 * 25_000_000


def test_runner_uses_requested_batch_size(tvla_file):
    calls = []
    run_tvla(TvlaConfig(file_path=tvla_file, batch_size=10), on_progress=lambda d, t: calls.append(t))
    assert calls[-1] == 40  # 400 traces in batches of 10
