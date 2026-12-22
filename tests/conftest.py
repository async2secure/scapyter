import numpy as np
import pytest

from scapyter.domain.leakage_functions.constants.hamming_weight_value import HW
from scapyter.domain.targets.constants.sbox_values import SBOX
from scapyter.domain.value_object import Batch
from scapyter.infrastructure.h5.writers.h5_project_file_writer import H5ProjectFileWriter

KEY = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
LEAK_SAMPLE = 20  # byte b leaks HW(Sbox(pt[b] ^ k[b])) at sample LEAK_SAMPLE + b


def _write(path, traces, metadata, batch_size=64):
    writer = H5ProjectFileWriter(str(path), len(traces))
    for start in range(0, len(traces), batch_size):
        stop = min(start + batch_size, len(traces))
        writer.save_batch(
            Batch(
                indices=range(start, stop),
                traces=traces[start:stop],
                metadata={k: v[start:stop] for k, v in metadata.items()},
            )
        )
    return str(path)


@pytest.fixture(scope="session")
def aes_file(tmp_path_factory):
    """Random-plaintext AES traces with first-round S-box leakage for every byte."""
    rng = np.random.default_rng(1234)
    n, samples = 600, 60
    plaintext = rng.integers(0, 256, size=(n, 16), dtype=np.uint8)
    key = np.frombuffer(KEY, dtype=np.uint8)

    traces = rng.normal(0, 1.0, size=(n, samples)).astype(np.float32)
    leak = HW[SBOX[plaintext ^ key]].astype(np.float32)
    traces[:, LEAK_SAMPLE : LEAK_SAMPLE + 16] += leak

    path = tmp_path_factory.mktemp("aes") / "aes.h5"
    return _write(path, traces, {"plaintext": plaintext, "key": np.tile(key, (n, 1))})


@pytest.fixture(scope="session")
def tvla_file(tmp_path_factory):
    """Fixed-vs-random set; fixed traces have a mean shift at samples 10..12."""
    rng = np.random.default_rng(99)
    n, samples = 400, 40
    fixed = np.arange(16, dtype=np.uint8)
    is_fixed = rng.random(n) < 0.5
    plaintext = rng.integers(0, 256, size=(n, 16), dtype=np.uint8)
    plaintext[is_fixed] = fixed

    traces = rng.normal(0, 1.0, size=(n, samples)).astype(np.float32)
    traces[is_fixed, 10:13] += 1.5

    path = tmp_path_factory.mktemp("tvla") / "tvla.h5"
    return _write(path, traces, {"plaintext": plaintext})


JITTER_WINDOW = (40, 70)  # trigger pattern position in a trace with shift 0
JITTER_LEAK = 120  # byte b leaks at JITTER_LEAK + b (+ the trace's shift)


def make_jittered_traces(n=400, samples=200, max_jitter=15, seed=5):
    """AES S-box leakage behind a random trigger pattern, every trace shifted
    by a random number of samples (``shifts[i]``; trace 0 is not shifted)."""
    rng = np.random.default_rng(seed)
    plaintext = rng.integers(0, 256, size=(n, 16), dtype=np.uint8)
    key = np.frombuffer(KEY, dtype=np.uint8)
    leak = HW[SBOX[plaintext ^ key]].astype(np.float32)
    pattern = rng.normal(0, 3.0, JITTER_WINDOW[1] - JITTER_WINDOW[0]).astype(np.float32)

    shifts = rng.integers(-max_jitter, max_jitter + 1, n)
    shifts[0] = 0
    traces = rng.normal(0, 0.5, size=(n, samples)).astype(np.float32)
    for i, shift in enumerate(shifts):
        traces[i, JITTER_WINDOW[0] + shift : JITTER_WINDOW[1] + shift] += pattern
        traces[i, JITTER_LEAK + shift : JITTER_LEAK + shift + 16] += leak[i]
    metadata = {"plaintext": plaintext, "key": np.tile(key, (n, 1))}
    return traces, metadata, shifts


@pytest.fixture(scope="session")
def jitter_file(tmp_path_factory):
    traces, metadata, shifts = make_jittered_traces()
    path = tmp_path_factory.mktemp("jitter") / "jitter.h5"
    return _write(path, traces, metadata), shifts


@pytest.fixture(autouse=True)
def _isolated_config_dir(tmp_path, monkeypatch):
    """Keep the GUI's recent-files list out of the real home directory."""
    monkeypatch.setenv("SCAPYTER_CONFIG_DIR", str(tmp_path / "scapyter-config"))
    # never pop up desktop file dialogs during tests
    monkeypatch.setenv("SCAPYTER_NATIVE_DIALOGS", "0")


EXAMPLE_CHOSEN_FILE = "examples/chosen_plaintext_analysis/aes128_perbyte.h5"


@pytest.fixture(scope="session")
def example_chosen_file():
    """Real chosen-plaintext capture shipped with the repo (16 blocks x 100 traces)."""
    import h5py
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / EXAMPLE_CHOSEN_FILE
    if not path.exists() or not h5py.is_hdf5(path):
        pytest.skip("example chosen-plaintext capture not available")
    return str(path)


def make_chosen_file(path, mode_name, master_key, round_key=None, per_block=150, seed=7):
    """Synthetic chosen-input capture for ``mode_name``.

    Blocks vary one known-data byte each (the bytes needed to reach all 16
    key bytes); sample b leaks the summed Hamming weights of the mode's four
    target bytes for key byte b, computed with the correct key.
    """
    from scapyter.application.chosen_modes import CHOSEN_MODES

    mode = CHOSEN_MODES[mode_name]
    expected = np.frombuffer(mode.expected_key(master_key), np.uint8)
    factory = mode.target_factory(round_key)
    targets = [factory(ob) for ob in range(4)]

    varied = {
        "chosen_plaintext": range(16),
        "chosen_ciphertext": range(16),
        "chosen_plaintext_round2": range(4),  # each reaches one full column
        "chosen_ciphertext_round13": (0, 4, 8, 12),  # row 0 of each column
        "chosen_ciphertext_round14": range(16),
    }[mode_name]

    rng = np.random.default_rng(seed)
    fixed = rng.integers(0, 256, 16, dtype=np.uint8)
    blocks = []
    for byte in varied:
        block = np.tile(fixed, (per_block, 1))
        block[:, byte] = rng.integers(0, 256, per_block, dtype=np.uint8)
        blocks.append(block)
    known = np.vstack(blocks)

    traces = rng.normal(0, 1.0, size=(len(known), 24)).astype(np.float32)
    for b in range(16):
        leak = sum(HW[t.calculate(known, b, int(expected[b]))] for t in targets)
        traces[:, b] += leak.astype(np.float32)

    other = rng.integers(0, 256, size=known.shape, dtype=np.uint8)
    if mode.data_source.value == "plaintext":
        metadata = {"plaintext": known, "ciphertext": other}
    else:
        metadata = {"plaintext": other, "ciphertext": known}
    metadata["key"] = np.tile(np.frombuffer(master_key, np.uint8), (len(known), 1))
    return _write(path, traces, metadata)
