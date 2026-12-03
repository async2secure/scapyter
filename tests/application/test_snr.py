from dataclasses import replace

import nbformat
import numpy as np
import pytest

from scapyter.application.analysis_runner import estimate_memory, run_snr
from scapyter.application.config import SnrConfig, config_from_json
from scapyter.application.notebook_export import config_to_notebook
from scapyter.application.results_io import load_report, save_report
from scapyter.domain.value_object import Range
from tests.application.test_notebook_export import execute
from tests.conftest import KEY, LEAK_SAMPLE


def quiet(done, total):
    pass


def test_config_requires_the_known_key():
    config = SnrConfig(file_path="a.h5", known_key=KEY.hex(), byte_locations=(0, 3))
    assert config_from_json(config.to_json()) == config
    assert config.leakage_function == "Value"
    with pytest.raises(ValueError, match="known key"):
        SnrConfig(file_path="a.h5")
    with pytest.raises(ValueError, match="known key"):
        SnrConfig(file_path="a.h5", known_key="  ")
    with pytest.raises(ValueError, match="16 bytes"):
        SnrConfig(file_path="a.h5", known_key="00ff")
    with pytest.raises(ValueError, match="byte_locations"):
        SnrConfig(file_path="a.h5", known_key=KEY.hex(), byte_locations=(16,))


@pytest.mark.parametrize("leakage, classes", [("Value", 256), ("HammingWeight", 9)])
def test_snr_peaks_where_each_byte_leaks(aes_file, leakage, classes):
    config = SnrConfig(
        file_path=aes_file, known_key=KEY.hex(), leakage_function=leakage,
        byte_locations=(0, 5, 15), sample_range=Range(10, 50), batch_size=64,
    )
    progress = []
    report = run_snr(config, on_progress=lambda d, t: progress.append(d / t))

    assert progress[-1] == 1.0
    for byte in (0, 5, 15):
        sample, value = report.peak(byte)
        assert sample == LEAK_SAMPLE + byte
        assert value > 5 * report.noise_floor(byte)
        assert report.class_counts[byte] <= classes
        assert report.snr[byte].shape == (40,)


def test_key_matters_for_hamming_weight_classes_only(aes_file):
    wrong = (bytes([KEY[0], KEY[1], KEY[2] ^ 0x5A]) + KEY[3:]).hex()

    def peak(key, leakage):
        config = SnrConfig(
            file_path=aes_file, known_key=key, byte_locations=(2,), leakage_function=leakage
        )
        return run_snr(config, on_progress=quiet).peak(2)[1]

    assert peak(wrong, "HammingWeight") < 0.3 * peak(KEY.hex(), "HammingWeight")
    # value classes just relabel the plaintext byte, whatever the key
    assert peak(wrong, "Value") == pytest.approx(peak(KEY.hex(), "Value"))


def test_results_round_trip(aes_file, tmp_path):
    config = SnrConfig(file_path=aes_file, known_key=KEY.hex(), byte_locations=(1, 4), trace_range=(0, 500))
    report = run_snr(config, on_progress=quiet)
    loaded = load_report(save_report(report, tmp_path / "snr.h5"))
    assert loaded.config == config
    assert loaded.range_parameters == report.range_parameters
    assert loaded.class_counts == report.class_counts
    for byte in (1, 4):
        np.testing.assert_array_equal(loaded.snr[byte], report.snr[byte])
        assert loaded.peak(byte) == report.peak(byte)


def test_memory_grows_with_classes():
    config = SnrConfig(file_path="a.h5", known_key=KEY.hex())
    value = estimate_memory(config, 1000, 5000).accumulators
    hw = estimate_memory(replace(config, leakage_function="HammingWeight"), 1000, 5000).accumulators
    assert value > 20 * hw


def test_notebook_reproduces_runner(aes_file):
    config = SnrConfig(
        file_path=aes_file, known_key=KEY.hex(), byte_locations=(0, 7),
        leakage_function="HammingWeight", sample_range=Range(5, 45), batch_size=100,
    )
    notebook = config_to_notebook(config)
    nbformat.validate(notebook)
    namespace = execute(notebook, include_plots=True)
    report = run_snr(config, on_progress=quiet)
    for byte in (0, 7):
        np.testing.assert_allclose(namespace["snr"][byte], report.snr[byte])
