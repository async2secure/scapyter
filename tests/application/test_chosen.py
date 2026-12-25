import numpy as np
import pytest

from scapyter.application.analysis_runner import detect_chosen_groups, run_chosen
from scapyter.application.chosen_modes import CHOSEN_MODES
from scapyter.application.config import ChosenConfig, ChosenGroup, config_from_json
from scapyter.domain.value_object import Range
from scapyter.infrastructure.h5.readers.h5_project_file_reader import H5ProjectFileReader
from tests.conftest import make_chosen_file

FIPS_128 = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
FIPS_256 = bytes.fromhex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")


# --------------------------------------------------------------------------- #
# Modes: derived keys
# --------------------------------------------------------------------------- #
def test_expected_keys_match_fips197():
    modes = CHOSEN_MODES
    assert modes["chosen_plaintext"].expected_key(FIPS_128) == FIPS_128
    assert modes["chosen_ciphertext"].expected_key(FIPS_128).hex() == "d014f9a8c9ee2589e13f0cc8b6630ca6"
    assert modes["chosen_plaintext_round2"].expected_key(FIPS_128).hex() == "a0fafe1788542cb123a339392a6c7605"
    # IMC of FIPS-197 AES-256 round key 13 (cafaaae3 e4d59b34 9adf6ace bd10190d)
    from scapyter.domain.targets.utils import inverse_mix_columns

    k13 = np.frombuffer(bytes.fromhex("cafaaae3e4d59b349adf6acebd10190d"), np.uint8)
    assert modes["chosen_ciphertext_round13"].expected_key(FIPS_256) == bytes(inverse_mix_columns(k13))


def test_derived_last_round_key_matches_example_capture(example_chosen_file):
    with H5ProjectFileReader(example_chosen_file) as reader:
        key = bytes(reader.get_metadata("key", Range(0, 1))[0])
        last_round_key = bytes(reader.get_metadata("last_round_key", Range(0, 1))[0])
    assert CHOSEN_MODES["chosen_ciphertext"].expected_key(key) == last_round_key


def test_mode_key_checks():
    with pytest.raises(ValueError, match="32-byte"):
        CHOSEN_MODES["chosen_ciphertext_round13"].expected_key(FIPS_128)
    with pytest.raises(ValueError, match="K0"):
        CHOSEN_MODES["chosen_plaintext_round2"].target_factory(None)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_chosen_config_round_trip():
    config = ChosenConfig(
        file_path="x.h5",
        mode="chosen_plaintext_round2",
        groups=[{"byte_locations": [0, 1], "trace_range": [0, 100]}, ChosenGroup((2,), Range(100, 200))],
        round_key=FIPS_128.hex(),
        known_key=FIPS_128.hex(),
        sample_range=(5, 50),
    )
    assert config_from_json(config.to_json()) == config
    assert config.to_dict()["groups"][1] == {"byte_locations": [2], "trace_range": [100, 200]}
    assert config.expected_key.hex() == "a0fafe1788542cb123a339392a6c7605"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"mode": "nope"}, "mode"),
        ({"mode": "chosen_plaintext_round2"}, "needs round_key"),
        ({"mode": "chosen_plaintext_round2", "round_key": "abcd"}, "16 bytes"),
        ({"round_key": FIPS_128.hex()}, "does not use"),
        ({"known_key": FIPS_256.hex()}, "16-byte master key"),
        ({"mode": "chosen_ciphertext_round13", "round_key": FIPS_128.hex(), "known_key": FIPS_128.hex()}, "32-byte"),
        ({"groups": [{"byte_locations": [1], "trace_range": [0, 5]}, {"byte_locations": [1], "trace_range": [5, 9]}]}, "more than one group"),
        ({"groups": [{"byte_locations": [], "trace_range": [0, 5]}]}, "at least one byte"),
        ({"groups": [{"byte_locations": [16], "trace_range": [0, 5]}]}, "between 0 and 15"),
        ({"groups": [{"byte_locations": [1], "trace_range": [5, 5]}]}, "not valid"),
    ],
)
def test_chosen_config_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChosenConfig(file_path="x", **kwargs)


def test_groups_must_fit_file():
    config = ChosenConfig(file_path="x", groups=[{"byte_locations": [0], "trace_range": [0, 500]}])
    with pytest.raises(ValueError, match="exceeds"):
        config.check_groups_fit(100)


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def test_real_capture_auto_detects_blocks_and_recovers_key(example_chosen_file):
    with H5ProjectFileReader(example_chosen_file) as reader:
        key = bytes(reader.get_metadata("key", Range(0, 1))[0])

    calls = []
    report = run_chosen(
        ChosenConfig(file_path=example_chosen_file, sample_range=(0, 25), known_key=key.hex()),
        on_progress=lambda d, t: calls.append((d, t)),
    )

    assert [g.byte_locations for g in report.groups] == [(b,) for b in range(16)]
    assert [g.trace_range.as_tuple for g in report.groups] == [(100 * b, 100 * b + 100) for b in range(16)]
    assert bytes(report.recovered_bytes[b] for b in range(16)) == key
    assert set(report.known_key_ranks.values()) == {0}
    assert calls[-1][0] == calls[-1][1]
    assert report.score_label == "Σ|correlation|"


def test_explicit_groups_attack_only_those_bytes(example_chosen_file):
    report = run_chosen(
        ChosenConfig(
            file_path=example_chosen_file,
            sample_range=(0, 25),
            groups=[{"byte_locations": [3], "trace_range": [300, 400]}],
        )
    )
    assert [r.byte_index for r in report.results] == [3]
    assert report.known_key_ranks is None


@pytest.mark.parametrize(
    "mode_name, master, round_key_round",
    [
        ("chosen_plaintext", FIPS_128, None),
        ("chosen_ciphertext", FIPS_128, None),
        ("chosen_plaintext_round2", FIPS_128, 0),
        ("chosen_ciphertext_round13", FIPS_256, 14),
        ("chosen_ciphertext_round14", FIPS_256, None),
    ],
)
def test_every_mode_recovers_its_key_on_synthetic_capture(tmp_path, mode_name, master, round_key_round):
    from scapyter.domain.key_scheduler import AesKeyScheduler

    round_key = (
        None
        if round_key_round is None
        else AesKeyScheduler(0, round_key_round, master).schedule()
        if round_key_round
        else master[:16]
    )
    path = make_chosen_file(tmp_path / f"{mode_name}.h5", mode_name, master, round_key)
    config = ChosenConfig(
        file_path=path,
        mode=mode_name,
        round_key=None if round_key is None else round_key.hex(),
        known_key=master.hex(),
        sample_range=(0, 16),
    )
    report = run_chosen(config)

    expected = CHOSEN_MODES[mode_name].expected_key(master)
    assert sorted(b for g in report.groups for b in g.byte_locations) == list(range(16))

    # At each byte's own leak sample the correct guess must win.
    for b in range(16):
        scores = report.result_for(b).corr_matrix[:, b]
        assert int(np.argmax(scores)) == expected[b], f"byte {b}"

    if mode_name != "chosen_plaintext_round2":
        assert bytes(report.recovered_bytes[b] for b in range(16)) == expected
    # Round 2: one varying plaintext byte drives a whole column, so a wrong
    # guess for byte b can peak on a neighbouring byte's leak sample (a ghost
    # peak). Over all samples the correct byte must still be close to the top.
    assert max(report.known_key_ranks.values()) <= 1


def test_detection_fails_clearly_without_chosen_blocks(tmp_path, aes_file):
    # aes_file has random plaintexts but no ciphertext metadata
    with H5ProjectFileReader(aes_file) as reader:
        with pytest.raises(ValueError):
            detect_chosen_groups(reader, CHOSEN_MODES["chosen_ciphertext"], Range(0, 600))


def test_known_data_can_come_from_another_metadata_field(tmp_path):
    """The chosen inputs stored under another name are used when data_source names it."""
    from tests.conftest import _write

    path = make_chosen_file(tmp_path / "chosen.h5", "chosen_plaintext", FIPS_128)
    # rebuild it with the chosen plaintexts under "chosen_input"
    with H5ProjectFileReader(path) as reader:
        batch = reader.get_batch(Range(0, reader.trace_count))
    metadata = {name: np.asarray(v) for name, v in batch.metadata.items()}
    metadata["chosen_input"] = metadata.pop("plaintext")
    metadata["plaintext"] = metadata["ciphertext"]  # random: no chosen blocks
    renamed = _write(tmp_path / "renamed.h5", np.asarray(batch.traces), metadata)

    config = ChosenConfig(
        file_path=renamed,
        mode="chosen_plaintext",
        data_source="chosen_input",
        known_key=FIPS_128.hex(),
        sample_range=(0, 16),
    )
    assert config.data_field == "chosen_input"
    assert config_from_json(config.to_json()) == config
    report = run_chosen(config)
    assert bytes(report.recovered_bytes[b] for b in range(16)) == FIPS_128

    # the default field is the mode's own, and a blank one means the same
    assert ChosenConfig(file_path="x.h5", mode="chosen_ciphertext", data_source=" ").data_field == "ciphertext"
