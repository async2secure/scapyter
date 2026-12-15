"""Two-stage AES-256 decryption attack in the CPA tab: DecryptLastRoundHD finds
K0, then "Use recovered key" feeds it to DecryptRound13HD as its round key."""

import pytest

from scapyter.gui.app import ScapyterApp
from tests.domain.test_hd_per_round_decrypt import FIPS_256, _hd_decrypt_file
from tests.gui.test_app import run


@pytest.fixture(scope="module")
def hd_file(tmp_path_factory):
    path, _ = _hd_decrypt_file(tmp_path_factory.mktemp("hd_gui") / "decrypt.h5", FIPS_256, seed=7)
    return path


def test_round_key_field_shows_only_for_keyed_targets(hd_file):
    tab = ScapyterApp(hd_file).cpa
    assert not tab.round_key.visible and not tab.use_recovered.visible

    tab.target.value = "DecryptRound13HD"
    assert tab.round_key.visible and tab.use_recovered.visible
    assert tab.round_key.label == "Round key K0 (hex)"

    tab.target.value = "DecryptLastRoundHD"
    assert not tab.round_key.visible


def test_use_recovered_key_needs_a_full_key(hd_file):
    tab = ScapyterApp(hd_file).cpa
    tab.target.value = "DecryptRound13HD"
    tab._use_recovered_key()
    assert tab.message.visible and tab.message.alert_type == "warning"
    assert tab.round_key.value == ""


def test_two_stage_attack_recovers_the_master_key(hd_file):
    tab = ScapyterApp(hd_file).cpa
    tab.data_source.value = "block_output"

    tab.target.value = "DecryptLastRoundHD"
    tab.known_key.value = FIPS_256[:16].hex()
    run(tab)
    assert not tab.message.visible, tab.message.object
    k0 = bytes(tab.report.recovered_bytes[b] for b in range(16))
    assert k0 == FIPS_256[:16]

    tab.target.value = "DecryptRound13HD"
    tab._use_recovered_key()
    assert tab.round_key.value == k0.hex()
    tab.known_key.value = FIPS_256[16:].hex()
    run(tab)
    assert not tab.message.visible, tab.message.object
    k1 = bytes(tab.report.recovered_bytes[b] for b in range(16))
    assert k0 + k1 == FIPS_256
    assert "16/16 bytes match" in tab.results[0].object


def test_round_key_is_saved_and_restored_with_the_config(hd_file):
    tab = ScapyterApp(hd_file).cpa
    tab.data_source.value = "block_output"
    tab.target.value = "DecryptRound13HD"
    tab.round_key.value = FIPS_256[:16].hex()
    config = tab.config_from_widgets()
    assert config.round_key == FIPS_256[:16].hex()

    other = ScapyterApp(hd_file).cpa
    other.apply_config(config)
    assert other.target.value == "DecryptRound13HD"
    assert other.round_key.visible and other.round_key.value == FIPS_256[:16].hex()

    # a stale round key is dropped when the target doesn't take one
    tab.target.value = "DecryptLastRoundHD"
    assert tab.config_from_widgets().round_key is None
