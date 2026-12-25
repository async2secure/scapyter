import pytest

from scapyter.domain.key_scheduler import key_rounds, round_keys

# FIPS-197 appendix A
AES128 = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
AES128_K10 = bytes.fromhex("d014f9a8c9ee2589e13f0cc8b6630ca6")
AES256 = bytes.fromhex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")
AES256_K14 = bytes.fromhex("fe4890d1e6188d0b046df344706c631e")


def test_aes128_schedule_matches_fips197():
    keys = round_keys(AES128)
    assert len(keys) == 11
    assert keys[0] == AES128
    assert keys[10] == AES128_K10


def test_aes256_schedule_matches_fips197():
    keys = round_keys(AES256)
    assert len(keys) == 15
    assert keys[0] + keys[1] == AES256
    assert keys[14] == AES256_K14


@pytest.mark.parametrize("key_round", key_rounds(16))
def test_aes128_from_any_round(key_round):
    expected = round_keys(AES128)
    assert round_keys(expected[key_round], key_round) == expected


@pytest.mark.parametrize("key_round", key_rounds(32))
def test_aes256_from_any_round_pair(key_round):
    expected = round_keys(AES256)
    pair = expected[key_round] + expected[key_round + 1]
    assert round_keys(pair, key_round) == expected


def test_bad_key_or_round_rejected():
    with pytest.raises(ValueError):
        round_keys(bytes(24))
    with pytest.raises(ValueError):
        round_keys(bytes(32), 3)
    with pytest.raises(ValueError):
        round_keys(bytes(16), 11)
