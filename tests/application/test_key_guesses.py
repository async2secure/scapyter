import numpy as np
import pytest

from scapyter.application.analysis_runner import run_chosen, run_cpa
from scapyter.application.config import ChosenConfig, CpaConfig
from scapyter.application.key_guesses import KeyGuessSpec, describe
from scapyter.domain.value_object import Range
from tests.conftest import KEY, LEAK_SAMPLE


@pytest.mark.parametrize(
    "text, kind, count",
    [
        ("", "all", 256),
        ("ALL", "all", 256),
        ("0x00-0xff", "all", 256),
        ("known", "known", 1),
        ("known + 20", "known", 21),
        ("0x10-0x1F", "values", 16),
        ("0x2b, 7 0x2B,0-3", "values", 6),
    ],
)
def test_parse(text, kind, count):
    spec = KeyGuessSpec.parse(text)
    assert (spec.kind, spec.count) == (kind, count)


@pytest.mark.parametrize("text", ["zz", "0x10-0x05", "256", "-1", "known+300", ",,"])
def test_parse_rejects(text):
    with pytest.raises(ValueError):
        KeyGuessSpec.parse(text)


def test_values_are_sorted_and_unique():
    assert KeyGuessSpec.parse("5, 1-3, 2").for_byte(0, None).values == [1, 2, 3, 5]


def test_known_uses_each_bytes_key():
    spec = KeyGuessSpec.parse("known")
    assert spec.for_byte(3, KEY).values == [KEY[3]]
    with pytest.raises(ValueError, match="known key"):
        spec.for_byte(3, None)


def test_known_plus_n_is_reproducible_and_contains_correct_byte():
    spec = KeyGuessSpec.parse("known+20")
    first = spec.for_byte(4, KEY).values
    assert first == spec.for_byte(4, KEY).values
    assert len(first) == 21 and KEY[4] in first
    assert first != spec.for_byte(5, KEY).values


def test_describe():
    assert describe("all") == "all 256 guesses"
    assert describe("known+3") == "the correct key byte + 3 others"
    assert describe("0-9") == "10 guesses"


def test_config_requires_known_key_for_known_guesses():
    with pytest.raises(ValueError, match="needs a known key"):
        CpaConfig(file_path="x", key_guesses="known")
    with pytest.raises(ValueError, match="Cannot read key guess"):
        CpaConfig(file_path="x", key_guesses="nope")
    config = CpaConfig(file_path="x", key_guesses="0-3")
    assert CpaConfig.from_dict(config.to_dict()) == config


def test_cpa_with_known_key_only(aes_file):
    report = run_cpa(
        CpaConfig(file_path=aes_file, byte_locations=(0, 9), known_key=KEY.hex(), key_guesses="known")
    )
    for result in report.results:
        assert list(result.key_candidates) == [KEY[result.byte_index]]
        assert result.corr_matrix.shape == (1, 60)
        assert np.argmax(np.abs(result.corr_matrix[0])) == LEAK_SAMPLE + result.byte_index
    assert set(report.known_key_ranks.values()) == {0}


def test_cpa_with_guess_range_matches_full_run_rows(aes_file):
    subset = run_cpa(CpaConfig(file_path=aes_file, byte_locations=(1,), key_guesses="0x70-0x80"))
    full = run_cpa(CpaConfig(file_path=aes_file, byte_locations=(1,)))
    np.testing.assert_allclose(
        subset.results[0].corr_matrix, full.results[0].corr_matrix[0x70:0x81]
    )
    assert subset.recovered_bytes[1] == KEY[1]  # 0x7E is in the range


def test_cpa_rank_is_none_when_correct_byte_not_tested(aes_file):
    report = run_cpa(
        CpaConfig(file_path=aes_file, byte_locations=(0,), known_key=KEY.hex(), key_guesses="0-15")
    )
    assert report.known_key_ranks == {0: None}


def test_chosen_known_guesses_use_the_derived_round_key(example_chosen_file):
    key = "5f82c2d9cfeb0fa321d7d982f8bd1045"
    report = run_chosen(
        ChosenConfig(
            file_path=example_chosen_file,
            sample_range=(0, 25),
            known_key=key,
            key_guesses="known+5",
            groups=[{"byte_locations": [2], "trace_range": [200, 300]}],
        )
    )
    result = report.results[0]
    assert len(result.key_candidates) == 6
    assert report.known_key_ranks == {2: 0}
