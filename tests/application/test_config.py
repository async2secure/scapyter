import pytest

from scapyter.application.config import (
    CpaConfig,
    TvlaConfig,
    config_from_dict,
    config_from_json,
    load_config,
)
from scapyter.domain.value_object import Range


def test_tvla_round_trip(tmp_path):
    config = TvlaConfig(
        file_path="t.h5",
        trace_range=Range(0, 100),
        sample_range=None,
        fixed_value="00 01 02",
        threshold=5.0,
    )
    path = tmp_path / "tvla.json"
    config.save(path)
    assert load_config(path) == config
    assert config.fixed_value_bytes == bytes([0, 1, 2])


def test_cpa_round_trip():
    config = CpaConfig(
        file_path="c.h5",
        sample_range=Range(10, 50),
        byte_locations=[3, 1],
        known_key="2b7e151628aed2a6abf7158809cf4f3c",
        target="InvSboxOutput",
        data_source="ciphertext",
    )
    data = config.to_dict()
    assert data["analysis"] == "cpa"
    assert data["sample_range"] == [10, 50]
    assert data["byte_locations"] == [3, 1]
    assert config_from_json(config.to_json()) == config


def test_blank_optional_strings_become_none():
    assert TvlaConfig(file_path="x", fixed_value="  ").fixed_value is None
    assert CpaConfig(file_path="x", known_key="").known_key is None


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"target": "Nope"}, "target"),
        ({"leakage_function": "Nope"}, "leakage_function"),
        ({"data_source": "key"}, "data_source"),
        ({"byte_locations": ()}, "empty"),
        ({"byte_locations": (1, 1)}, "duplicates"),
        ({"byte_locations": (16,)}, "between 0 and 15"),
        ({"known_key": "abcd"}, "16 bytes"),
        ({"known_key": "zz" * 16}, "hex"),
        ({"batch_size": 0}, "batch_size"),
        ({"trace_range": Range(5, 5)}, "trace_range"),
        ({"sample_range": (-1, 4)}, "sample_range"),
    ],
)
def test_cpa_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CpaConfig(file_path="x", **kwargs)


def test_tvla_validation():
    with pytest.raises(ValueError, match="threshold"):
        TvlaConfig(file_path="x", threshold=0)
    with pytest.raises(ValueError, match="hex"):
        TvlaConfig(file_path="x", fixed_value="xyz")


def test_resolve_ranges_fills_defaults_and_checks_bounds():
    config = CpaConfig(file_path="x", trace_range=Range(10, 20))
    params = config.resolve_ranges(trace_count=100, sample_count=50)
    assert params.trace_range == Range(10, 20)
    assert params.sample_range == Range(0, 50)

    with pytest.raises(ValueError, match="exceeds"):
        config.resolve_ranges(trace_count=15, sample_count=50)


def test_config_from_dict_rejects_wrong_or_unknown():
    with pytest.raises(ValueError, match="Unknown analysis"):
        config_from_dict({"analysis": "dpa", "file_path": "x"})
    with pytest.raises(ValueError, match="Unknown cpa config fields"):
        config_from_dict({"analysis": "cpa", "file_path": "x", "colour": "red"})
    with pytest.raises(ValueError, match="not 'tvla'"):
        TvlaConfig.from_dict({"analysis": "cpa", "file_path": "x"})

