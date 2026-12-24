from __future__ import annotations

import pytest

from llmdata.units import Unit, list_units, select_parity, shuffled, split_units


def test_list_units_is_sorted_by_path_then_row_group():
    assert list_units({"b.parquet": 2, "a.parquet": 1}) == [
        Unit("a.parquet", 0),
        Unit("b.parquet", 0),
        Unit("b.parquet", 1),
    ]


def test_shuffle_is_deterministic_and_returns_new_list():
    units = list_units({"a": 50})
    first = shuffled(units, seed=7)
    assert first == shuffled(units, seed=7)
    assert first != units
    assert sorted(first) == units
    assert units == list_units({"a": 50})


def test_split_reserves_first_shuffled_units_for_validation():
    units = list_units({"a": 30})
    val, train = split_units(units, val_units=5, seed=1)
    assert len(val) == 5 and len(train) == 25
    assert not set(val) & set(train)
    assert sorted(val + train) == units


def test_split_is_stable_across_calls():
    units = list_units({"a": 30, "b": 4})
    assert split_units(units, 5, seed=3) == split_units(units, 5, seed=3)


def test_split_needs_more_units_than_validation():
    with pytest.raises(ValueError, match="row groups"):
        split_units(list_units({"a": 5}), val_units=5, seed=1)


def test_split_rejects_negative_validation():
    with pytest.raises(ValueError):
        split_units(list_units({"a": 5}), val_units=-1, seed=1)


def test_parity_partitions_training_units():
    train = list_units({"a": 9})
    even, odd = select_parity(train, 0), select_parity(train, 1)
    assert sorted(even + odd) == train
    assert not set(even) & set(odd)
    assert select_parity(train, None) == train


def test_parity_rejects_other_values():
    with pytest.raises(ValueError):
        select_parity(list_units({"a": 2}), 2)
