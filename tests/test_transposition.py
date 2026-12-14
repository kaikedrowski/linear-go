import pytest

from lineargo.solver import EXACT, LOWER, UPPER, TTEntry, TranspositionTable


def test_exact_depth_lookup_and_move_hint():
    table = TranspositionTable(max_size=10)
    table.put(("state",), TTEntry(4, 3, EXACT, 2))
    assert table.get(("state",), 4).score == 3
    assert table.get(("state",), 3) is None
    assert table.get_move_hint(("state",)) == 2


def test_lower_and_upper_bounds_are_stored():
    table = TranspositionTable()
    table.put(("lower",), TTEntry(5, 4, LOWER, 1))
    table.put(("upper",), TTEntry(5, -2, UPPER, 0))
    assert table.get(("lower",), 5).bound == LOWER
    assert table.get(("upper",), 5).bound == UPPER


def test_exact_entry_replaces_non_exact_same_depth_entry():
    table = TranspositionTable()
    key = ("state",)
    table.put(key, TTEntry(3, 1, LOWER, 0))
    table.put(key, TTEntry(3, 2, EXACT, 1))
    assert table.get(key, 3).bound == EXACT
    assert table.get(key, 3).score == 2


def test_tighter_lower_and_upper_bounds_are_retained():
    table = TranspositionTable()
    lower_key = ("lower",)
    upper_key = ("upper",)
    table.put(lower_key, TTEntry(2, 3, LOWER, 0))
    table.put(lower_key, TTEntry(2, 5, LOWER, 1))
    table.put(upper_key, TTEntry(2, 4, UPPER, 0))
    table.put(upper_key, TTEntry(2, 2, UPPER, 1))
    assert table.get(lower_key, 2).score == 5
    assert table.get(upper_key, 2).score == 2


def test_table_is_bounded_and_evicts_without_scanning():
    table = TranspositionTable(max_size=2)
    table.put(("a",), TTEntry(1, 0, EXACT, 0))
    table.put(("b",), TTEntry(1, 0, EXACT, 0))
    table.put(("c",), TTEntry(1, 0, EXACT, 0))
    assert len(table) == 2
    assert table.get(("a",), 1) is None
    assert table.get(("c",), 1) is not None


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_table_size_rejected(size):
    with pytest.raises(ValueError):
        TranspositionTable(size)


def test_invalid_entry_bound_rejected():
    with pytest.raises(ValueError):
        TTEntry(2, 0, "invalid", 0)
