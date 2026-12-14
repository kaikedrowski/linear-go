import pytest

from lineargo.engine import Board
from lineargo.reference import exhaustive_minimax
from lineargo.solver import alphabeta, iterative_deepening


@pytest.mark.parametrize("n, expected", [(1, 0), (2, 0), (3, 3), (4, 4)])
def test_basic_prune_published_small_values(n, expected):
    result = alphabeta(Board(n, "basic"), cycle_rule="prune")
    assert result.exact
    assert result.score == expected


@pytest.mark.parametrize("n, expected", [(1, 0), (2, 0), (3, 3), (4, 4)])
def test_psk_small_values(n, expected):
    result = alphabeta(Board(n, "psk"))
    assert result.exact
    assert result.score == expected


@pytest.mark.parametrize("rule", ["basic", "psk"])
@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("cycle_rule", ["prune", "draw"])
def test_alpha_beta_matches_exhaustive_reference(rule, n, cycle_rule):
    result = alphabeta(Board(n, rule), cycle_rule=cycle_rule)
    reference = exhaustive_minimax(Board(n, rule), cycle_rule=cycle_rule)
    assert result.exact
    assert reference.exact
    assert result.score == reference.score


def test_tt_and_no_tt_match_small_configurations():
    for rule in ("basic", "psk"):
        for cycle_rule in ("prune", "draw"):
            for n in range(1, 5):
                with_tt = alphabeta(
                    Board(n, rule), cycle_rule=cycle_rule, use_tt=True
                )
                without_tt = alphabeta(
                    Board(n, rule), cycle_rule=cycle_rule, use_tt=False
                )
                assert with_tt.exact and without_tt.exact
                assert with_tt.score == without_tt.score


def test_depth_limited_result_is_not_exact():
    result = alphabeta(Board(4, "basic"), max_depth=1)
    assert result.depth_limited
    assert not result.exact


def test_iterative_deepening_reaches_cap_without_skipping_it():
    result = iterative_deepening(
        Board(3, "psk"), time_limit_s=5, depth_cap=3
    )
    assert result.completed_depth == 3 or result.exact


def test_timeout_preserves_board_and_reports_timeout():
    board = Board(4, "psk")
    before = board.snapshot_state()
    result = iterative_deepening(
        board, time_limit_s=1e-9, depth_cap=50
    )
    assert result.timed_out
    assert board.snapshot_state() == before


def test_completed_search_restores_board():
    board = Board(4, "basic")
    before = board.snapshot_state()
    alphabeta(board, cycle_rule="prune")
    assert board.snapshot_state() == before


def test_timeout_first_iteration_is_not_claimed_exact():
    result = iterative_deepening(
        Board(5, "psk"), time_limit_s=1e-9, depth_cap=20
    )
    assert result.timed_out
    assert result.depth_limited
    assert not result.exact


def test_tt_statistics_are_nonnegative_and_size_is_bounded():
    result = alphabeta(Board(4, "psk"), use_tt=True, tt_max_size=50)
    assert result.tt_hits >= 0
    assert result.tt_stores >= 0
    assert result.tt_cutoffs >= 0
    assert result.tt_size <= 50
