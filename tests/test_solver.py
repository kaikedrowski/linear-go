from lineargo.engine import Board
from lineargo.solver import (
    _search_root,
    _search_root_tt,
    _Table,
    alphabeta,
    iterative_deepening,
)


def test_prune_n1_through_n4():
    # all rules agree at n<=4; prune included
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4)]:
        r = alphabeta(Board(n, "basic"), max_depth=None, cycle_rule="prune")
        assert r.score == v, f"n={n} prune gave {r.score}, expected {v}"


def test_psk_n1_through_n6():
    # published values: Weninger-Hayward, MIGOS II
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4), (5, 0), (6, 1)]:
        r = iterative_deepening(Board(n, "psk"), time_limit_s=30)
        assert r.score == v, f"n={n} psk gave {r.score}, expected {v}"


def test_draw_n1_through_n5():
    # basic ko + draw-on-repeat matches MIGOS II for n<=5
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4), (5, 0)]:
        r = iterative_deepening(Board(n, "basic"), time_limit_s=20, cycle_rule="draw")
        assert r.score == v, f"n={n} draw gave {r.score}, expected {v}"


def test_tt_matches_original_search():
    # The transposition table must not change any score or best move,
    # including when its entries are reused across iterations.
    for rule, cycle_rule in [("basic", "prune"), ("basic", "draw"), ("psk", "prune")]:
        for n in range(1, 6):
            table = _Table()
            first = None
            for k in (1, 2, 4, 8, 16):
                ref = _search_root(Board(n, rule), k, None, first, cycle_rule)
                new = _search_root_tt(Board(n, rule), k, None, first, cycle_rule, table)
                assert (new.score, new.best_move) == (ref.score, ref.best_move), (
                    f"n={n} {rule}/{cycle_rule} depth {k}"
                )
                first = ref.best_move