from lineargo.engine import Board
from lineargo.solver import (
    _search_root,
    _search_root_tt,
    _Table,
    _CyclicGraph,
    _CyclicNode,
    _cyclic_exact_values,
    _build_basic_graph,
    _complete_state_key,
    alphabeta,
    iterative_deepening,
    solve,
)


def test_basic_ko_n1_through_n6():
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4), (5, 0), (6, 0)]:
        r = alphabeta(Board(n, "basic"), max_depth=None)
        assert r.score == v, f"n={n} basic ko gave {r.score}, expected {v}"


def test_prune_n1_through_n4():
    # Compatibility name; basic ko now always uses exact cyclic minimax.
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4)]:
        r = alphabeta(Board(n, "basic"), max_depth=None, cycle_rule="prune")
        assert r.score == v


def test_psk_n1_through_n6():
    # published values: Weninger-Hayward, MIGOS II
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4), (5, 0), (6, 1)]:
        r = iterative_deepening(Board(n, "psk"), time_limit_s=30)
        assert r.score == v, f"n={n} psk gave {r.score}, expected {v}"


def test_draw_n1_through_n6():
    # Compatibility name; draw-on-repeat is not a cutoff in the basic-ko solver.
    for n, v in [(1, 0), (2, 0), (3, 3), (4, 4), (5, 0), (6, 0)]:
        r = iterative_deepening(Board(n, "basic"), time_limit_s=20, cycle_rule="draw")
        assert r.score == v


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


def test_solve_exact_values():
    # n<=4 match the original exhaustive search; psk n=5,6 are published.
    # basic-ko n=5,6 were found by this solver (not independently checked).
    cases = [
        ("psk", "prune", [0, 0, 3, 4, 0, 1]),
        ("basic", "draw", [0, 0, 3, 4, 0, 0]),
        ("basic", "prune", [0, 0, 3, 4, 0, 0]),
    ]
    for rule, cycle_rule, values in cases:
        for n, v in enumerate(values, start=1):
            # A wrong guess costs extra searches; keep n=6 to the right one.
            for guess in (0, v) if n <= 5 else (v,):
                # Doubling depth from 4, from the default 64, and full depth.
                for start_depth in (4, 64, 10**6):
                    r = solve(Board(n, rule), time_limit_s=60, guess=guess,
                              cycle_rule=cycle_rule, start_depth=start_depth)
                    assert r.score == v, (
                        f"n={n} {rule}/{cycle_rule} guess {guess} "
                        f"start {start_depth}: {r}"
                    )


def test_immediate_basic_ko_recapture_is_illegal():
    board = Board(3, "basic")
    board._board = ("B", ".", ".")
    board._turn = "W"
    board._basic_ko_position = (".", "W", ".")
    with __import__("pytest").raises(ValueError, match="ko"):
        board.play(1)


def test_concrete_cycle_is_deduplicated_and_keeps_edge():
    board = Board(5, "basic")
    board._board = (".", "W", ".", ".", "W")
    board._turn = "B"
    board._basic_ko_position = (".", "W", "B", "B", ".")
    board._pass_count = 0

    root = _complete_state_key(board)
    graph, _ = _build_basic_graph(board)
    assert len(graph.nodes) > 0

    key = root
    for move in (3, 2, 0, 1, 2, 4):
        node = graph.nodes[key]
        assert move in node.successors
        key = node.successors[move]

    assert key == root
    assert graph.nodes[root].successors


def test_infinite_cycle_value_is_zero():
    root = (('.',), 'B', None, 0)
    graph = _CyclicGraph({
        root: _CyclicNode(root, {"pass": root}, False, None),
    })
    values = _cyclic_exact_values(graph)
    assert values[root] == 0


def test_black_chooses_cycle_or_terminal_by_payoff():
    cycle = (('.',), 'B', None, 0)
    finite_good = (('B',), 'W', None, 2)
    finite_bad = (('W',), 'W', None, 2)

    good = _CyclicGraph({
        cycle: _CyclicNode(cycle, {'pass': cycle}, False, None),
        finite_good: _CyclicNode(finite_good, {}, True, 1),
    })
    good.nodes[cycle].successors = {'pass': cycle, 0: finite_good}
    assert _cyclic_exact_values(good)[cycle] == 1

    bad = _CyclicGraph({
        cycle: _CyclicNode(cycle, {'pass': cycle}, False, None),
        finite_bad: _CyclicNode(finite_bad, {}, True, -1),
    })
    bad.nodes[cycle].successors = {'pass': cycle, 0: finite_bad}
    assert _cyclic_exact_values(bad)[cycle] == 0


def test_white_chooses_cycle_or_terminal_by_payoff():
    root = (('.',), 'W', None, 0)
    cycle = (('.',), 'B', None, 0)
    finite_good = (('W',), 'B', None, 2)

    graph = _CyclicGraph({
        root: _CyclicNode(root, {'pass': cycle, 0: finite_good}, False, None),
        cycle: _CyclicNode(cycle, {'pass': cycle}, False, None),
        finite_good: _CyclicNode(finite_good, {}, True, 1),
    })
    values = _cyclic_exact_values(graph)
    assert values[root] == 0


def test_cyclic_values_and_tt_reuse_are_move_order_independent():
    board = Board(5, "basic")
    table1 = _Table()
    table2 = _Table()
    r1 = _search_root_tt(board, 1, None, None, "prune", table1)
    r2 = _search_root_tt(board, 1, None, None, "draw", table2)
    r1_again = _search_root_tt(board, 1, None, None, "prune", table1)
    assert r1.score == r2.score == r1_again.score


def test_solver_timeout_does_not_report_exact_basic_result():
    r = iterative_deepening(Board(6, "basic"), time_limit_s=1e-9)
    assert r.timed_out or not r.depth_limited