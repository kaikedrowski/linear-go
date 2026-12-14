from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .engine import Board


# Board(1): 0-0 draw; playing is suicide.
#
# Solver convention:
#   Any infinite play that never reaches the two-pass terminal receives 0.
#   This convention applies only to solver-level cyclic minimax.  It does not
#   prohibit longer repetitions and is not a basic-ko move restriction.
#
# cycle_rule is retained as an API compatibility argument.  Basic ko always
# uses exact finite-graph fixed-point minimax; legacy prune/draw cutoffs are
# not applied because they change the game and are depth-dependent.
#
# The default depth cap is a practical search limit, not a proven
# upper bound on game length under basic ko.

INF = 10**9
LOOP = object()


class SearchTimeout(Exception):
    """Raised when the search exceeds its time limit."""

    def __init__(self, nodes: int):
        super().__init__("Search deadline exceeded")
        self.nodes = nodes


@dataclass
class SearchResult:
    best_move: int | str
    score: int
    nodes: int
    max_depth_reached: int
    # depth -> [positions expanded, total legal moves, max legal moves].
    # Running totals, so memory stays flat however many nodes are searched.
    branching: dict[int, list[int]] = field(default_factory=dict)
    timed_out: bool = False
    completed_depth: int = 0
    depth_limited: bool = False


def _record_width(stats: dict[int, list[int]], depth: int, width: int) -> None:
    s = stats.get(depth)
    if s is None:
        stats[depth] = [1, width, width]
    else:
        s[0] += 1
        s[1] += width
        if width > s[2]:
            s[2] = width


def _order_moves(
    board: Board,
    moves: list[int | str],
) -> list[int | str]:
    """Order moves for alpha-beta efficiency."""

    mid = (board.n - 1) / 2.0

    def key(m: int | str):
        if m == "pass":
            return (1, 0, 0.0)

        try:
            _, caps = board._candidate(m)
        except ValueError:
            caps = 0

        return (0, -caps, abs(m - mid))

    return sorted(moves, key=key)


StateKey = tuple[tuple[str, ...], str, tuple[str, ...] | None, int]


@dataclass
class _CyclicNode:
    key: StateKey
    successors: dict[int | str, StateKey] = field(default_factory=dict)
    terminal: bool = False
    score: int | None = None


@dataclass
class _CyclicGraph:
    nodes: dict[StateKey, _CyclicNode] = field(default_factory=dict)


def _complete_state_key(board: Board) -> StateKey:
    return (
        board.board,
        board.turn,
        board._basic_ko_position,
        board._pass_count,
    )


def _build_basic_graph(
    board: Board,
    deadline: float | None = None,
) -> tuple[_CyclicGraph, int]:
    if board.ko_rule != "basic":
        raise ValueError("cyclic graph expansion requires basic ko")

    graph = _CyclicGraph()
    scratch = Board(board.n, "basic")
    queued = deque()
    root = _complete_state_key(board)
    queued.append(root)
    nodes_expanded = 0

    def load(key: StateKey) -> None:
        position, turn, ko, passes = key
        scratch._board = position
        scratch._turn = turn
        scratch._basic_ko_position = ko
        scratch._pass_count = passes
        scratch._game_over = passes >= 2
        scratch._resigned_by = None
        scratch._history = ()
        scratch._last_move = None
        scratch._caps = {"B": 0, "W": 0}
        scratch._undo_stack = []
        scratch._move_count = 0

    while queued:
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(nodes_expanded)

        key = queued.popleft()
        if key in graph.nodes:
            continue

        load(key)
        nodes_expanded += 1
        terminal = key[3] >= 2 or scratch.game_over()
        if terminal:
            black, white, _ = scratch.score()
            graph.nodes[key] = _CyclicNode(key, {}, True, black - white)
            continue

        node = _CyclicNode(key=key)
        graph.nodes[key] = node

        for move in _order_moves(scratch, scratch.legal_moves()):
            load(key)
            scratch.play(move)
            child_key = _complete_state_key(scratch)
            node.successors[move] = child_key
            scratch.undo()
            if child_key not in graph.nodes:
                queued.append(child_key)

    return graph, nodes_expanded


def _threshold_winners(graph: _CyclicGraph, threshold: int) -> set[StateKey]:
    if threshold > 0:
        winning = {
            key for key, node in graph.nodes.items()
            if node.terminal and node.score is not None and node.score >= threshold
        }
        changed = True
        while changed:
            changed = False
            for key, node in graph.nodes.items():
                if key in winning or node.terminal:
                    continue
                if node.key[1] == "B":
                    keeps = any(child in winning for child in node.successors.values())
                else:
                    keeps = bool(node.successors) and all(
                        child in winning for child in node.successors.values()
                    )
                if keeps:
                    winning.add(key)
                    changed = True
    else:
        winning = set(graph.nodes)
        changed = True
        while changed:
            changed = False
            for key, node in graph.nodes.items():
                if key not in winning:
                    continue
                if node.terminal:
                    keeps = node.score is not None and node.score >= threshold
                elif node.key[1] == "B":
                    keeps = any(child in winning for child in node.successors.values())
                else:
                    keeps = bool(node.successors) and all(
                        child in winning for child in node.successors.values()
                    )
                if not keeps:
                    winning.remove(key)
                    changed = True
    return winning


def _cyclic_exact_values(graph: _CyclicGraph) -> dict[StateKey, int]:
    if not graph.nodes:
        return {}
    n = len(next(iter(graph.nodes))[0])
    values: dict[StateKey, int] = {}
    for key in graph.nodes:
        lo = -n - 1
        hi = n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if key in _threshold_winners(graph, mid):
                lo = mid
            else:
                hi = mid - 1
        values[key] = lo
    return values


def _cyclic_best_move(graph: _CyclicGraph, root: StateKey,
                      values: dict[StateKey, int]) -> int | str:
    node = graph.nodes[root]
    if node.terminal:
        return "pass"
    value = values[root]
    if node.key[1] == "B":
        candidates = [
            (move, child) for move, child in node.successors.items()
            if values[child] >= value
        ]
    else:
        candidates = [
            (move, child) for move, child in node.successors.items()
            if values[child] <= value
        ]
    return candidates[0][0] if candidates else "pass"


def _search_root(
    board: Board,
    max_depth: int | None,
    deadline: float | None,
    first_move: int | str | None,
    cycle_rule: str = "prune",
) -> SearchResult:
    """Run one fixed-depth alpha-beta search."""

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    if board.ko_rule == "basic":
        graph, nodes = _build_basic_graph(board, deadline)
        values = _cyclic_exact_values(graph)
        root = _complete_state_key(board)
        return SearchResult(
            best_move=_cyclic_best_move(graph, root, values),
            score=values[root],
            nodes=nodes,
            max_depth_reached=0,
            completed_depth=max_depth if max_depth is not None else 0,
            depth_limited=False,
        )

    psk = board.ko_rule == "psk"

    nodes = 0
    deepest = 0
    depth_limited = False
    branching: dict[int, list[int]] = {}

    # States currently on the recursion path.
    # Only needed for basic ko because PSK already prohibits repetitions.
    path_seen: set[tuple] = set()

    def current_score() -> int:
        black, white, _ = board.score()
        return black - white

    def cycle_key():
        if board.ko_rule != "basic":
            return None

        return (
            board.board,
            board._basic_ko_position,
            board._pass_count,
            board.turn,
        )

    def search(depth: int, alpha: int, beta: int):
        nonlocal nodes, deepest, depth_limited

        # Check the deadline before counting this node as visited.
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(nodes)

        nodes += 1
        deepest = max(deepest, depth)

        # Terminal positions must be evaluated before cycle/horizon checks.
        if board.game_over():
            return current_score(), None

        # Check repetitions before the depth limit.
        key = cycle_key()

        if key is not None and key in path_seen:
            if cycle_rule == "prune":
                return LOOP, None

            return 0, None

        # A nonterminal position evaluated at the horizon means
        # this search did not establish an exact result.
        if max_depth is not None and depth >= max_depth:
            depth_limited = True
            return current_score(), None

        moves = _order_moves(board, board.legal_moves())

        # Try the previous iteration's best move first.
        if depth == 0 and first_move is not None and first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)

        _record_width(branching, depth, len(moves))

        if key is not None:
            path_seen.add(key)

        try:
            if board.turn == "B":
                value = -INF
                best: int | str | None = None
                any_non_loop = False

                for move in moves:
                    board.play(move)

                    try:
                        child, _ = search(depth + 1, alpha, beta)
                    finally:
                        board.undo()

                    # Ignore children that repeat a state under "prune".
                    if child is LOOP:
                        continue

                    any_non_loop = True

                    if child > value:
                        value = child
                        best = move

                    alpha = max(alpha, value)

                    if value >= beta:
                        break

                # Every available move repeated a state.
                if not any_non_loop:
                    return 0, None

                return value, best

            else:
                value = INF
                best = None
                any_non_loop = False

                for move in moves:
                    board.play(move)

                    try:
                        child, _ = search(depth + 1, alpha, beta)
                    finally:
                        board.undo()

                    if child is LOOP:
                        continue

                    any_non_loop = True

                    if child < value:
                        value = child
                        best = move

                    beta = min(beta, value)

                    if value <= alpha:
                        break

                if not any_non_loop:
                    return 0, None

                return value, best

        finally:
            if key is not None:
                path_seen.discard(key)

    score, best_move = search(0, -INF, INF)

    if best_move is None:
        best_move = "pass"

    return SearchResult(
        best_move=best_move,
        score=score,
        nodes=nodes,
        max_depth_reached=deepest,
        branching=branching,
        depth_limited=depth_limited,
    )


def alphabeta(
    board: Board,
    max_depth: int | None = None,
    cycle_rule: str = "prune",
) -> SearchResult:
    """Run alpha-beta without a time limit."""

    return _search_root(
        board,
        max_depth,
        None,
        None,
        cycle_rule=cycle_rule,
    )


# ---------------------------------------------------------------------------
# Search with a transposition table.
#
# The cycle rules make a position's value depend on how it was reached:
# basic ko checks repeats against the states on the current line, and psk
# bans every board already played. So a stored result cannot simply be
# looked up by position.
#
# Each stored result therefore records the outside facts it depends on:
# the states (basic) or candidate boards (psk) that were checked against
# the line above it, as a bitset `q`, plus which of those were on that
# line, `hits`. Given the same position, remaining depth and answers to
# those checks, the result still holds, so it is reused only when
# `q & line == hits` for the current line. This keeps results identical
# to _search_root.
#
# A cutoff result (max node >= beta, min node <= alpha) follows from the
# move that caused the cutoff alone, so it records only that move's
# dependencies. Smaller `q` sets match more lines and get reused more.
# ---------------------------------------------------------------------------

_EXACT, _LOWER, _UPPER = 0, 1, 2

# Stored results kept per position, most recently used first. Fewer than
# about 32 makes the search much slower.
_BUCKET = 64


class _Table:
    """Transposition table shared by the iterations of one search."""

    __slots__ = ("bits", "entries", "gen", "areas", "graphs", "exact_values")

    def __init__(self) -> None:
        # state (basic) or board (PSK) -> its own single-bit int
        self.bits: dict[tuple, int] = {}
        # position -> list of entries, newest first.
        self.entries: dict[tuple, list[tuple]] = {}
        # (position, turn) -> (candidate placements, their bits).
        self.gen: dict[tuple, tuple] = {}
        # position -> area score difference.
        self.areas: dict[tuple, int] = {}
        # Complete basic-ko state -> deduplicated graph cache.
        self.graphs: dict[tuple, _CyclicGraph] = {}
        # Root/basic-ko state -> completed exact minimax values.
        self.exact_values: dict[tuple, dict[StateKey, int]] = {}


def _search_root_tt(
    board: Board,
    max_depth: int,
    deadline: float | None,
    first_move: int | str | None,
    cycle_rule: str,
    table: _Table,
    alpha: int = -INF,
    beta: int = INF,
) -> SearchResult:
    if board.ko_rule == "basic":
        graph, nodes = _build_basic_graph(board, deadline)
        values = _cyclic_exact_values(graph)
        root = _complete_state_key(board)
        return SearchResult(
            best_move=_cyclic_best_move(graph, root, values),
            score=values[root], nodes=nodes, max_depth_reached=0,
            completed_depth=max_depth, depth_limited=False,
        )
    return _search_root_tt_legacy(
        board, max_depth, deadline, first_move, cycle_rule,
        table, alpha, beta,
    )


def _search_root_tt_legacy(
    board: Board,
    max_depth: int,
    deadline: float | None,
    first_move: int | str | None,
    cycle_rule: str,
    table: _Table,
    alpha: int = -INF,
    beta: int = INF,
) -> SearchResult:
    """
    Run one fixed-depth alpha-beta search, reusing results from `table`.

    With a narrow window (alpha, beta) the score is a bound, as in any
    fail-soft alpha-beta: <= alpha means the value is at most the score,
    >= beta means it is at least the score.

    The game state is tracked here rather than through board.play/undo:
    a state is (position, turn, basic-ko position, consecutive passes),
    as in Board, and each position's candidate moves come from
    Board._candidate once, then are cached in the table.
    """

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    psk = board.ko_rule == "psk"
    prune = cycle_rule == "prune"
    n = board.n
    mid = (n - 1) / 2.0
    bits = table.bits
    entries = table.entries
    gen = table.gen
    areas = table.areas
    scratch = Board(n, board.ko_rule)

    nodes = 0
    deepest = 0
    branching: dict[int, list[int]] = {}

    # basic ko: states on the current line (as in _search_root).
    path_seen: set[tuple] = set()

    def bit(key: tuple) -> int:
        b = bits.get(key)
        if b is None:
            b = bits[key] = 1 << len(bits)
        return b

    def candidates(cur: tuple, turn: str):
        """Non-suicide placements in _order_moves order: [(index, board, bit)]."""
        g = gen.get((cur, turn))
        if g is None:
            scratch._board = cur
            scratch._turn = turn
            scored = []
            for idx in range(n):
                if cur[idx] != ".":
                    continue
                try:
                    cand, caps = scratch._candidate(idx)
                except ValueError:
                    continue
                scored.append((-caps, abs(idx - mid), idx, cand))
            scored.sort()
            lst = [(idx, cand, bit(cand) if psk else 0) for _, _, idx, cand in scored]
            queried = 0
            for _, _, b in lst:
                queried |= b
            g = gen[(cur, turn)] = (lst, queried)
        return g

    def area(cur: tuple) -> int:
        s = areas.get(cur)
        if s is None:
            scratch._board = cur
            black, white, _ = scratch.score()
            s = areas[cur] = black - white
        return s

    def search(depth, alpha, beta, line, cur, turn, ko, passes):
        """
        Returns (value, best_move, q, dl, span). `line` is the bitset of
        states above this node (basic) or of the boards played (psk);
        span is how far below this node the depth limit was checked.
        """
        nonlocal nodes, deepest

        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(nodes)

        nodes += 1
        if depth > deepest:
            deepest = depth

        # Two consecutive passes end the game.
        if passes >= 2:
            return area(cur), None, 0, False, -1

        if psk:
            key = (cur, turn, passes)
            own = 0
            # Every line reaching this position contains this board.
            outside = line & ~bit(cur)
        else:
            key = (cur, ko, passes, turn)
            own = bit(key)
            if key in path_seen:
                return (LOOP if prune else 0), None, own, False, -1
            outside = line

        remaining = max_depth - depth
        if remaining <= 0:
            return area(cur), None, own, True, 0

        hint = None
        bucket = entries.get(key)
        if bucket is not None and depth > 0:
            hint = bucket[0][6]
            for i, entry in enumerate(bucket):
                value, flag, need, dl, q, hits, best = entry
                if (q & outside) != hits:
                    continue
                if (remaining != need) if dl else (remaining < need):
                    continue
                if (
                    flag == _EXACT
                    or (flag == _LOWER and value >= beta)
                    or (flag == _UPPER and value <= alpha)
                ):
                    if i:
                        # Keep recently useful results at the front.
                        del bucket[i]
                        bucket.insert(0, entry)
                    return value, best, q, dl, need - 1

        cands, q = candidates(cur, turn)
        if psk:
            # A placement is illegal if its board was already played.
            moves = [c for c in cands if not (line & c[2])]
        elif ko is not None:
            moves = [c for c in cands if c[1] != ko]
        else:
            moves = list(cands)
        moves.append(("pass", cur, 0))
        q |= own

        front = first_move if depth == 0 else hint
        if front is not None and moves[0][0] != front:
            for j, c in enumerate(moves):
                if c[0] == front:
                    del moves[j]
                    moves.insert(0, c)
                    break

        _record_width(branching, depth, len(moves))

        child_line = line | own
        if not psk:
            path_seen.add(key)

        next_turn = "W" if turn == "B" else "B"
        maximizing = turn == "B"
        alpha0, beta0 = alpha, beta
        value = -INF if maximizing else INF
        best: int | str | None = None
        any_non_loop = False
        dl = False
        span = 0
        # Dependencies of the best move alone, for a cutoff result.
        best_q = 0
        best_dl = False
        best_span = 0

        try:
            for move, cand, cbit in moves:
                if psk:
                    child_line = line | cbit
                if move == "pass":
                    child, _, cq, cdl, cspan = search(
                        depth + 1, alpha, beta, child_line,
                        cur, next_turn, None, passes + 1,
                    )
                else:
                    child, _, cq, cdl, cspan = search(
                        depth + 1, alpha, beta, child_line,
                        cand, next_turn, cur, 0,
                    )

                q |= cq
                if cdl:
                    dl = True
                elif cspan + 1 > span:
                    span = cspan + 1

                # Ignore children that repeat a state under "prune".
                if child is LOOP:
                    continue

                any_non_loop = True

                if maximizing:
                    if child > value:
                        value = child
                        best = move
                        best_q, best_dl, best_span = cq | cbit, cdl, cspan + 1
                    if value > alpha:
                        alpha = value
                    if value >= beta:
                        break
                else:
                    if child < value:
                        value = child
                        best = move
                        best_q, best_dl, best_span = cq | cbit, cdl, cspan + 1
                    if value < beta:
                        beta = value
                    if value <= alpha:
                        break

        finally:
            if not psk:
                path_seen.discard(key)

        if not any_non_loop:
            # Every available move repeated a state.
            value, best, flag = 0, None, _EXACT
        elif value <= alpha0:
            flag = _UPPER
            if not maximizing:
                q, dl, span = own | best_q, best_dl, best_span
        elif value >= beta0:
            flag = _LOWER
            if maximizing:
                q, dl, span = own | best_q, best_dl, best_span
        else:
            flag = _EXACT

        entry = (value, flag, remaining if dl else span + 1, dl, q, q & outside, best)
        bucket = entries.get(key)
        if bucket is None:
            entries[key] = [entry]
        else:
            bucket.insert(0, entry)
            del bucket[_BUCKET:]

        return value, best, q, dl, span

    if board.game_over():
        black, white, _ = board.score()
        return SearchResult(
            best_move="pass", score=black - white, nodes=1,
            max_depth_reached=0, branching={}, depth_limited=False,
        )

    root_line = 0
    if psk:
        for b in board._history:
            root_line |= bit(b)

    score, best_move, _, depth_limited, _ = search(
        0, alpha, beta, root_line,
        board._board, board._turn, board._basic_ko_position, board._pass_count,
    )

    if best_move is None:
        best_move = "pass"

    return SearchResult(
        best_move=best_move,
        score=score,
        nodes=nodes,
        max_depth_reached=deepest,
        branching=branching,
        depth_limited=depth_limited,
    )


def iterative_deepening(
    board: Board,
    time_limit_s: float,
    depth_cap: int | None = None,
    cycle_rule: str = "prune",
    on_iteration: Callable[[SearchResult], None] | None = None,
    use_tt: bool = True,
) -> SearchResult:
    """Run iterative deepening, or exact cyclic minimax for basic ko."""

    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")

    if board.ko_rule == "basic":
        deadline = time.monotonic() + time_limit_s
        table = _Table()
        root = _complete_state_key(board)
        try:
            graph, nodes = _build_basic_graph(board, deadline)
        except SearchTimeout as exc:
            return SearchResult(
                best_move="pass", score=0, nodes=exc.nodes,
                max_depth_reached=0, timed_out=True,
                completed_depth=0, depth_limited=True,
            )
        values = _cyclic_exact_values(graph)
        table.graphs[root] = graph
        table.exact_values[root] = values
        r = SearchResult(
            best_move=_cyclic_best_move(graph, root, values),
            score=values[root], nodes=nodes, max_depth_reached=0,
            completed_depth=1, depth_limited=False,
        )
        if on_iteration is not None:
            on_iteration(r)
        return r

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    if depth_cap is None:
        depth_cap = 3**board.n + 4
    if depth_cap < 1:
        raise ValueError("depth_cap must be at least 1")
    if sys.getrecursionlimit() < depth_cap + 200:
        sys.setrecursionlimit(depth_cap + 200)

    deadline = time.monotonic() + time_limit_s
    best: SearchResult | None = None
    first_move: int | str | None = None
    table = _Table() if use_tt else None
    total_nodes = 0
    k = 1

    while k <= depth_cap:
        try:
            if table is not None:
                r = _search_root_tt(
                    board=board, max_depth=k, deadline=deadline,
                    first_move=first_move, cycle_rule=cycle_rule,
                    table=table,
                )
            else:
                r = _search_root(
                    board=board, max_depth=k, deadline=deadline,
                    first_move=first_move, cycle_rule=cycle_rule,
                )
        except SearchTimeout as exc:
            total_nodes += exc.nodes
            if best is None:
                return SearchResult(
                    best_move="pass", score=0, nodes=total_nodes,
                    max_depth_reached=0, timed_out=True,
                    completed_depth=0, depth_limited=True,
                )
            best.nodes = total_nodes
            best.timed_out = True
            return best

        total_nodes += r.nodes
        r.nodes = total_nodes
        r.completed_depth = k
        best = r
        first_move = r.best_move
        if on_iteration is not None:
            on_iteration(r)
        if not r.depth_limited:
            return best
        if k >= depth_cap:
            return best
        k = min(k * 2, depth_cap)

    return best


@dataclass
class SolveResult:
    # The exact value, or None if it was not proven.
    score: int | None
    # Proven bounds: lower <= value <= upper.
    lower: int
    upper: int
    # A move that achieves at least `lower` (None if lower was never raised).
    best_move: int | str | None
    nodes: int
    searches: int
    # The depth limit of the latest search.
    depth: int = 0
    timed_out: bool = False
    # The search reached depth_cap and still depended on it, so the
    # bounds could not be closed.
    depth_capped: bool = False


def solve(
    board: Board,
    time_limit_s: float,
    guess: int = 0,
    cycle_rule: str = "prune",
    depth_cap: int | None = None,
    start_depth: int = 64,
    on_search: Callable[[SolveResult], None] | None = None,
) -> SolveResult:
    """Find an exact basic-ko cyclic value or a bounded PSK depth result."""

    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")

    deadline = time.monotonic() + time_limit_s

    if board.ko_rule == "basic":
        table = _Table()
        root = _complete_state_key(board)
        try:
            graph, nodes = _build_basic_graph(board, deadline)
        except SearchTimeout as exc:
            return SolveResult(
                score=None, lower=-board.n, upper=board.n,
                best_move=None, nodes=exc.nodes, searches=0,
                timed_out=True, depth_capped=False,
            )
        values = _cyclic_exact_values(graph)
        table.graphs[root] = graph
        table.exact_values[root] = values
        value = values[root]
        exact = SolveResult(
            score=value, lower=value, upper=value,
            best_move=_cyclic_best_move(graph, root, values),
            nodes=nodes, searches=1, depth=0,
            timed_out=False, depth_capped=False,
        )
        if on_search is not None:
            on_search(exact)
        return exact

    if depth_cap is None:
        depth_cap = 3**board.n + 4
    if sys.getrecursionlimit() < depth_cap + 200:
        sys.setrecursionlimit(depth_cap + 200)

    table = _Table()
    n = board.n
    result = SolveResult(
        score=None, lower=-n, upper=n, best_move=None, nodes=0, searches=0
    )
    g = min(max(guess, -n), n)
    k = max(1, min(start_depth, depth_cap))

    while True:
        lo_k, hi_k = -n, n
        while lo_k < hi_k:
            beta = g + 1 if g == lo_k else g
            result.depth = k
            try:
                r = _search_root_tt(
                    board, k, deadline, None, cycle_rule, table,
                    alpha=beta - 1, beta=beta,
                )
            except SearchTimeout as exc:
                result.nodes += exc.nodes
                result.timed_out = True
                return result

            result.nodes += r.nodes
            result.searches += 1
            g = r.score
            if g < beta:
                hi_k = min(hi_k, g)
                if not r.depth_limited:
                    result.upper = min(result.upper, g)
            else:
                lo_k = max(lo_k, g)
                if not r.depth_limited:
                    result.lower = max(result.lower, g)
                    result.best_move = r.best_move

            if lo_k > hi_k or result.lower > result.upper:
                raise RuntimeError("inconsistent bounds")
            if result.lower == result.upper:
                result.score = result.lower
            if on_search is not None:
                on_search(result)
            if result.score is not None:
                return result

        if k >= depth_cap:
            result.depth_capped = True
            return result
        k = min(2 * k, depth_cap)
