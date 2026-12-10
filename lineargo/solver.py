
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .engine import Board


# Board(1): 0-0 draw; playing is suicide.
#
# cycle_rule:
#   "prune" - skip moves that repeat a state; draw if no exits exist.
#   "draw"  - a repeated state immediately receives score 0.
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
# Each stored result therefore records every outside fact its search
# looked at: the states (basic) or candidate boards (psk) that were
# checked against the line above it, as a bitset `q`, plus which of those
# were on that line, `hits`. Given the same position, remaining depth and
# answers to those checks, the search below it plays out exactly the same,
# so the result is reused only when `q & line == hits` for the current
# line. This keeps results identical to _search_root.
# ---------------------------------------------------------------------------

_EXACT, _LOWER, _UPPER = 0, 1, 2

# Stored results kept per position, newest first.
_BUCKET = 8


def _ordered_moves(
    board: Board,
    bit: Callable[[tuple], int],
) -> tuple[list[int | str], int]:
    """
    Legal moves in the same order as _order_moves(board, board.legal_moves()),
    computing each candidate once. Also returns the bits of every candidate
    board checked against the psk history (0 under basic ko).
    """
    psk = board.ko_rule == "psk"
    cur = board._board
    ko = board._basic_ko_position
    history = board._history
    mid = (board.n - 1) / 2.0
    queried = 0
    scored = []

    for idx in range(board.n):
        if cur[idx] != ".":
            continue
        try:
            cand, caps = board._candidate(idx)
        except ValueError:
            continue
        if psk:
            queried |= bit(cand)
            if cand in history:
                continue
        elif ko is not None and cand == ko:
            continue
        scored.append((-caps, abs(idx - mid), idx))

    scored.sort()
    moves: list[int | str] = [idx for _, _, idx in scored]
    moves.append("pass")
    return moves, queried


class _Table:
    """Transposition table shared by the iterations of one search."""

    __slots__ = ("bits", "entries")

    def __init__(self) -> None:
        # state (basic) or board (psk) -> its own single-bit int
        self.bits: dict[tuple, int] = {}
        # position -> list of entries, newest first. An entry is
        # (value, flag, need, dl, q, hits, best_move):
        #   dl   - the result depends on the depth limit; then it is only
        #          reused at exactly `need` remaining depth.
        #   need - otherwise, the minimum remaining depth for reuse.
        self.entries: dict[tuple, list[tuple]] = {}


def _search_root_tt(
    board: Board,
    max_depth: int,
    deadline: float | None,
    first_move: int | str | None,
    cycle_rule: str,
    table: _Table,
) -> SearchResult:
    """Run one fixed-depth alpha-beta search, reusing results from `table`."""

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    psk = board.ko_rule == "psk"
    prune = cycle_rule == "prune"
    bits = table.bits
    entries = table.entries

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

    def current_score() -> int:
        black, white, _ = board.score()
        return black - white

    def search(depth: int, alpha: int, beta: int, line: int):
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

        if board.game_over():
            return current_score(), None, 0, False, -1

        if psk:
            key = (board._board, board._turn, board._pass_count)
            own = 0
            # Every line reaching this position contains this board.
            outside = line & ~bit(board._board)
        else:
            key = (
                board._board,
                board._basic_ko_position,
                board._pass_count,
                board._turn,
            )
            own = bit(key)
            if key in path_seen:
                return (LOOP if prune else 0), None, own, False, -1
            outside = line

        remaining = max_depth - depth
        if remaining <= 0:
            return current_score(), None, own, True, 0

        hint = None
        bucket = entries.get(key)
        if bucket is not None and depth > 0:
            hint = bucket[0][6]
            for value, flag, need, dl, q, hits, best in bucket:
                if (q & outside) != hits:
                    continue
                if (remaining != need) if dl else (remaining < need):
                    continue
                if (
                    flag == _EXACT
                    or (flag == _LOWER and value >= beta)
                    or (flag == _UPPER and value <= alpha)
                ):
                    return value, best, q, dl, need - 1

        moves, q = _ordered_moves(board, bit)
        q |= own

        if depth == 0:
            # Same root ordering as _search_root.
            if first_move is not None and first_move in moves:
                moves.remove(first_move)
                moves.insert(0, first_move)
        elif hint is not None and hint != moves[0] and hint in moves:
            moves.remove(hint)
            moves.insert(0, hint)

        _record_width(branching, depth, len(moves))

        child_line = line | own
        if not psk:
            path_seen.add(key)

        maximizing = board._turn == "B"
        alpha0, beta0 = alpha, beta
        value = -INF if maximizing else INF
        best: int | str | None = None
        any_non_loop = False
        dl = False
        span = 0

        try:
            for move in moves:
                board.play(move)
                try:
                    if psk:
                        child_line = line | bit(board._board)
                    child, _, cq, cdl, cspan = search(
                        depth + 1, alpha, beta, child_line
                    )
                finally:
                    board.undo()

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
                    if value > alpha:
                        alpha = value
                    if value >= beta:
                        break
                else:
                    if child < value:
                        value = child
                        best = move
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
        elif value >= beta0:
            flag = _LOWER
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

    root_line = 0
    if psk:
        for b in board._history:
            root_line |= bit(b)

    score, best_move, _, depth_limited, _ = search(0, -INF, INF, root_line)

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
    """
    Run iterative deepening with alpha-beta.

    Node counts are cumulative across all iterations, including
    the partially completed iteration that times out.

    The branching data belongs to the last fully completed iteration.

    If on_iteration is given, it is called with the result of each
    fully completed iteration (cumulative nodes, completed_depth set).
    Time spent in the callback counts against time_limit_s.

    use_tt=True (default) reuses results across positions and iterations
    through a transposition table; scores match use_tt=False, which runs
    the original search. Node counts and branching stats differ, since
    reused subtrees are not searched again.
    """

    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    if depth_cap is None:
        depth_cap = 3**board.n + 4

    if depth_cap < 1:
        raise ValueError("depth_cap must be at least 1")

    # The search recurses once per ply.
    if sys.getrecursionlimit() < depth_cap + 200:
        sys.setrecursionlimit(depth_cap + 200)

    deadline = time.monotonic() + time_limit_s

    best: SearchResult | None = None
    first_move: int | str | None = None
    table = _Table() if use_tt else None

    # Cumulative node count across every iteration.
    total_nodes = 0

    k = 1

    while k <= depth_cap:
        try:
            if table is not None:
                r = _search_root_tt(
                    board=board,
                    max_depth=k,
                    deadline=deadline,
                    first_move=first_move,
                    cycle_rule=cycle_rule,
                    table=table,
                )
            else:
                r = _search_root(
                    board=board,
                    max_depth=k,
                    deadline=deadline,
                    first_move=first_move,
                    cycle_rule=cycle_rule,
                )

        except SearchTimeout as exc:
            # Include the nodes visited during the interrupted iteration.
            total_nodes += exc.nodes

            if best is None:
                # No iteration completed, so there is no verified
                # search result to return.
                return SearchResult(
                    best_move="pass",
                    score=0,
                    nodes=total_nodes,
                    max_depth_reached=0,
                    branching={},
                    timed_out=True,
                    completed_depth=0,
                    depth_limited=True,
                )

            # Preserve the last fully completed result.
            best.nodes = total_nodes
            best.timed_out = True
            return best

        # This iteration completed successfully.
        total_nodes += r.nodes
        r.nodes = total_nodes
        r.completed_depth = k

        best = r
        first_move = r.best_move

        if on_iteration is not None:
            on_iteration(r)

        # If no nonterminal position was evaluated at the horizon,
        # the result is exact under the selected cycle convention.
        if not r.depth_limited:
            return best

        # The maximum requested depth has been reached.
        if k >= depth_cap:
            return best

        # Double the depth, but never skip the final depth cap.
        k = min(k * 2, depth_cap)

    return best
