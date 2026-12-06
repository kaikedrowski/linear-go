
from __future__ import annotations

import time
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
    branching: list[tuple[int, int]] = field(default_factory=list)
    timed_out: bool = False
    completed_depth: int = 0
    depth_limited: bool = False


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
    branching: list[tuple[int, int]] = []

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

        branching.append((depth, len(moves)))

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


def iterative_deepening(
    board: Board,
    time_limit_s: float,
    depth_cap: int | None = None,
    cycle_rule: str = "prune",
) -> SearchResult:
    """
    Run iterative deepening with alpha-beta.

    Node counts are cumulative across all iterations, including
    the partially completed iteration that times out.

    The branching data belongs to the last fully completed iteration.
    """

    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")

    if cycle_rule not in ("prune", "draw"):
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    if depth_cap is None:
        depth_cap = 3**board.n + 4

    if depth_cap < 1:
        raise ValueError("depth_cap must be at least 1")

    deadline = time.monotonic() + time_limit_s

    best: SearchResult | None = None
    first_move: int | str | None = None

    # Cumulative node count across every iteration.
    total_nodes = 0

    k = 1

    while k <= depth_cap:
        try:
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
                    branching=[],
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
