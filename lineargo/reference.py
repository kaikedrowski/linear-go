"""Deliberately simple exhaustive solver used as a small-board oracle."""

from __future__ import annotations

from .engine import Board
from .solver import INF, LOOP, SearchResult


def exhaustive_minimax(
    board: Board,
    cycle_rule: str = "prune",
) -> SearchResult:
    """Search without alpha-beta pruning or a transposition table.

    This is intentionally slow.  It is useful for verifying optimized search
    on small boards because it shares the game engine and cycle convention but
    not alpha-beta or TT logic.
    """
    if cycle_rule not in {"prune", "draw"}:
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    nodes = 0
    deepest = 0
    path_seen: set[tuple] = set()
    branching: dict[int, list[int]] = {}

    def visit(depth: int):
        nonlocal nodes, deepest
        nodes += 1
        deepest = max(deepest, depth)

        if board.game_over():
            black, white, _ = board.score()
            return black - white, None

        repeated_key = None
        if board.ko_rule == "basic":
            repeated_key = board.basic_ko_state_key()
            if repeated_key in path_seen:
                if cycle_rule == "prune":
                    return LOOP, None
                return 0, None

        moves = board.legal_move_candidates()
        stats = branching.get(depth)
        if stats is None:
            branching[depth] = [1, len(moves), len(moves)]
        else:
            stats[0] += 1
            stats[1] += len(moves)
            stats[2] = max(stats[2], len(moves))

        if repeated_key is not None:
            path_seen.add(repeated_key)

        try:
            maximizing = board.turn == "B"
            value = -INF if maximizing else INF
            best_move = None
            any_non_loop = False

            for move in moves:
                board._play_generated(move)
                try:
                    child, _ = visit(depth + 1)
                finally:
                    board.undo()

                if child is LOOP:
                    continue
                any_non_loop = True

                if maximizing and child > value:
                    value, best_move = child, move.move
                elif not maximizing and child < value:
                    value, best_move = child, move.move

            if not any_non_loop:
                return 0, None
            return value, best_move
        finally:
            if repeated_key is not None:
                path_seen.discard(repeated_key)

    score, best_move = visit(0)
    return SearchResult(
        best_move="pass" if best_move is None else best_move,
        score=int(score),
        nodes=nodes,
        max_depth_reached=deepest,
        branching=branching,
        depth_limited=False,
    )
