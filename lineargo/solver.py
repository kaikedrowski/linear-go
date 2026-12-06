from __future__ import annotations

import time
from dataclasses import dataclass, field

from .engine import Board

# Board(1): 0-0 draw; playing is suicide
# PSK history grows and bounds search

INF = 10 ** 9


class SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    best_move: int | str
    score: int
    nodes: int
    max_depth_reached: int
    branching: list[tuple[int, int]] = field(default_factory=list)
    timed_out: bool = False
    completed_depth: int = 0


def _order_moves(board: Board, moves: list[int | str]) -> list[int | str]:
    # move ordering heuristic: does not affect returned values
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
    cycle_rule: str = "draw",   # "draw" | "migos"
) -> SearchResult:
    nodes = 0
    deepest = 0
    branching: list[tuple[int, int]] = []
    # cycle key: board, ko ban, pass count, turn
    path_seen: dict[tuple, tuple[int, int]] = {}

    def current_score() -> int:
        black, white, _ = board.score()
        return black - white

    def cycle_key():
        if board.ko_rule != "basic":
            return None
        return (board.board, board._basic_ko_position, board._pass_count, board.turn)

    def search(depth: int, alpha: int, beta: int) -> tuple[int, int | str | None]:
        nonlocal nodes, deepest
        nodes += 1
        if deadline is not None and time.monotonic() > deadline:
            raise SearchTimeout()
        deepest = max(deepest, depth)

        if board.game_over():
            return current_score(), None
        if max_depth is not None and depth >= max_depth:
            return current_score(), None

        key = cycle_key()
        if key is not None and key in path_seen:
            b1, w1 = path_seen[key]
            b2, w2 = board.capture_counts["B"], board.capture_counts["W"]
            if cycle_rule == "draw":
                return 0, None
            # MIGOS II: balanced cycle ties; else capture diff decides
            bc, wc = b2 - b1, w2 - w1
            if bc == wc:
                return 0, None
            return 2 * (bc - wc), None

        moves = _order_moves(board, board.legal_moves())
        if depth == 0 and first_move is not None and first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)
        branching.append((depth, len(moves)))

        if key is not None:
            path_seen[key] = (board.capture_counts["B"], board.capture_counts["W"])
        try:
            if board.turn == "B":
                value = -INF
                best: int | str | None = None
                for move in moves:
                    board.play(move)
                    try:
                        child, _ = search(depth + 1, alpha, beta)
                    finally:
                        board.undo()
                    if child > value:
                        value, best = child, move
                    if value > alpha:
                        alpha = value
                    if value >= beta:
                        break
                return value, best

            value = INF
            best = None
            for move in moves:
                board.play(move)
                try:
                    child, _ = search(depth + 1, alpha, beta)
                finally:
                    board.undo()
                if child < value:
                    value, best = child, move
                if value < beta:
                    beta = value
                if value <= alpha:
                    break
            return value, best
        finally:
            if key is not None:
                path_seen.pop(key, None)

    score, best_move = search(0, -INF, INF)
    if best_move is None:
        best_move = "pass"
    return SearchResult(best_move, score, nodes, deepest, branching)


def alphabeta(board: Board, max_depth: int | None = None,
              cycle_rule: str = "draw") -> SearchResult:
    return _search_root(board, max_depth, None, None, cycle_rule=cycle_rule)


def iterative_deepening(
    board: Board,
    time_limit_s: float,
    depth_cap: int | None = None,
    cycle_rule: str = "draw",
) -> SearchResult:
    if depth_cap is None:
        # 3**n+4: upper bound on game length
        depth_cap = 3 ** board.n + 4
    deadline = time.monotonic() + time_limit_s
    best: SearchResult | None = None
    first_move: int | str | None = None

    for k in range(1, depth_cap + 1):
        try:
            r = _search_root(board, k, deadline, first_move, cycle_rule=cycle_rule)
        except SearchTimeout:
            if best is None:
                return SearchResult(
                    best_move="pass", score=0, nodes=0, max_depth_reached=0,
                    branching=[], timed_out=True, completed_depth=0,
                )
            best.timed_out = True
            return best
        r.completed_depth = k
        best = r
        first_move = r.best_move
        if k >= depth_cap:
            return best
    return best