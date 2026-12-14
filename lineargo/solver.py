"""Search algorithms for one-dimensional Go.

There are deliberately two different basic-ko cycle conventions:

``cycle_rule="prune"``
    Path-local pruning specified by this project.  If the exact state
    (board, player to move, ko-ban position, consecutive-pass count) appears
    again on the current recursion path, that leaf returns LOOP.  Its parent
    skips that child.  If every child is skipped, the node is a draw.

``cycle_rule="draw"``
    Repeating an exact state is a draw.  For an unbounded basic-ko search, this
    is solved as a finite directed game graph.  Infinite play has value zero.
    This is a different convention from same-turn leaf pruning.

PSK is enforced by Board.  Its searches use alpha-beta and the complete set
of previously played board positions is included in TT identity.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable

from .engine import Board, MoveCandidate
from .transposition import EXACT, LOWER, UPPER, TTEntry, TranspositionTable

INF = 10**9
LOOP = object()


@dataclass
class SearchResult:
    best_move: int | str
    score: int
    nodes: int
    max_depth_reached: int
    # depth -> [expanded positions, sum of legal-move counts, max width]
    branching: dict[int, list[int]] = field(default_factory=dict)
    timed_out: bool = False
    completed_depth: int = 0
    depth_limited: bool = False
    tt_hits: int = 0
    tt_stores: int = 0
    tt_cutoffs: int = 0
    tt_size: int = 0
    method: str = "alpha-beta"
    graph_edges: int = 0

    @property
    def exact(self) -> bool:
        return not self.timed_out and not self.depth_limited

    @property
    def mean_branch(self) -> float:
        positions = sum(stats[0] for stats in self.branching.values())
        moves = sum(stats[1] for stats in self.branching.values())
        return moves / positions if positions else 0.0

    @property
    def max_branch(self) -> int:
        return max((stats[2] for stats in self.branching.values()), default=0)


@dataclass
class _Stats:
    nodes: int = 0
    deepest: int = 0
    depth_limited: bool = False
    tt_hits: int = 0
    tt_stores: int = 0
    tt_cutoffs: int = 0
    branching: dict[int, list[int]] = field(default_factory=dict)

    def record_width(self, depth: int, width: int) -> None:
        values = self.branching.get(depth)
        if values is None:
            self.branching[depth] = [1, width, width]
        else:
            values[0] += 1
            values[1] += width
            values[2] = max(values[2], width)


class SearchTimeout(Exception):
    def __init__(self, stats: _Stats | int):
        super().__init__("Search deadline exceeded")
        self.stats = stats
        self.nodes = stats.nodes if isinstance(stats, _Stats) else stats


# ---------------------------------------------------------------------------
# Shared move ordering and alpha-beta search (prune basic ko / PSK)
# ---------------------------------------------------------------------------


def _ordered_candidates(
    board: Board,
    candidates: list[MoveCandidate],
    preferred: int | str | None = None,
) -> list[MoveCandidate]:
    mid = (board.n - 1) / 2.0

    def key(candidate: MoveCandidate) -> tuple:
        move = candidate.move
        if move == preferred:
            return (-2, 0, 0.0)
        if move == "pass":
            return (1, 0, 0.0)
        assert isinstance(move, int)
        return (0, -candidate.captures, abs(move - mid))

    return sorted(candidates, key=key)


def _search_root(
    board: Board,
    max_depth: int | None,
    deadline: float | None,
    first_move: int | str | None,
    cycle_rule: str,
    tt: TranspositionTable | None,
    on_progress: Callable[[int, int, int], None] | None = None,
    progress_interval_s: float = 5.0,
) -> SearchResult:
    if cycle_rule not in {"prune", "draw"}:
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    stats = _Stats()
    path_seen: set[tuple] = set()
    last_progress = time.monotonic()

    def search(depth: int, alpha: int, beta: int):
        nonlocal last_progress
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(stats)

        stats.nodes += 1
        stats.deepest = max(stats.deepest, depth)

        if on_progress is not None:
            now = time.monotonic()
            if progress_interval_s == 0 or now - last_progress >= progress_interval_s:
                on_progress(max_depth if max_depth is not None else -1,
                            stats.nodes, stats.deepest)
                last_progress = now

        if board.game_over():
            black, white, _ = board.score()
            return black - white, None, False

        basic_key = board.basic_ko_state_key() if board.ko_rule == "basic" else None
        if basic_key is not None and basic_key in path_seen:
            if cycle_rule == "prune":
                return LOOP, None, False
            return 0, None, False

        remaining = -1 if max_depth is None else max_depth - depth
        if max_depth is not None and remaining <= 0:
            stats.depth_limited = True
            return _area_score(board), None, True

        alpha_original, beta_original = alpha, beta
        tt_key = None
        preferred = first_move if depth == 0 else None

        if tt is not None:
            # This key is intentionally history-sensitive.  Do not construct
            # it at all when TT is disabled.
            tt_key = board.search_state_key(path_seen, cycle_rule)
            hint = tt.get_move_hint(tt_key)
            if hint is not None:
                preferred = hint
            entry = tt.get(tt_key, remaining)
            if entry is not None:
                stats.tt_hits += 1
                if entry.best_move is not None:
                    preferred = entry.best_move
                if entry.bound == EXACT:
                    stats.tt_cutoffs += 1
                    return entry.score, entry.best_move, entry.depth_limited
                if entry.bound == LOWER:
                    alpha = max(alpha, entry.score)
                elif entry.bound == UPPER:
                    beta = min(beta, entry.score)
                if alpha >= beta:
                    stats.tt_cutoffs += 1
                    return entry.score, entry.best_move, entry.depth_limited

        candidates = _ordered_candidates(
            board, board.legal_move_candidates(), preferred
        )
        stats.record_width(depth, len(candidates))

        if basic_key is not None:
            path_seen.add(basic_key)

        maximizing = board.turn == "B"
        value = -INF if maximizing else INF
        best_move: int | str | None = None
        any_non_loop = False
        subtree_depth_limited = False

        try:
            for candidate in candidates:
                board._play_generated(candidate)
                try:
                    child, _, child_limited = search(depth + 1, alpha, beta)
                finally:
                    board.undo()

                if child is LOOP:
                    continue

                any_non_loop = True
                subtree_depth_limited = subtree_depth_limited or child_limited

                if maximizing:
                    if child > value:
                        value, best_move = child, candidate.move
                    alpha = max(alpha, value)
                    if value >= beta:
                        break
                else:
                    if child < value:
                        value, best_move = child, candidate.move
                    beta = min(beta, value)
                    if value <= alpha:
                        break
        finally:
            if basic_key is not None:
                path_seen.discard(basic_key)

        if not any_non_loop:
            value = 0
            best_move = None
            subtree_depth_limited = False

        if tt is not None and tt_key is not None:
            if value <= alpha_original:
                bound = UPPER
            elif value >= beta_original:
                bound = LOWER
            else:
                bound = EXACT
            if tt.put(
                tt_key,
                TTEntry(
                    depth=remaining,
                    score=int(value),
                    bound=bound,
                    best_move=best_move,
                    depth_limited=subtree_depth_limited,
                ),
            ):
                stats.tt_stores += 1

        return int(value), best_move, subtree_depth_limited

    score, best_move, depth_limited = search(0, -INF, INF)
    return SearchResult(
        best_move="pass" if best_move is None else best_move,
        score=int(score),
        nodes=stats.nodes,
        max_depth_reached=stats.deepest,
        branching=stats.branching,
        depth_limited=depth_limited,
        tt_hits=stats.tt_hits,
        tt_stores=stats.tt_stores,
        tt_cutoffs=stats.tt_cutoffs,
        tt_size=len(tt) if tt is not None else 0,
    )


def _area_score(board: Board) -> int:
    black, white, _ = board.score()
    return black - white


# ---------------------------------------------------------------------------
# Basic-ko draw convention: exact finite state-graph solution
# ---------------------------------------------------------------------------

StateKey = tuple[tuple[str, ...], str, tuple[str, ...] | None, int]


@dataclass
class _GraphNode:
    key: StateKey
    successors: list[tuple[int | str, StateKey]] = field(default_factory=list)
    terminal: bool = False
    score: int | None = None


@dataclass
class _StateGraph:
    nodes: dict[StateKey, _GraphNode] = field(default_factory=dict)
    edges: int = 0


def _state_key(board: Board) -> StateKey:
    return (
        board.board,
        board.turn,
        board.basic_ko_position,
        board.pass_count,
    )


def _load_basic_state(scratch: Board, key: StateKey) -> None:
    position, turn, ko_position, passes = key
    scratch._board = position
    scratch._turn = turn
    scratch._basic_ko_position = ko_position
    scratch._pass_count = passes
    scratch._game_over = passes >= 2
    scratch._resigned_by = None
    scratch._last_move = None
    scratch._caps = {"B": 0, "W": 0}
    scratch._move_count = 0
    scratch._undo_stack.clear()
    scratch._history.clear()
    scratch._history_counts.clear()


def _build_basic_graph(
    board: Board,
    deadline: float | None,
    on_progress: Callable[[int, int, int], None] | None,
    progress_interval_s: float,
) -> tuple[_StateGraph, int]:
    if board.ko_rule != "basic":
        raise ValueError("state-graph expansion is only for basic ko")

    graph = _StateGraph()
    scratch = Board(board.n, "basic")
    root = _state_key(board)
    queue = deque([root])
    queued = {root}
    expanded = 0
    last_progress = time.monotonic()

    while queue:
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(expanded)

        key = queue.popleft()
        queued.discard(key)
        if key in graph.nodes:
            continue

        _load_basic_state(scratch, key)
        expanded += 1
        node = _GraphNode(key=key)

        if key[3] >= 2:
            node.terminal = True
            node.score = _area_score(scratch)
            graph.nodes[key] = node
            continue

        candidates = _ordered_candidates(
            scratch, scratch.legal_move_candidates()
        )
        for candidate in candidates:
            if candidate.move == "pass":
                child_key = (
                    key[0],
                    "W" if key[1] == "B" else "B",
                    None,
                    key[3] + 1,
                )
            else:
                child_key = (
                    candidate.result_board,
                    "W" if key[1] == "B" else "B",
                    key[0],
                    0,
                )
            node.successors.append((candidate.move, child_key))
            graph.edges += 1
            if child_key not in graph.nodes and child_key not in queued:
                queue.append(child_key)
                queued.add(child_key)

        graph.nodes[key] = node

        if on_progress is not None:
            now = time.monotonic()
            if progress_interval_s == 0 or now - last_progress >= progress_interval_s:
                on_progress(0, expanded, len(queue))
                last_progress = now

    return graph, expanded


def _make_predecessors(
    graph: _StateGraph,
) -> dict[StateKey, list[StateKey]]:
    predecessors: dict[StateKey, list[StateKey]] = defaultdict(list)
    for parent_key, node in graph.nodes.items():
        for _, child_key in node.successors:
            predecessors[child_key].append(parent_key)
    return predecessors


def _threshold_winners(
    graph: _StateGraph,
    predecessors: dict[StateKey, list[StateKey]],
    threshold: int,
    deadline: float | None,
) -> set[StateKey]:
    """States from which Black can guarantee a score >= threshold.

    Infinite play is assigned score 0.  For positive thresholds, this is a
    least fixed point (Black must force a target terminal).  For non-positive
    thresholds, it is a greatest fixed point (Black may safely remain in the
    set forever because an infinite-play draw meets the threshold).
    """
    nodes = graph.nodes
    work = deque()
    operations = 0

    if threshold > 0:
        winning = {
            key for key, node in nodes.items()
            if node.terminal and node.score is not None and node.score >= threshold
        }
        remaining = {
            key: len(node.successors)
            for key, node in nodes.items()
            if not node.terminal and key[1] == "W"
        }
        work.extend(winning)

        while work:
            child = work.popleft()
            for parent in predecessors.get(child, ()):
                operations += 1
                if operations % 2048 == 0 and deadline is not None:
                    if time.monotonic() >= deadline:
                        raise SearchTimeout(len(nodes))
                if parent in winning:
                    continue
                if parent[1] == "B":
                    winning.add(parent)
                    work.append(parent)
                else:
                    remaining[parent] -= 1
                    if remaining[parent] == 0:
                        winning.add(parent)
                        work.append(parent)
        return winning

    # threshold <= 0: start with every state except terminal states whose
    # score is below threshold, then remove states from which the opponent
    # can force an exit from the candidate set.
    alive = set(nodes)
    initially_bad = [
        key for key, node in nodes.items()
        if node.terminal and (node.score is None or node.score < threshold)
    ]
    remaining_black = {
        key: len(node.successors)
        for key, node in nodes.items()
        if not node.terminal and key[1] == "B"
    }
    work.extend(initially_bad)

    while work:
        removed_child = work.popleft()
        if removed_child not in alive:
            continue
        alive.remove(removed_child)
        for parent in predecessors.get(removed_child, ()):
            operations += 1
            if operations % 2048 == 0 and deadline is not None:
                if time.monotonic() >= deadline:
                    raise SearchTimeout(len(nodes))
            if parent not in alive:
                continue
            if parent[1] == "W":
                work.append(parent)
            else:
                remaining_black[parent] -= 1
                if remaining_black[parent] == 0:
                    work.append(parent)
    return alive


def _solve_basic_graph(
    board: Board,
    deadline: float | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
    progress_interval_s: float = 5.0,
) -> SearchResult:
    """Solve basic ko exactly under the infinite-play-is-draw convention."""
    if board.game_over():
        return SearchResult(
            best_move="pass", score=_area_score(board), nodes=1,
            max_depth_reached=0, method="basic-state-graph",
        )

    graph, expanded = _build_basic_graph(
        board, deadline, on_progress, progress_interval_s
    )
    root = _state_key(board)
    predecessors = _make_predecessors(graph)

    low, high = -board.n - 1, board.n
    while low < high:
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchTimeout(expanded)
        mid = (low + high + 1) // 2
        winning = _threshold_winners(graph, predecessors, mid, deadline)
        if root in winning:
            low = mid
        else:
            high = mid - 1
    value = low

    root_node = graph.nodes[root]
    if root_node.terminal:
        best_move: int | str = "pass"
    elif root[1] == "B":
        winning = _threshold_winners(graph, predecessors, value, deadline)
        best_move = next(
            (move for move, child in root_node.successors if child in winning),
            "pass",
        )
    else:
        losing_for_black = _threshold_winners(
            graph, predecessors, value + 1, deadline
        )
        best_move = next(
            (move for move, child in root_node.successors if child not in losing_for_black),
            "pass",
        )

    return SearchResult(
        best_move=best_move,
        score=value,
        nodes=expanded,
        max_depth_reached=0,
        completed_depth=0,
        depth_limited=False,
        method="basic-state-graph (infinite play = draw)",
        graph_edges=graph.edges,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def alphabeta(
    board: Board,
    max_depth: int | None = None,
    cycle_rule: str = "prune",
    use_tt: bool = False,
    tt_max_size: int = 200_000,
) -> SearchResult:
    """Run a fixed-depth alpha-beta search.

    Unbounded basic-ko ``draw`` searches use an exact state-graph solver.
    Basic-ko ``prune`` and PSK use recursive alpha-beta.
    """
    if max_depth is not None and max_depth < 1:
        raise ValueError("max_depth must be at least 1 or None")
    if cycle_rule not in {"prune", "draw"}:
        raise ValueError("cycle_rule must be 'prune' or 'draw'")

    if board.ko_rule == "basic" and cycle_rule == "draw" and max_depth is None:
        return _solve_basic_graph(board)

    table = TranspositionTable(tt_max_size) if use_tt else None
    return _search_root(
        board=board,
        max_depth=max_depth,
        deadline=None,
        first_move=None,
        cycle_rule=cycle_rule,
        tt=table,
    )


def iterative_deepening(
    board: Board,
    time_limit_s: float,
    depth_cap: int | None = None,
    cycle_rule: str = "prune",
    use_tt: bool = False,
    tt_max_size: int = 200_000,
    on_iteration: Callable[[SearchResult], None] | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
    progress_interval_s: float = 5.0,
) -> SearchResult:
    """Run iterative deepening or exact basic-ko graph solving.

    Basic-ko ``draw`` is a finite graph problem and is solved directly rather
    than wasting time on iterative depth limits.  Basic-ko ``prune`` and PSK
    retain recursive iterative deepening.  A timeout returns the last fully
    completed root iteration.
    """
    if time_limit_s <= 0:
        raise ValueError("time_limit_s must be positive")
    if cycle_rule not in {"prune", "draw"}:
        raise ValueError("cycle_rule must be 'prune' or 'draw'")
    if depth_cap is None:
        depth_cap = 3**board.n + 4
    if depth_cap < 1:
        raise ValueError("depth_cap must be at least 1")
    if progress_interval_s < 0:
        raise ValueError("progress_interval_s must be non-negative")

    deadline = time.monotonic() + time_limit_s

    if board.ko_rule == "basic" and cycle_rule == "draw":
        try:
            result = _solve_basic_graph(
                board,
                deadline=deadline,
                on_progress=on_progress,
                progress_interval_s=progress_interval_s,
            )
        except SearchTimeout as exc:
            return SearchResult(
                best_move="pass", score=0, nodes=exc.nodes,
                max_depth_reached=0, timed_out=True,
                completed_depth=0, depth_limited=True,
                method="basic-state-graph (incomplete)",
            )
        if on_iteration is not None:
            on_iteration(result)
        return result

    table = TranspositionTable(tt_max_size) if use_tt else None
    best: SearchResult | None = None
    first_move: int | str | None = None
    total_nodes = total_hits = total_stores = total_cutoffs = 0

    for depth in range(1, depth_cap + 1):
        base_nodes = total_nodes

        def report_progress(requested: int, iteration_nodes: int, deepest: int) -> None:
            if on_progress is not None:
                on_progress(requested, base_nodes + iteration_nodes, deepest)

        try:
            current = _search_root(
                board=board,
                max_depth=depth,
                deadline=deadline,
                first_move=first_move,
                cycle_rule=cycle_rule,
                tt=table,
                on_progress=report_progress if on_progress is not None else None,
                progress_interval_s=progress_interval_s,
            )
        except SearchTimeout as exc:
            interrupted = exc.stats
            total_nodes += interrupted.nodes
            total_hits += interrupted.tt_hits
            total_stores += interrupted.tt_stores
            total_cutoffs += interrupted.tt_cutoffs
            if best is None:
                return SearchResult(
                    best_move="pass", score=0, nodes=total_nodes,
                    max_depth_reached=interrupted.deepest,
                    timed_out=True, completed_depth=0, depth_limited=True,
                    tt_hits=total_hits, tt_stores=total_stores,
                    tt_cutoffs=total_cutoffs,
                    tt_size=len(table) if table is not None else 0,
                )
            best.nodes = total_nodes
            best.timed_out = True
            best.tt_hits = total_hits
            best.tt_stores = total_stores
            best.tt_cutoffs = total_cutoffs
            best.tt_size = len(table) if table is not None else 0
            return best

        total_nodes += current.nodes
        total_hits += current.tt_hits
        total_stores += current.tt_stores
        total_cutoffs += current.tt_cutoffs
        current.nodes = total_nodes
        current.completed_depth = depth
        current.tt_hits = total_hits
        current.tt_stores = total_stores
        current.tt_cutoffs = total_cutoffs
        current.tt_size = len(table) if table is not None else 0

        best = current
        first_move = current.best_move
        if on_iteration is not None:
            on_iteration(current)
        if not current.depth_limited:
            return current

    assert best is not None
    return best
