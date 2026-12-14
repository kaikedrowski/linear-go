"""Pure game logic for one-dimensional (1 x n) Go.

The engine implements move legality and state transitions only.  Search-tree
cycle handling lives in :mod:`lineargo.solver` and is not a Go move rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

Position: TypeAlias = tuple[str, ...]
Move: TypeAlias = int | str


@dataclass(frozen=True, slots=True)
class MoveCandidate:
    """A legal move and the already-computed result of applying it.

    ``source_board`` and ``player`` prevent accidentally applying a candidate
    generated for a different position or side to move.
    """

    move: Move
    source_board: Position
    player: str
    result_board: Position
    captures: int


class Board:
    """A 1 x n Go board using basic ko or positional superko (PSK).

    Scoring is Chinese area scoring without komi.  As in the project baseline,
    stones are assumed alive when two consecutive passes end the game.

    PSK forbids a non-pass move whose resulting board has appeared previously.
    Passes are always legal and are recorded in the PSK history.
    """

    def __init__(self, n: int = 8, ko_rule: str = "basic") -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if ko_rule not in {"basic", "psk"}:
            raise ValueError("ko_rule must be 'basic' or 'psk'")

        self.n = n
        self.ko_rule = ko_rule
        self._board: Position = tuple("." for _ in range(n))
        self._turn = "B"
        self._basic_ko_position: Position | None = None
        self._pass_count = 0
        self._game_over = False
        self._resigned_by: str | None = None
        self._last_move: tuple[int | None, str, int] | None = None
        self._caps = {"B": 0, "W": 0}
        self._move_count = 0
        self._undo_stack: list[tuple] = []

        # A list preserves the full history for inspection.  Counts provide
        # O(1)-average PSK membership checks and handle repeated passes.
        self._history: list[Position] = [self._board] if ko_rule == "psk" else []
        self._history_counts: dict[Position, int] = (
            {self._board: 1} if ko_rule == "psk" else {}
        )

    # ------------------------------------------------------------------
    # Read-only public state
    # ------------------------------------------------------------------

    @property
    def board(self) -> Position:
        return self._board

    @property
    def turn(self) -> str:
        return self._turn

    @property
    def history(self) -> tuple[Position, ...]:
        return tuple(self._history)

    @property
    def last_move(self) -> tuple[int | None, str, int] | None:
        return self._last_move

    @property
    def capture_counts(self) -> dict[str, int]:
        return self._caps.copy()

    @property
    def resigned_by(self) -> str | None:
        return self._resigned_by

    @property
    def move_count(self) -> int:
        return self._move_count

    @property
    def pass_count(self) -> int:
        return self._pass_count

    @property
    def basic_ko_position(self) -> Position | None:
        return self._basic_ko_position

    # ------------------------------------------------------------------
    # Go mechanics
    # ------------------------------------------------------------------

    def _group(self, position: Position, start: int, color: str) -> set[int]:
        group = {start}
        stack = [start]
        while stack:
            i = stack.pop()
            for j in (i - 1, i + 1):
                if 0 <= j < self.n and position[j] == color and j not in group:
                    group.add(j)
                    stack.append(j)
        return group

    def _liberties(self, position: Position, group: set[int]) -> set[int]:
        liberties: set[int] = set()
        for i in group:
            for j in (i - 1, i + 1):
                if 0 <= j < self.n and position[j] == ".":
                    liberties.add(j)
        return liberties

    def _candidate(self, index: int) -> tuple[Position, int]:
        """Compute a placement, captures, and suicide legality (not ko)."""
        if not 0 <= index < self.n or self._board[index] != ".":
            raise ValueError("occupied or out-of-range point")

        player = self._turn
        opponent = "W" if player == "B" else "B"
        cells = list(self._board)
        cells[index] = player
        candidate = tuple(cells)

        captured_indices: set[int] = set()
        checked: set[int] = set()
        for neighbor in (index - 1, index + 1):
            if (
                0 <= neighbor < self.n
                and candidate[neighbor] == opponent
                and neighbor not in checked
            ):
                group = self._group(candidate, neighbor, opponent)
                checked.update(group)
                if not self._liberties(candidate, group):
                    captured_indices.update(group)

        if captured_indices:
            cells = list(candidate)
            for i in captured_indices:
                cells[i] = "."
            candidate = tuple(cells)

        own_group = self._group(candidate, index, player)
        if not captured_indices and not self._liberties(candidate, own_group):
            raise ValueError("suicide")

        return candidate, len(captured_indices)

    def legal_move_candidates(self) -> list[MoveCandidate]:
        """Return legal moves with their computed result boards and captures.

        Search uses these records to avoid recomputing capture information for
        move ordering.  The pass candidate is always last.
        """
        if self._game_over:
            return []

        result: list[MoveCandidate] = []
        for index, cell in enumerate(self._board):
            if cell != ".":
                continue
            try:
                candidate, captures = self._candidate(index)
            except ValueError:
                continue

            if self.ko_rule == "basic":
                if self._basic_ko_position is not None and candidate == self._basic_ko_position:
                    continue
            elif candidate in self._history_counts:
                continue

            result.append(
                MoveCandidate(index, self._board, self._turn, candidate, captures)
            )

        result.append(
            MoveCandidate("pass", self._board, self._turn, self._board, 0)
        )
        return result

    def legal_moves(self) -> list[Move]:
        """Return legal point indices followed by ``'pass'``."""
        return [candidate.move for candidate in self.legal_move_candidates()]

    def _snapshot(self) -> tuple:
        return (
            self._board,
            self._turn,
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            self._last_move,
            self._caps["B"],
            self._caps["W"],
            self._move_count,
            len(self._history),
        )

    def _apply_candidate(self, candidate: MoveCandidate) -> int:
        if candidate.source_board != self._board or candidate.player != self._turn:
            raise ValueError("stale move candidate")
        if self._game_over:
            raise ValueError("game over")

        move = candidate.move
        player = self._turn
        old_board = self._board
        snapshot = self._snapshot()

        if move == "pass":
            # Basic ko is cleared by a pass.
            self._basic_ko_position = None
            self._pass_count += 1
            captured = 0
            self._last_move = (None, player, 0)
        else:
            if not isinstance(move, int) or isinstance(move, bool):
                raise ValueError("invalid move")
            # Recheck history-dependent legality at the transition boundary.
            if self.ko_rule == "basic":
                if (
                    self._basic_ko_position is not None
                    and candidate.result_board == self._basic_ko_position
                ):
                    raise ValueError("ko")
            elif candidate.result_board in self._history_counts:
                raise ValueError("psk")

            self._basic_ko_position = old_board
            self._pass_count = 0
            captured = candidate.captures
            self._last_move = (move, player, captured)

        self._undo_stack.append(snapshot)
        self._board = candidate.result_board
        self._caps[player] += captured

        if self.ko_rule == "psk":
            self._history.append(candidate.result_board)
            self._history_counts[candidate.result_board] = (
                self._history_counts.get(candidate.result_board, 0) + 1
            )

        self._turn = "W" if player == "B" else "B"
        if self._pass_count >= 2:
            self._game_over = True
        self._move_count += 1
        return captured

    def _play_generated(self, candidate: MoveCandidate) -> int:
        """Apply a candidate generated by this exact board state (search API)."""
        return self._apply_candidate(candidate)

    def play(self, index_or_pass: Move) -> int:
        """Apply a legal move and return the number of captured stones."""
        if self._game_over:
            raise ValueError("game over")

        if isinstance(index_or_pass, str):
            if index_or_pass.lower() != "pass":
                raise ValueError("invalid move")
            candidate = MoveCandidate(
                "pass", self._board, self._turn, self._board, 0
            )
            return self._apply_candidate(candidate)

        if isinstance(index_or_pass, bool) or not isinstance(index_or_pass, int):
            raise ValueError("invalid move")

        result_board, captures = self._candidate(index_or_pass)
        if self.ko_rule == "basic":
            if (
                self._basic_ko_position is not None
                and result_board == self._basic_ko_position
            ):
                raise ValueError("ko")
        elif result_board in self._history_counts:
            raise ValueError("psk")

        candidate = MoveCandidate(
            index_or_pass, self._board, self._turn, result_board, captures
        )
        return self._apply_candidate(candidate)

    def undo(self) -> bool:
        """Undo the last successful move or pass exactly."""
        if not self._undo_stack:
            return False

        (
            self._board,
            self._turn,
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            self._last_move,
            black_caps,
            white_caps,
            self._move_count,
            history_length,
        ) = self._undo_stack.pop()

        self._caps = {"B": black_caps, "W": white_caps}

        while len(self._history) > history_length:
            removed = self._history.pop()
            count = self._history_counts[removed] - 1
            if count:
                self._history_counts[removed] = count
            else:
                del self._history_counts[removed]

        return True

    def game_over(self) -> bool:
        return self._game_over

    def resign(self, player: str) -> None:
        if player not in {"B", "W"}:
            raise ValueError("player must be 'B' or 'W'")
        self._resigned_by = player
        self._game_over = True

    # ------------------------------------------------------------------
    # Scoring and state identity
    # ------------------------------------------------------------------

    def score(self) -> tuple[int, int, str]:
        """Return Chinese area scores and a result string."""
        black_area = sum(cell == "B" for cell in self._board)
        white_area = sum(cell == "W" for cell in self._board)
        seen: set[int] = set()

        for i, cell in enumerate(self._board):
            if cell != "." or i in seen:
                continue

            region: set[int] = set()
            stack = [i]
            borders: set[str] = set()
            while stack:
                j = stack.pop()
                if j in region:
                    continue
                region.add(j)
                for k in (j - 1, j + 1):
                    if not 0 <= k < self.n:
                        continue
                    neighbor = self._board[k]
                    if neighbor == ".":
                        if k not in region:
                            stack.append(k)
                    else:
                        borders.add(neighbor)

            seen.update(region)
            if borders == {"B"}:
                black_area += len(region)
            elif borders == {"W"}:
                white_area += len(region)

        if self._resigned_by == "B":
            result = "White wins by resignation"
        elif self._resigned_by == "W":
            result = "Black wins by resignation"
        elif black_area > white_area:
            result = f"Black wins by {black_area - white_area}"
        elif white_area > black_area:
            result = f"White wins by {white_area - black_area}"
        else:
            result = "Draw"

        return int(black_area), int(white_area), result

    def basic_ko_state_key(self) -> tuple:
        """Complete state used by the project's same-turn pruning rule."""
        return (
            self._board,
            self._turn,
            self._basic_ko_position,
            self._pass_count,
        )

    def psk_history_key(self) -> frozenset[Position]:
        """Boards whose recreation is forbidden by a future PSK placement.

        History order and duplicate pass entries do not affect future PSK
        legality, so membership is represented by a frozenset.
        """
        return frozenset(self._history_counts)

    def search_state_key(
        self,
        path_seen: frozenset[tuple] | set[tuple] = frozenset(),
        cycle_rule: str = "prune",
    ) -> tuple:
        """Return a conservative key for history-sensitive TT reuse."""
        common = (
            self.n,
            self.ko_rule,
            self._board,
            self._turn,
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            cycle_rule,
        )
        if self.ko_rule == "basic":
            return common + (frozenset(path_seen),)
        return common + (self.psk_history_key(),)

    def snapshot_state(self) -> tuple:
        """Return all mutable state needed for restoration tests."""
        return (
            self._board,
            self._turn,
            tuple(self._history),
            tuple(sorted(self._history_counts.items())),
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            self._last_move,
            tuple(sorted(self._caps.items())),
            self._move_count,
            tuple(self._undo_stack),
        )

    def __repr__(self) -> str:
        return f"Board(n={self.n}, ko_rule={self.ko_rule!r}, board={self._board}, turn={self._turn})"
