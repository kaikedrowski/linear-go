"""Pure game logic for 1 x n Go."""

from __future__ import annotations


class Board:
    """A 1 x n Go board and its current game state."""

    def __init__(self, n: int = 8, ko_rule: str = "basic"):
        """Create a board with n cells and the selected ko rule."""
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10:
            raise ValueError("n must be an integer from 1 to 10")
        if ko_rule not in {"basic", "psk"}:
            raise ValueError("ko_rule must be 'basic' or 'psk'")

        self.n = n
        self.ko_rule = ko_rule
        self._board = tuple("." for _ in range(n))
        self._turn = "B"
        self._history = (self._board,) if ko_rule == "psk" else ()
        self._basic_ko_position = None
        self._pass_count = 0
        self._game_over = False
        self._resigned_by = None
        self._last_move = None
        self._caps = {"B": 0, "W": 0}
        self._undo_stack = []
        self._move_count = 0

    @property
    def board(self) -> tuple[str, ...]:
        """Return the immutable board sequence."""
        return self._board

    @property
    def turn(self) -> str:
        """Return the player to move."""
        return self._turn

    @property
    def history(self) -> tuple[tuple[str, ...], ...]:
        """Return recorded board states (PSK mode retains every state)."""
        return self._history

    @property
    def last_move(self) -> tuple[int | None, str, int] | None:
        """Return the last move as (index or None for pass, player, captures)."""
        return self._last_move

    @property
    def capture_counts(self) -> dict[str, int]:
        """Return cumulative captures by player."""
        return self._caps.copy()

    @property
    def resigned_by(self) -> str | None:
        """Return the player who resigned, or None."""
        return self._resigned_by

    @property
    def move_count(self) -> int:
        """Return the number of successful moves and passes."""
        return self._move_count

    def _group(self, position: tuple[str, ...], start: int, color: str) -> set[int]:
        group = {start}
        stack = [start]
        while stack:
            i = stack.pop()
            for j in (i - 1, i + 1):
                if 0 <= j < self.n and position[j] == color and j not in group:
                    group.add(j)
                    stack.append(j)
        return group

    def _liberties(self, position: tuple[str, ...], group: set[int]) -> set[int]:
        liberties = set()
        for i in group:
            for j in (i - 1, i + 1):
                if 0 <= j < self.n and position[j] == ".":
                    liberties.add(j)
        return liberties

    def _candidate(self, index: int) -> tuple[tuple[str, ...], int]:
        player = self._turn
        opponent = "W" if player == "B" else "B"
        cells = list(self._board)
        cells[index] = player
        candidate = tuple(cells)

        captured_indices = set()
        checked = set()
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < self.n and candidate[neighbor] == opponent and neighbor not in checked:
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

    def legal_moves(self) -> list[int | str]:
        """Return all legal indices and "pass" in the current state."""
        if self._game_over:
            return []

        moves: list[int | str] = []
        for index, cell in enumerate(self._board):
            if cell != ".":
                continue
            try:
                candidate, _ = self._candidate(index)
            except ValueError:
                continue

            if self.ko_rule == "basic":
                if self._basic_ko_position is not None and candidate == self._basic_ko_position:
                    continue
            elif candidate in self._history:
                continue
            moves.append(index)
        moves.append("pass")
        return moves

    def play(self, index_or_pass: int | str) -> int:
        """Apply a legal move and return the number of captured stones."""
        if self._game_over:
            raise ValueError("game over")

        if isinstance(index_or_pass, str):
            if index_or_pass.lower() != "pass":
                raise ValueError("occupied")
            is_pass = True
            index = None
        elif isinstance(index_or_pass, int) and not isinstance(index_or_pass, bool):
            is_pass = False
            index = index_or_pass
            if not 0 <= index < self.n:
                raise ValueError("occupied")
            if self._board[index] != ".":
                raise ValueError("occupied")
        else:
            raise ValueError("occupied")

        player = self._turn
        old_board = self._board
        snapshot = (
            self._board,
            self._turn,
            self._history,
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            self._last_move,
            self._caps.copy(),
            self._move_count,
        )

        if is_pass:
            candidate = old_board
            captured = 0
            # A pass clears basic-ko lookback. MIGOS-style pass-lifting is not modeled.
            self._basic_ko_position = None
            self._pass_count += 1
            self._last_move = (None, player, 0)
        else:
            candidate, captured = self._candidate(index)

            if self.ko_rule == "basic":
                if self._basic_ko_position is not None and candidate == self._basic_ko_position:
                    raise ValueError("ko")
            else:
                if candidate in self._history:
                    raise ValueError("psk")

            self._basic_ko_position = old_board
            self._pass_count = 0
            self._last_move = (index, player, captured)

        self._undo_stack.append(snapshot)
        self._board = candidate
        self._caps[player] += captured
        if self.ko_rule == "psk":
            self._history = self._history + (candidate,) 

        self._turn = "W" if player == "B" else "B"
        if self._pass_count >= 2:
            self._game_over = True
        self._move_count += 1
        return captured

    def game_over(self) -> bool:
        """Return whether the game ended by passes or resignation."""
        return self._game_over

    def score(self) -> tuple[int, int, str]:
        """Return Chinese-area scores and a result string."""
        seen = set()
        black_area = sum(1 for cell in self._board if cell == "B")
        white_area = sum(1 for cell in self._board if cell == "W")

        for i, cell in enumerate(self._board):
            if cell != "." or i in seen:
                continue
            region = set()
            stack = [i]
            borders = set()
            while stack:
                j = stack.pop()
                if j in region:
                    continue
                region.add(j)
                for k in (j - 1, j + 1):
                    if 0 <= k < self.n:
                        if self._board[k] == ".":
                            if k not in region:
                                stack.append(k)
                        else:
                            borders.add(self._board[k])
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
        return black_area, white_area, result

    def resign(self, player: str) -> None:
        """Resign the game for B or W."""
        if player not in {"B", "W"}:
            raise ValueError("player must be 'B' or 'W'")
        self._resigned_by = player
        self._game_over = True

    def undo(self) -> bool:
        """Undo the last successful move or pass, preserving ko history."""
        if not self._undo_stack:
            return False
        (
            self._board,
            self._turn,
            self._history,
            self._basic_ko_position,
            self._pass_count,
            self._game_over,
            self._resigned_by,
            self._last_move,
            caps,
            move_count,
        ) = self._undo_stack.pop()
        self._caps = caps
        self._move_count = move_count
        return True
