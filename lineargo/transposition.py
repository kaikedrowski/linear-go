"""History-aware, bounded transposition table for alpha-beta search.

Scores are stored separately for each *remaining depth*.  This is deliberately
stricter than ordinary engine practice: a depth-limited result at one horizon
must not silently replace the value at another horizon.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Hashable

EXACT = "exact"
LOWER = "lower"
UPPER = "upper"
_VALID_BOUNDS = {EXACT, LOWER, UPPER}


@dataclass(frozen=True, slots=True)
class TTEntry:
    depth: int
    score: int
    bound: str
    best_move: int | str | None
    depth_limited: bool = False

    def __post_init__(self) -> None:
        if self.depth < -1:
            raise ValueError("TT depth must be -1 (unbounded) or nonnegative")
        if self.bound not in _VALID_BOUNDS:
            raise ValueError(f"invalid TT bound: {self.bound!r}")


class TranspositionTable:
    """A bounded LRU table with exact-depth scores and separate move hints.

    The caller supplies a complete, immutable state key.  Basic-ko keys must
    include the current recursion-path context; PSK keys must include the set
    of board positions already seen.  This class does not guess at game-rule
    equivalence.

    `get(key, depth)` only returns an entry for exactly that remaining depth.
    Entries from other depths can still provide move-ordering hints.
    """

    def __init__(self, max_size: int = 200_000) -> None:
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        self.max_size = max_size
        self._entries: OrderedDict[tuple[Hashable, int], TTEntry] = OrderedDict()
        self._hints: OrderedDict[Hashable, int | str | None] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._entries)

    def __len__(self) -> int:
        return self.size

    def get(self, key: Hashable, depth: int) -> TTEntry | None:
        composite = (key, depth)
        entry = self._entries.get(composite)
        if entry is not None:
            self._entries.move_to_end(composite)
        return entry

    def get_move_hint(self, key: Hashable) -> int | str | None:
        if key not in self._hints:
            return None
        self._hints.move_to_end(key)
        return self._hints[key]

    @staticmethod
    def _prefer(new: TTEntry, old: TTEntry) -> bool:
        """Whether a new same-depth entry improves an existing entry."""
        if old.bound == EXACT and new.bound != EXACT:
            return False
        if new.bound == EXACT and old.bound != EXACT:
            return True
        if new.bound == old.bound == LOWER:
            return new.score >= old.score
        if new.bound == old.bound == UPPER:
            return new.score <= old.score
        # Different non-exact bounds are both useful; prefer the latest one.
        return True

    def put(self, key: Hashable, entry: TTEntry) -> bool:
        """Store an entry, returning True if the score entry was inserted."""
        composite = (key, entry.depth)
        old = self._entries.get(composite)

        if old is not None and not self._prefer(entry, old):
            # Still refresh a useful move hint.
            self._store_hint(key, entry.best_move)
            self._entries.move_to_end(composite)
            return False

        self._entries[composite] = entry
        self._entries.move_to_end(composite)
        self._store_hint(key, entry.best_move)

        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

        # Hints are also bounded, independently.  A hint is only an ordering
        # suggestion; it is never used as a score or bound.
        while len(self._hints) > self.max_size:
            self._hints.popitem(last=False)

        return True

    def _store_hint(self, key: Hashable, move: int | str | None) -> None:
        self._hints[key] = move
        self._hints.move_to_end(key)
        while len(self._hints) > self.max_size:
            self._hints.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()
        self._hints.clear()
