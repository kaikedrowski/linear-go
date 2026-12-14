import pytest

from lineargo.engine import Board


def test_board_one_is_suicide_and_pass_draw():
    for rule in ("basic", "psk"):
        board = Board(1, rule)
        assert board.legal_moves() == ["pass"]
        board.play("pass")
        board.play("pass")
        assert board.game_over()
        assert board.score()[:2] == (0, 0)


def test_psk_history_records_passes_but_passes_remain_legal():
    board = Board(3, "psk")
    initial = board.history
    board.play("pass")
    assert board.history == initial + ((".", ".", "."),)
    board.play("pass")
    assert board.game_over()


def test_play_undo_restores_full_state_for_both_rules():
    for rule in ("basic", "psk"):
        board = Board(4, rule)
        before = board.snapshot_state()
        move = board.legal_moves()[0]
        board.play(move)
        assert board.undo()
        assert board.snapshot_state() == before


def test_legal_move_candidates_match_legal_moves():
    board = Board(5, "basic")
    candidates = board.legal_move_candidates()
    assert [candidate.move for candidate in candidates] == board.legal_moves()
    for candidate in candidates:
        assert candidate.source_board == board.board
        assert candidate.player == board.turn


def test_stale_candidate_is_rejected():
    board = Board(3, "basic")
    candidate = board.legal_move_candidates()[0]
    board.play("pass")
    with pytest.raises(ValueError, match="stale"):
        board._play_generated(candidate)


def test_basic_ko_key_contains_all_four_components():
    board = Board(3, "basic")
    original = board.basic_ko_state_key()

    board._turn = "W"
    assert board.basic_ko_state_key() != original
    board._turn = "B"

    board._basic_ko_position = ("B", ".", ".")
    assert board.basic_ko_state_key() != original
    board._basic_ko_position = None

    board._pass_count = 1
    assert board.basic_ko_state_key() != original
    board._pass_count = 0

    board._board = ("B", ".", ".")
    assert board.basic_ko_state_key() != original


def test_search_keys_distinguish_basic_path_context():
    board = Board(3, "basic")
    key1 = board.search_state_key(frozenset(), "prune")
    different_path = frozenset({(("B", ".", "."), "W", None, 0)})
    key2 = board.search_state_key(different_path, "prune")
    assert key1 != key2


def test_search_keys_distinguish_psk_history_membership():
    board = Board(3, "psk")
    key1 = board.search_state_key()
    # Hold the current board, turn, ko, and pass count fixed; change only the
    # history-membership context to model a different prior game history.
    board._history.append(("B", ".", "."))
    board._history_counts[("B", ".", ".")] = 1
    key2 = board.search_state_key()
    assert key1 != key2


def test_psk_rejects_nonpass_repetition_even_when_turn_differs():
    sequence = [0, 2, 1, 2, 0]
    board = Board(3, "psk")
    for move in sequence[:-1]:
        board.play(move)
    # The final placement recreates a board reached earlier in the sequence.
    with pytest.raises(ValueError, match="psk"):
        board.play(sequence[-1])


def test_basic_ko_allows_longer_repetition_until_same_complete_state():
    # This legal basic-ko sequence returns to the complete state after ply 2
    # at ply 8.  The engine permits it: path-local pruning belongs to search,
    # not to Board.play() legality.
    sequence = [0, 2, 1, 2, 0, 1, 0, 2]
    board = Board(3, "basic")
    seen = set()
    repeated = False
    for move in sequence:
        board.play(move)
        key = board.basic_ko_state_key()
        if key in seen:
            repeated = True
        seen.add(key)
    assert repeated
