import pytest

from lineargo.engine import Board


def test_occupied_cell_is_illegal():
    board = Board()
    board.play(3)
    with pytest.raises(ValueError, match="occupied"):
        board.play(3)


def test_lone_suicide_is_rejected():
    board = Board(1)
    with pytest.raises(ValueError, match="suicide"):
        board.play(0)


def test_stone_removes_adjacent_enemy_group():
    board = Board(3)
    board.play(0)  # B
    board.play(2)  # W
    captured = board.play(1)  # B captures W at 2
    assert captured == 1
    assert board.board == ("B", "B", ".")


def test_basic_ko_rejects_recreation_and_pass_lifts_it():
    board = Board(3, "basic")
    board._board = ("B", ".", ".")
    board._turn = "W"
    board._basic_ko_position = (".", "W", ".")

    with pytest.raises(ValueError, match="ko"):
        board.play(1)

    board.play("pass")
    board.play(2)
    assert board.play(1) == 2
    assert board.board == (".", "W", ".")


def test_psk_rejects_recreating_earlier_board_state():
    board = Board(3, "psk")
    earlier = ("B", ".", ".")
    board._history = (board.board, earlier)

    with pytest.raises(ValueError, match="psk"):
        board.play(0)


def test_scoring_empty():
    assert Board(3).score()[:2] == (0, 0)


def test_scoring_bdotb():
    board = Board(3)
    board._board = ("B", ".", "B")
    assert board.score()[:2] == (3, 0)


def test_scoring_strings():
    board = Board(3)
    board._board = (".", ".", ".")
    assert board.score()[:2] == (0, 0)

    board._board = ("B", "W", "B")
    assert board.score()[:2] == (2, 1)

    board = Board(4)
    board._board = ("B", "B", ".", "W")
    assert board.score()[:2] == (2, 1)


def test_two_passes_end_game():
    board = Board()
    board.play("pass")
    assert not board.game_over()
    board.play("pass")
    assert board.game_over()


def test_resign_and_undo():
    board = Board()
    board.play(0)
    board.resign("B")
    assert board.game_over()
    assert board.resigned_by == "B"
    assert board.undo()
    assert not board.game_over()
