"""Terminal interface for Linear Go."""

from .engine import Board


def _prompt_int(prompt: str, default: int) -> int:
    while True:
        answer = input(prompt).strip()
        if not answer:
            return default
        try:
            value = int(answer)
        except ValueError:
            print("Please enter an integer from 1 to 10.")
            continue
        if 1 <= value <= 10:
            return value
        print("Please enter an integer from 1 to 10.")


def _prompt_ko_rule() -> str:
    while True:
        answer = input("Ko rule: [1] basic  [2] psk [1]: ").strip().lower()
        if not answer or answer == "1":
            return "basic"
        if answer == "2":
            return "psk"
        print("Please enter 1 for basic or 2 for psk.")


def _print_board(board: Board) -> None:
    last = board.last_move
    last_index = last[0] if last is not None else None

    column_width = 3
    indices = "".join(f"{i:^{column_width}}" for i in range(board.n))
    cells = "".join(
        f"({cell})".center(column_width) if i == last_index else cell.center(column_width)
        for i, cell in enumerate(board.board)
    )
    caps = board.capture_counts
    last_text = "-" if last is None else ("pass" if last[0] is None else f"{last[1]} at {last[0]}")

    print(f"move  {board.move_count}  {board.turn} to play  last: {last_text}  caps B:{caps['B']} W:{caps['W']}")
    print(indices)
    print(cells)
    print("index: _")


def _print_help() -> None:
    print("Commands: <index> | pass | resign | undo | show | rules | help | quit")


def run() -> None:
    """Run the human-versus-human terminal REPL."""
    n = _prompt_int("Board size n (1-10) [8]: ", 8)
    ko_rule = _prompt_ko_rule()
    board = Board(n, ko_rule)

    print(f"Linear Go started: n={n}, ko={ko_rule}")
    _print_help()
    _print_board(board)

    while True:
        if board.game_over():
            black, white, result = board.score()
            print(f"Area scores: Black {black}, White {white}")
            print(result)
            return

        command = input("index: ").strip()
        if not command:
            continue

        low = command.lower()
        if low == "quit":
            print("Goodbye.")
            return
        if low == "show":
            _print_board(board)
            continue
        if low == "rules":
            print(f"n={board.n}, ko={board.ko_rule}")
            continue
        if low == "help":
            _print_help()
            continue
        if low == "undo":
            if board.undo():
                print("Undid last action.")
            else:
                print("Nothing to undo.")
            _print_board(board)
            continue
        if low == "resign":
            board.resign(board.turn)
            print("Player resigned.")
            continue

        try:
            move: int | str
            if low == "pass":
                move = "pass"
            else:
                move = int(command)
            board.play(move)
        except ValueError as exc:
            print(str(exc))
        except Exception:
            print("occupied")
        else:
            _print_board(board)
