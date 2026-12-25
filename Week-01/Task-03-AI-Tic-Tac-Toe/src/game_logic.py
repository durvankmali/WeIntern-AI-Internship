"""Board and move rules for a game of Tic-Tac-Toe."""

# Cells are numbered from 0 to 8, starting at the top left.
WINNING_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # Rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # Columns
    (0, 4, 8), (2, 4, 6),             # Diagonals
)


def create_board() -> list[str]:
    return [""] * 9


def get_winning_line(board: list[str]) -> tuple[int, int, int] | None:
    """Return the three positions to highlight when a player wins."""
    for a, b, c in WINNING_LINES:
        if board[a] != "" and board[a] == board[b] == board[c]:
            return a, b, c
    return None


def get_winner(board: list[str]) -> str | None:
    line = get_winning_line(board)
    if line is None:
        return None
    return board[line[0]]


def is_draw(board: list[str]) -> bool:
    # The last move can fill the board and also complete a winning line.
    return "" not in board and get_winner(board) is None


def is_game_over(board: list[str]) -> bool:
    return "" not in board or get_winner(board) is not None


def available_moves(board: list[str]) -> list[int]:
    if is_game_over(board):
        return []
    return [index for index, cell in enumerate(board) if cell == ""]


def make_move(board: list[str], position: int, player: str) -> bool:
    """Update the board for a legal move. Leave it unchanged on failure."""
    if type(position) is not int or position not in available_moves(board):
        return False

    # X starts, so equal counts mean it is X's turn again.
    current_player = "X" if board.count("X") == board.count("O") else "O"
    if player != current_player:
        return False

    board[position] = player
    return True
