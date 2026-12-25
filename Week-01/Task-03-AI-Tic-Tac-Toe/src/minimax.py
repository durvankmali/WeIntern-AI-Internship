"""Choose the computer's move using Minimax."""

from .game_logic import available_moves, get_winner, is_draw


def minimax(board: list[str], depth: int, is_maximizing: bool) -> int:
    """Score the board from O's perspective."""
    winner = get_winner(board)
    if winner == "O":
        return 10 - depth
    if winner == "X":
        return depth - 10
    if is_draw(board):
        return 0

    player = "O" if is_maximizing else "X"
    scores = []

    for position in available_moves(board):
        board[position] = player
        score = minimax(board, depth + 1, not is_maximizing)
        board[position] = ""  # Undo the move before trying the next one.
        scores.append(score)

    return max(scores) if is_maximizing else min(scores)


def find_best_move(board: list[str]) -> int | None:
    """Return the best position for O, or None if O cannot play."""
    if board.count("X") != board.count("O") + 1:
        return None

    best_move = None
    best_score = float("-inf")

    for position in available_moves(board):
        board[position] = "O"
        score = minimax(board, 1, False)
        board[position] = ""

        # Keep the first move when two positions have the same score.
        if score > best_score:
            best_score = score
            best_move = position

    return best_move
