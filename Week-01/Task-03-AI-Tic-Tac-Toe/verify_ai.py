"""Try every legal human move against the game's fixed Minimax strategy."""

from src.minimax import find_best_move


def get_result(board):
    """Check the outcome independently of the game's win detection."""
    lines = [board[0:3], board[3:6], board[6:9]]
    for column in range(3):
        lines.append(board[column::3])
    lines.extend([board[0::4], board[2:7:2]])

    for a, b, c in lines:
        if a and a == b == c:
            return a

    if "" not in board:
        return "Draw"
    return None


def explore(board, player, results, positions):
    # Different move orders can reach the same board. Count every game.
    positions.add(tuple(board))
    result = get_result(board)
    if result is not None:
        results[result] += 1
        return

    moves = [i for i, cell in enumerate(board) if cell == ""]

    if player == "X":
        for move in moves:
            board[move] = "X"
            explore(board, "O", results, positions)
            board[move] = ""
    else:
        original = board.copy()
        move = find_best_move(board)

        if board != original:
            raise ValueError(f"AI changed the board during search: {original}")
        if type(move) is not int or move not in moves:
            raise ValueError(f"Illegal AI move {move} on board {board}")

        board[move] = "O"
        explore(board, "X", results, positions)
        board[move] = ""


def main():
    results = {"X": 0, "O": 0, "Draw": 0}
    positions = set()
    explore([""] * 9, "X", results, positions)

    print("Human (X) starts. AI (O) takes the first highest-scoring move.")
    print("Unique board positions:", len(positions))
    print("Completed game sequences:", sum(results.values()))
    print("AI wins:", results["O"])
    print("Draws:", results["Draw"])
    print("Human wins:", results["X"])

    if results["X"]:
        raise SystemExit("FAIL: The human can win against this strategy.")
    print("PASS: No human wins, illegal AI moves or board changes during search.")


if __name__ == "__main__":
    main()
