"""Tkinter interface for human vs computer Tic-Tac-Toe."""

import tkinter as tk

from .game_logic import create_board, get_winner, get_winning_line, is_draw, make_move
from .minimax import find_best_move

BACKGROUND = "#F3F6FA"
BLUE = "#215ACA"
CORAL = "#C94634"
DARK = "#17243B"
GREEN = "#DCFCE7"


class TicTacToe:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("AI Tic-Tac-Toe")
        root.configure(bg=BACKGROUND)
        root.resizable(False, False)

        self.board = create_board()
        self.pending_move = None
        self.scores = {"X": 0, "Draw": 0, "O": 0}
        self.score_labels = {}
        self.cells = []

        tk.Label(root, text="AI Tic-Tac-Toe", font=("Segoe UI", 20, "bold"),
                 bg=BACKGROUND, fg=DARK).pack(pady=16)

        scoreboard = tk.Frame(root, bg="white")
        scoreboard.pack(fill="x", padx=40)
        for column, (key, title, color) in enumerate([
            ("X", "You (X)", BLUE), ("Draw", "Draws", DARK), ("O", "AI (O)", CORAL)
        ]):
            scoreboard.columnconfigure(column, weight=1, uniform="scores")
            tk.Label(scoreboard, text=title, fg=color, bg="white",
                     font=("Segoe UI", 11)).grid(row=0, column=column, pady=(8, 0))
            label = tk.Label(scoreboard, text="0", bg="white", fg=DARK,
                             font=("Segoe UI", 17, "bold"))
            label.grid(row=1, column=column, pady=(0, 8))
            self.score_labels[key] = label

        self.status = tk.Label(root, text="Your turn (X)", bg=BACKGROUND,
                               fg=BLUE, font=("Segoe UI", 12))
        self.status.pack(pady=14)

        grid = tk.Frame(root, bg=BACKGROUND, width=366, height=366)
        grid.pack(padx=37)
        grid.grid_propagate(False)
        for i in range(3):
            grid.rowconfigure(i, weight=1, uniform="rows")
            grid.columnconfigure(i, weight=1, uniform="columns")

        for i in range(9):
            cell = tk.Button(
                grid, bg="white", activebackground="#E5EFFF",
                font=("Segoe UI", 42, "bold"), relief="flat", borderwidth=0,
                command=lambda index=i: self.human_move(index)
            )
            cell.grid(row=i // 3, column=i % 3, sticky="nsew", padx=3, pady=3)
            self.cells.append(cell)

        controls = tk.Frame(root, bg=BACKGROUND)
        controls.pack(fill="x", padx=40, pady=(16, 28))
        for i in range(2):
            controls.columnconfigure(i, weight=1, uniform="controls")
        tk.Button(controls, text="New Game", command=self.new_game,
                  bg=BLUE, fg="white", relief="flat", font=("Segoe UI", 11),
                  pady=6).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        tk.Button(controls, text="Reset Score", command=self.reset_score,
                  bg="white", fg=DARK, relief="flat", font=("Segoe UI", 11),
                  pady=6).grid(row=0, column=1, sticky="ew", padx=(6, 0))

    def human_move(self, index: int):
        if self.pending_move is not None or not make_move(self.board, index, "X"):
            return

        self.cells[index].config(text="X", disabledforeground=BLUE)
        for cell in self.cells:
            cell.config(state="disabled")

        if not self.round_finished():
            self.status.config(text="AI thinking...", fg=CORAL)
            self.pending_move = self.root.after(350, self.ai_move)

    def ai_move(self):
        self.pending_move = None
        index = find_best_move(self.board)
        if index is None:
            return

        make_move(self.board, index, "O")
        self.cells[index].config(text="O", disabledforeground=CORAL)

        if not self.round_finished():
            self.status.config(text="Your turn (X)", fg=BLUE)
            for i, cell in enumerate(self.cells):
                if self.board[i] == "":
                    cell.config(state="normal")

    def round_finished(self) -> bool:
        """Record the result after a successful move."""
        winner = get_winner(self.board)
        if winner:
            result = winner
            message = "You win!" if winner == "X" else "AI wins!"
            for index in get_winning_line(self.board):
                self.cells[index].config(bg=GREEN)
        elif is_draw(self.board):
            result = "Draw"
            message = "It's a draw!"
        else:
            return False

        self.status.config(text=message, fg=DARK)
        self.scores[result] += 1
        self.score_labels[result].config(text=self.scores[result])
        return True

    def new_game(self):
        # A move scheduled in the previous round must not reach the new board.
        if self.pending_move is not None:
            self.root.after_cancel(self.pending_move)
            self.pending_move = None

        self.board = create_board()
        for cell in self.cells:
            cell.config(text="", bg="white", state="normal")
        self.status.config(text="Your turn (X)", fg=BLUE)

    def reset_score(self):
        for key in self.scores:
            self.scores[key] = 0
            self.score_labels[key].config(text=0)
        self.new_game()
