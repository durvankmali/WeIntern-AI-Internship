"""Start the Tic-Tac-Toe game."""

import tkinter as tk

from .gui import TicTacToe


def main():
    root = tk.Tk()
    TicTacToe(root)
    root.mainloop()


if __name__ == "__main__":
    main()
