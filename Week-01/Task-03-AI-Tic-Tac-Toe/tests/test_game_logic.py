"""Tests for Tic-Tac-Toe moves and game results."""

import unittest

from src.game_logic import (
    available_moves,
    create_board,
    get_winner,
    get_winning_line,
    is_draw,
    is_game_over,
    make_move,
)


class TestGameLogic(unittest.TestCase):
    def setUp(self):
        self.board = create_board()

    def test_new_board(self):
        self.assertEqual(self.board, [""] * 9)
        self.assertEqual(available_moves(self.board), list(range(9)))
        self.assertIsNone(get_winning_line(self.board))

    def test_new_boards_are_independent(self):
        other_board = create_board()
        make_move(self.board, 0, "X")
        self.assertEqual(other_board[0], "")

    def test_valid_moves(self):
        self.assertTrue(make_move(self.board, 0, "X"))
        self.assertTrue(make_move(self.board, 4, "O"))
        self.assertEqual(self.board, ["X", "", "", "", "O", "", "", "", ""])

    def test_available_moves(self):
        make_move(self.board, 0, "X")
        make_move(self.board, 4, "O")
        self.assertEqual(available_moves(self.board), [1, 2, 3, 5, 6, 7, 8])

    def test_x_starts(self):
        self.assertFalse(make_move(self.board, 0, "O"))
        self.assertEqual(self.board[0], "")

    def test_same_player_cannot_move_twice(self):
        make_move(self.board, 0, "X")
        self.assertFalse(make_move(self.board, 1, "X"))
        self.assertEqual(self.board[1], "")

    def test_occupied_cell(self):
        make_move(self.board, 4, "X")
        self.assertFalse(make_move(self.board, 4, "O"))
        self.assertEqual(self.board[4], "X")

    def test_out_of_range_positions(self):
        for position in (-1, 9):
            with self.subTest(position=position):
                self.assertFalse(make_move(self.board, position, "X"))
                self.assertEqual(self.board, [""] * 9)

    def test_invalid_position_types(self):
        for position in ("2", 2.0, True, None):
            with self.subTest(position=position):
                self.assertFalse(make_move(self.board, position, "X"))
                self.assertEqual(self.board, [""] * 9)

    def test_invalid_symbol(self):
        self.assertFalse(make_move(self.board, 0, "Z"))
        self.assertEqual(self.board[0], "")

    def test_unfinished_game(self):
        board = ["X", "O", "X", "", "O", "", "", "", ""]
        self.assertIsNone(get_winner(board))
        self.assertIsNone(get_winning_line(board))
        self.assertFalse(is_draw(board))
        self.assertFalse(is_game_over(board))

    def test_all_winning_lines(self):
        # Use independent examples so a missing line in the game rules is caught.
        cases = [
            ("XXXOO....", (0, 1, 2)),
            ("OO.XXX...", (3, 4, 5)),
            ("OO....XXX", (6, 7, 8)),
            ("XOOX..X..", (0, 3, 6)),
            ("OXO.X..X.", (1, 4, 7)),
            ("OOX..X..X", (2, 5, 8)),
            ("XOO.X...X", (0, 4, 8)),
            ("OOX.X.X..", (2, 4, 6)),
        ]
        for layout, line in cases:
            with self.subTest(line=line):
                board = ["" if cell == "." else cell for cell in layout]
                self.assertEqual(get_winning_line(board), line)
                self.assertEqual(get_winner(board), "X")
                self.assertTrue(is_game_over(board))
                self.assertFalse(is_draw(board))

    def test_o_wins(self):
        board = ["X", "X", "O", "X", "O", "", "O", "", ""]
        self.assertEqual(get_winner(board), "O")
        self.assertEqual(get_winning_line(board), (2, 4, 6))
        self.assertTrue(is_game_over(board))

    def test_draw(self):
        board = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]
        self.assertIsNone(get_winner(board))
        self.assertTrue(is_draw(board))
        self.assertTrue(is_game_over(board))
        self.assertEqual(available_moves(board), [])

    def test_last_move_wins_instead_of_draw(self):
        board = ["X", "O", "X", "O", "X", "O", "O", "X", ""]
        self.assertTrue(make_move(board, 8, "X"))
        self.assertEqual(get_winner(board), "X")
        self.assertFalse(is_draw(board))
        self.assertTrue(is_game_over(board))

    def test_no_moves_after_win(self):
        board = ["X", "X", "X", "O", "O", "", "", "", ""]
        original = board.copy()
        self.assertEqual(available_moves(board), [])
        self.assertFalse(make_move(board, 5, "O"))
        self.assertEqual(board, original)


if __name__ == "__main__":
    unittest.main()
