"""Tests for the computer's move selection and Minimax scores."""

import unittest

from src.minimax import find_best_move, minimax


class TestMinimax(unittest.TestCase):
    def test_take_immediate_win(self):
        board = ["X", "O", "X", "X", "O", "", "", "", ""]
        self.assertEqual(find_best_move(board), 7)

    def test_block_human_win(self):
        board = ["X", "X", "", "", "O", "", "", "", ""]
        self.assertEqual(find_best_move(board), 2)

    def test_win_before_blocking(self):
        board = ["X", "X", "", "O", "O", "", "X", "", ""]
        self.assertEqual(find_best_move(board), 5)

    def test_prefer_faster_win(self):
        # Position 5 wins later, but position 7 wins immediately.
        board = ["X", "", "", "X", "X", "", "O", "", "O"]
        self.assertEqual(find_best_move(board), 7)

    def test_prevent_fork(self):
        # With X in opposite corners, O needs to play an edge.
        board = ["X", "", "", "", "O", "", "", "", "X"]
        self.assertIn(find_best_move(board), (1, 3, 5, 7))

    def test_corner_opening(self):
        board = ["X", "", "", "", "", "", "", "", ""]
        self.assertEqual(find_best_move(board), 4)

    def test_center_opening(self):
        board = ["", "", "", "", "X", "", "", "", ""]
        self.assertIn(find_best_move(board), (0, 2, 6, 8))

    def test_choose_draw_over_loss(self):
        board = ["X", "O", "", "X", "O", "X", "", "X", "O"]
        self.assertEqual(find_best_move(board), 6)
        self.assertEqual(minimax(board, 0, True), 0)

    def test_no_move_on_human_turn(self):
        board = ["X", "", "", "", "O", "", "", "", ""]
        self.assertIsNone(find_best_move(board))

    def test_no_move_after_win(self):
        board = ["X", "X", "X", "O", "O", "", "", "", ""]
        self.assertIsNone(find_best_move(board))

    def test_full_board_draw(self):
        board = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]
        self.assertIsNone(find_best_move(board))
        self.assertEqual(minimax(board, 4, True), 0)

    def test_ai_win_score(self):
        board = ["X", "X", "O", "X", "O", "", "O", "", ""]
        self.assertEqual(minimax(board, 3, False), 7)

    def test_human_win_score(self):
        board = ["X", "X", "X", "O", "O", "", "", "", ""]
        self.assertEqual(minimax(board, 2, True), -8)

    def test_human_chooses_winning_reply(self):
        board = ["X", "O", "O", "X", "O", "X", "", "X", ""]
        self.assertEqual(minimax(board, 1, False), -8)

    def test_best_move_leaves_board_unchanged(self):
        board = ["X", "", "", "", "O", "", "", "", "X"]
        original = board.copy()
        find_best_move(board)
        self.assertEqual(board, original)

    def test_minimax_restores_board(self):
        board = ["X", "O", "", "", "X", "", "", "", ""]
        original = board.copy()
        minimax(board, 0, True)
        self.assertEqual(board, original)


if __name__ == "__main__":
    unittest.main()
