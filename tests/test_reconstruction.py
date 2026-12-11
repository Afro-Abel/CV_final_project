import unittest

from main import STARTING_POSITION
from src.reconstruction import board_to_fen, reconstruct_board
from src.visualization import render_board


class ReconstructionTests(unittest.TestCase):
    def test_starting_position(self):
        board = reconstruct_board(STARTING_POSITION)
        self.assertEqual(board[0], list("rnbqkbnr"))
        self.assertEqual(board[-1], list("RNBQKBNR"))
        self.assertEqual(board_to_fen(board), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")

    def test_empty_and_mixed_ranks(self):
        board = reconstruct_board([0] * 64)
        board[0] = list(".P..k..R")
        self.assertEqual(board_to_fen(board), "1P2k2R/8/8/8/8/8/8/8")
        self.assertIn("8  . P . . k . . R", render_board(board))

    def test_invalid_predictions(self):
        for predictions in ([0] * 63, [0] * 63 + [13], [0] * 63 + [True], [0] * 63 + ["1"]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                reconstruct_board(predictions)

    def test_invalid_boards(self):
        for board in ([["."] * 8] * 7, [["."] * 8] * 7 + [["x"] * 8]):
            with self.subTest(board=board), self.assertRaises(ValueError):
                board_to_fen(board)


if __name__ == "__main__":
    unittest.main()
