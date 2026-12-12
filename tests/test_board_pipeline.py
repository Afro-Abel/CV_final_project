import unittest

try:
    import cv2
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest(
        "Install requirements-board.txt for vision tests"
    ) from error

from src.board_detection import detect_board
from src.grid_extraction import SQUARES, extract_squares
from src.perspective import rectify_board


class BoardTests(unittest.TestCase):
    def test_oblique_board(self):
        board = np.kron(np.indices((8, 8)).sum(axis=0) % 2, np.ones((60, 60)))
        board = (board * 190 + 30).astype(np.uint8)
        expected = np.float32([[130, 65], [550, 95], [640, 525], [55, 540]])
        transform = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [480, 0], [480, 480], [0, 480]]), expected
        )
        photo = cv2.warpPerspective(board, transform, (700, 600), borderValue=120)
        corners = detect_board(cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB))
        self.assertIsNotNone(corners)
        np.testing.assert_allclose(corners, expected, atol=4)
        result = rectify_board(photo, corners)
        self.assertEqual(result.shape, (800, 800))
        np.testing.assert_array_equal(result[50::100, 50::100], board[30::60, 30::60])

    def test_plain_rectangle(self):
        image = np.zeros((320, 320), np.uint8)
        image[20:300, 20:300] = 220
        self.assertIsNone(detect_board(image))

    def test_rotation_and_order(self):
        board = np.arange(64, dtype=np.uint8).reshape(8, 8)
        corners = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]) - 0.5
        rotated = rectify_board(board, corners, 8, 90)
        crops = dict(zip(SQUARES, extract_squares(rotated)))
        self.assertEqual(len(crops), 64)
        self.assertEqual(crops["a8"].item(), 56)
        self.assertEqual(crops["h1"].item(), 7)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            extract_squares(np.zeros((80, 81)))
        with self.assertRaises(ValueError):
            rectify_board(np.zeros((80, 80)), np.zeros((4, 2)))

    def test_partial_grid_with_missing_lines(self):
        from src.board_detection import _line_grids

        edges = np.zeros((600, 600), np.uint8)
        for i in range(9):
            pos = 60 + 60 * i
            if i != 2:
                cv2.line(edges, (60, pos), (540, pos), 255)
            if i != 5:
                cv2.line(edges, (pos, 60), (pos, 540), 255)
        expected = np.float32([[60, 60], [540, 60], [540, 540], [60, 540]])
        self.assertTrue(
            any(
                p is not None and np.allclose(p, expected, atol=5)
                for p in _line_grids(edges)
            )
        )

    def test_labeled_board_overlap(self):
        from evaluate_detection import overlap

        board = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
        self.assertEqual(overlap(None, board), 0)
        self.assertAlmostEqual(overlap(np.roll(board, 2, axis=0), board), 1)
        self.assertAlmostEqual(overlap(board + np.float32([1, 0]), board), 7 / 9)
        self.assertEqual(overlap(board + 10, board), 0)

    def test_rotated_board_with_frame(self):
        from evaluate_detection import overlap

        cells = np.indices((8, 8)).sum(axis=0) % 2
        board = np.full((360, 360, 3), 212, np.uint8)
        board[20:340, 20:340] = np.kron(cells, np.ones((40, 40)))[:, :, None] * 190 + 35
        for x in range(40, 340, 40):
            cv2.circle(board, (x, 40), 14, (15, 15, 15), -1)
        frame = np.float32([[55, 270], [320, 55], [575, 220], [315, 510]])
        matrix = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [360, 0], [360, 360], [0, 360]]), frame
        )
        photo = cv2.warpPerspective(
            board, matrix, (640, 560), borderValue=(165, 95, 50)
        )
        area = np.float32([[[20, 20], [340, 20], [340, 340], [20, 340]]])
        truth = cv2.perspectiveTransform(area, matrix)[0]
        self.assertGreater(overlap(detect_board(photo), truth), 0.95)

    def test_out_of_bounds_cli_does_not_write_crops(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from prepare_board import main

        with TemporaryDirectory() as folder:
            path = Path(folder) / "photo.png"
            cv2.imwrite(str(path), np.zeros((100, 200, 3), np.uint8))
            argv = [
                "prepare_board.py",
                str(path),
                "--output",
                folder,
                "--corners",
                "0",
                "0",
                "180",
                "0",
                "180",
                "100",
                "0",
                "100",
            ]
            with (
                patch("sys.argv", argv),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("inside the input image", errors.getvalue())
            self.assertFalse((path.parent / "squares").exists())

    def test_manual_reset_scale_and_cancel(self):
        from unittest.mock import patch

        from prepare_board import select_corners

        clicks = iter([(40, 20), (10, 10), (90, 10), (90, 70), (10, 70)])

        def register(title, callback):
            def click(delay):
                x, y = next(clicks)
                callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                return ord("r") if x == 40 else -1

            window.waitKey.side_effect = click

        with patch("prepare_board.cv2", wraps=cv2) as window:
            window.namedWindow.return_value = window.imshow.return_value = None
            window.destroyAllWindows.return_value = None
            window.setMouseCallback.side_effect = register
            window.getWindowProperty.return_value = 1
            window.EVENT_LBUTTONDOWN = cv2.EVENT_LBUTTONDOWN
            photo = np.zeros((200, 2000, 3), np.uint8)
            np.testing.assert_array_equal(
                select_corners(photo), [[20, 20], [180, 20], [180, 140], [20, 140]]
            )
            window.setMouseCallback.side_effect = None
            window.setMouseCallback.return_value = None
            window.waitKey.side_effect = None
            window.waitKey.return_value = 27
            with self.assertRaises(SystemExit):
                select_corners(photo)
            self.assertEqual(window.destroyAllWindows.call_count, 2)
