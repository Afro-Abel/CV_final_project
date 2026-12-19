import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np

    from evaluate_pipeline import score
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "torch", "torchvision", "cv2"}:
        raise
    raise unittest.SkipTest("Install requirements-classifier.txt") from exc


class PipelineEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.screen = np.float32([[10, 10], [90, 10], [90, 90], [10, 90]])
        self.example = (
            Path("image.jpg"),
            0,
            np.roll(self.screen, -1, axis=0),
            ["."] * 64,
        )

    @patch("evaluate_pipeline.cv2.imread")
    @patch("recognize.detect_board", return_value=None)
    def test_missing_detection_counts_as_zero(self, detect, read):
        read.return_value = np.zeros((100, 100, 3), np.uint8)
        row = score(self.example, None)
        self.assertEqual(row["correct"], 0)
        self.assertEqual(row["predicted"], "")
        self.assertEqual(row["iou"], 0)

    @patch("evaluate_pipeline.cv2.imread")
    @patch("recognize.detect_board")
    def test_rotation_and_wrong_piece(self, detect, read):
        read.return_value = np.zeros((100, 100, 3), np.uint8)
        detect.return_value = self.screen
        row = score(self.example, lambda crops: ([1] + [0] * 63, None))
        self.assertEqual(row["rotation"], 270)
        self.assertEqual(row["correct"], 63)
        self.assertEqual(row["errors"], "a8 .>P")
        self.assertEqual(row["iou"], 1)
