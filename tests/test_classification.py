"""Tests for the square classifier. Skipped when PyTorch is not installed."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed")

import cv2
import numpy as np

from src.classifier import NUM_CLASSES, build_model, load_model, predict_square, predict_squares, save_checkpoint
from src.dataset import load_dataset
from src.grid_extraction import SQUARES
from src.model_evaluation import confusion_matrix, most_confused, summarize
from src.reconstruction import CLASS_SYMBOLS
from src.train import augment, inverse_sqrt_class_weights


def random_squares(count, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (count, 100, 100, 3), dtype=np.uint8)


class ClassifierTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model(pretrained=False).eval()

    def test_output_has_one_score_per_class(self):
        with torch.no_grad():
            logits = self.model(torch.from_numpy(random_squares(4)))
        self.assertEqual(tuple(logits.shape), (4, NUM_CLASSES))

    def test_rejects_non_uint8_input(self):
        with self.assertRaises(ValueError):
            self.model(torch.rand(1, 100, 100, 3))

    def test_predict_square_returns_class_and_confidence(self):
        class_id, confidence = predict_square(self.model, random_squares(1)[0])
        self.assertIsInstance(class_id, int)
        self.assertTrue(0 <= class_id < NUM_CLASSES)
        self.assertTrue(0.0 <= confidence <= 1.0)

    def test_predict_squares_handles_a_full_board(self):
        class_ids, confidences = predict_squares(self.model, list(random_squares(64)))
        self.assertEqual(len(class_ids), 64)
        self.assertEqual(len(confidences), 64)

    def test_checkpoint_round_trip(self):
        squares = list(random_squares(3, seed=1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            save_checkpoint(self.model, path)
            loaded = load_model(path)
        self.assertEqual(predict_squares(self.model, squares)[0], predict_squares(loaded, squares)[0])


class TrainingHelpersTest(unittest.TestCase):
    def test_augment_keeps_shape_and_type(self):
        squares = torch.from_numpy(random_squares(8))
        out = augment(squares)
        self.assertEqual(out.shape, squares.shape)
        self.assertEqual(out.dtype, torch.uint8)

    def test_class_weights_favor_rare_classes(self):
        weights = inverse_sqrt_class_weights([0] * 100 + [5] * 4)
        self.assertGreater(weights[5], weights[0])
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)


class DatasetTest(unittest.TestCase):
    def test_squares_follow_label_order(self):
        board = np.zeros((800, 800, 3), np.uint8)
        for index in range(64):
            row, col = divmod(index, 8)
            board[row * 100 : (row + 1) * 100, col * 100 : (col + 1) * 100] = index * 3
        labels = [index % NUM_CLASSES for index in range(64)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "train").mkdir()
            cv2.imwrite(str(tmp / "train" / "board.png"), board)
            meta = {
                "settings": {"board_px": 800, "squares": list(SQUARES), "class_symbols": list(CLASS_SYMBOLS)},
                "boards": [{"file": "train/board.png", "split": "train", "labels": labels}],
            }
            (tmp / "labels.json").write_text(json.dumps(meta))
            data = load_dataset(tmp, "train")
        self.assertEqual(len(data), 64)
        for index in range(64):
            square, label = data[index]
            self.assertEqual(tuple(square.shape), (100, 100, 3))
            self.assertEqual(label, labels[index])
            self.assertEqual(int(square[50, 50, 0]), index * 3)


class MetricsTest(unittest.TestCase):
    def test_summary_counts_squares_and_boards(self):
        labels = np.zeros(128, np.int64)
        labels[:5] = 1
        predictions = labels.copy()
        predictions[70] = 2
        summary = summarize(labels, predictions)
        self.assertAlmostEqual(summary["square_accuracy"], 127 / 128)
        self.assertEqual(summary["board_accuracy"], 0.5)
        self.assertEqual(summary["boards_with_at_most_one_error"], 1.0)
        matrix = confusion_matrix(labels, predictions)
        self.assertEqual(matrix[0, 2], 1)
        self.assertEqual(matrix[1, 1], 5)
        self.assertEqual(most_confused(matrix)[0], (".", "N", 1))


if __name__ == "__main__":
    unittest.main()
