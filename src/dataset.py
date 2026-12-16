"""Square dataset built from the flattened ChessReD2K boards.

The boards and labels.json come from notebooks/02_make_board_dataset.ipynb.
Each board is cut with extract_squares, the same call the application makes,
and all squares of a split are kept in memory as uint8 RGB arrays.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .grid_extraction import SQUARES, extract_squares
from .reconstruction import CLASS_SYMBOLS


class SquareDataset(Dataset):
    """Squares and class IDs, 64 per board in SQUARES order (a8, b8, ..., h1)."""

    def __init__(self, squares, labels, boards):
        self.squares = squares    # uint8 array (N, 100, 100, 3), RGB
        self.labels = labels      # int64 array (N,)
        self.boards = boards      # one labels.json record per board

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.from_numpy(self.squares[index]), int(self.labels[index])


def load_dataset(data_dir, split):
    """Load every square of one split ('train', 'val' or 'test') into memory."""
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / "labels.json").read_text())
    settings = meta["settings"]
    if list(settings["squares"]) != list(SQUARES):
        raise ValueError("labels.json uses a different square order than extract_squares")
    if list(settings["class_symbols"]) != list(CLASS_SYMBOLS):
        raise ValueError("labels.json uses a different class mapping than src/reconstruction.py")

    boards = [board for board in meta["boards"] if board["split"] == split]
    if not boards:
        raise ValueError(f"No boards in split {split!r}")

    size = settings["board_px"] // 8
    squares = np.empty((64 * len(boards), size, size, 3), np.uint8)
    labels = np.empty(64 * len(boards), np.int64)
    for n, board in enumerate(boards):
        image = cv2.imread(str(data_dir / board["file"]))
        if image is None:
            raise FileNotFoundError(data_dir / board["file"])
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        squares[64 * n : 64 * (n + 1)] = np.stack(extract_squares(rgb))
        labels[64 * n : 64 * (n + 1)] = board["labels"]
    return SquareDataset(squares, labels, boards)
