"""Demonstrate reconstruction using mock or supplied classifier predictions."""

import argparse
import json
from pathlib import Path

from src.reconstruction import board_to_fen, reconstruct_board
from src.visualization import render_board

# Standard starting position in the README's 13-class convention.
STARTING_POSITION = [10, 8, 9, 11, 12, 9, 8, 10] + [7] * 8 + [0] * 32 + [1] * 8 + [4, 2, 3, 5, 6, 3, 2, 4]


def main():
    parser = argparse.ArgumentParser(description="Reconstruct a board from mock classifier predictions.")
    parser.add_argument("--predictions", type=Path, help="JSON file containing 64 class IDs ordered a8 to h1; defaults to the starting position")
    args = parser.parse_args()

    try:
        if args.predictions:
            with args.predictions.open(encoding="utf-8") as file:
                predictions = json.load(file)
            if not isinstance(predictions, list):
                raise ValueError("Predictions JSON must be a list")
        else:
            predictions = STARTING_POSITION
        board = reconstruct_board(predictions)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")

    print(render_board(board))
    print(f"\nFEN piece placement: {board_to_fen(board)}")


if __name__ == "__main__":
    main()
