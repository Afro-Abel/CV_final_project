"""Evaluate a JSON file of labeled boards and predictions."""

import argparse
import json
from pathlib import Path

from src.evaluate import evaluate_boards, format_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate predictions against ground-truth boards.")
    parser.add_argument("boards", type=Path, help="JSON file containing a list of board records")
    args = parser.parse_args()
    try:
        with args.boards.open(encoding="utf-8") as file:
            boards = json.load(file)
        print(format_report(evaluate_boards(boards)))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
