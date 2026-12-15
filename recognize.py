"""Recognize a chess position from a photograph and a classifier checkpoint."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from prepare_board import select_corners
from src.board_detection import detect_board
from src.grid_extraction import SQUARES, extract_squares
from src.perspective import rectify_board
from src.reconstruction import board_to_fen, reconstruct_board
from src.visualization import render_board


def recognize(image, predictor, rotation, corners=None):
    """Process an RGB image with a callable returning (class IDs, confidences)."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    automatic = corners is None
    if automatic:
        corners = detect_board(image)
        if corners is None:
            raise ValueError("Board not detected. Retry with --manual or --corners.")
    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Expected four finite (x, y) corners")
    if (corners < 0).any() or (corners >= np.array(image.shape[1::-1])).any():
        raise ValueError("Corner coordinates must fall inside the input image")
    rectified = rectify_board(image, corners, rotation=rotation)
    crops = extract_squares(rectified)
    predictions, confidences = predictor(crops)
    predictions = list(predictions)
    board = reconstruct_board(predictions)
    if confidences is not None:
        confidences = list(confidences)
        if len(confidences) != 64 or any(
            not isinstance(c, (int, float)) or isinstance(c, bool)
            or not math.isfinite(c) or not 0 <= c <= 1 for c in confidences
        ):
            raise ValueError("Classifier must return 64 confidence scores between 0 and 1")
    return {
        "automatic_detection": automatic, "corners": corners.tolist(),
        "rotation": rotation, "square_order": list(SQUARES),
        "predictions": predictions, "confidences": confidences,
        "board": board, "fen_piece_placement": board_to_fen(board),
    }, rectified


def comparison_image(photo, board):
    """Make an image showing the original photograph next to the predicted board."""
    height = 640
    width = max(1, round(photo.shape[1] * height / photo.shape[0]))
    preview = cv2.resize(photo, (width, height))
    canvas = np.full((height, height, 3), 255, dtype=np.uint8)
    colors = ((230, 226, 210), (124, 153, 119))
    for row in range(8):
        for col in range(8):
            x, y = col * 80, row * 80
            canvas[y:y + 80, x:x + 80] = colors[(row + col) % 2]
            symbol = board[row][col]
            if symbol != ".":
                # Uppercase letters denote white pieces; lowercase denote black.
                cv2.putText(canvas, symbol, (x + 23, y + 55), cv2.FONT_HERSHEY_SIMPLEX,
                            1.4, (20, 20, 20), 2, cv2.LINE_AA)
    return np.hstack((preview, canvas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Photograph of a chessboard")
    parser.add_argument("--rotate", type=int, required=True, choices=(0, 90, 180, 270),
                        help="Clockwise correction needed to place a8 at the top left")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Kevin's trained classifier checkpoint")
    source.add_argument("--predictions", type=Path, help="JSON list of 64 mock class IDs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true", help="Select corners in a desktop window")
    mode.add_argument("--corners", type=float, nargs=8, metavar="XY", help="Four clockwise corner coordinates starting at the screen's top left")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; choose a new directory to preserve its contents")
    photo = cv2.imread(str(args.image))
    if photo is None:
        parser.error(f"Cannot read image: {args.image}")
    try:
        if args.predictions:
            with args.predictions.open(encoding="utf-8") as file:
                labels = json.load(file)
            if not isinstance(labels, list):
                raise ValueError("Predictions JSON must be a list of 64 class IDs")
            predictor = lambda crops: (labels, None)
            source_name = "mock predictions"
        else:
            if not args.model.is_file():
                raise ValueError(f"Model checkpoint not found: {args.model}")
            try:
                from src.classifier import load_model, predict_squares
            except ImportError as error:
                raise ValueError("Classifier code or dependencies are missing. Integrate Kevin's classifier branch and install its requirements.") from error
            model = load_model(args.model)
            predictor = lambda crops: predict_squares(model, crops)
            source_name = "classifier checkpoint"
        corners = select_corners(photo) if args.manual else (
            np.array(args.corners, dtype=np.float32).reshape(4, 2) if args.corners else None
        )
        rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
        result, rectified = recognize(rgb, predictor, args.rotate, corners)
        result["prediction_source"] = source_name
        args.output.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(args.output / "rectified.png"), cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR)):
            raise OSError("Could not save rectified image")
        comparison = comparison_image(photo, result["board"])
        if not cv2.imwrite(str(args.output / "comparison.png"), comparison):
            raise OSError("Could not save comparison image")
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(render_board(result["board"]))
    print(f"\nFEN piece placement: {result['fen_piece_placement']}")
    print(f"Prediction source: {source_name}; check orientation and detection. Results saved to {args.output}")


if __name__ == "__main__":
    main()
