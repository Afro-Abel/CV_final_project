"""Prepare a chessboard photo for classification."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.board_detection import detect_board
from src.grid_extraction import SQUARES, extract_squares
from src.perspective import rectify_board


def select_corners(image: np.ndarray) -> np.ndarray:
    """Collect four clockwise clicks and map them back to source pixels."""
    scale = min(1, 1000 / max(image.shape[:2]))
    preview = cv2.resize(image, None, fx=scale, fy=scale)
    title = "Click TL, TR, BR, BL | R reset | Esc cancel"
    points = []

    def click(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while len(points) < 4:
            frame = preview.copy()
            for point in points:
                cv2.circle(frame, point, 5, (0, 255, 0), -1)
            cv2.imshow(title, frame)
            key = cv2.waitKey(30)
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit("Selection cancelled")
            if key == ord("r"):
                points.clear()
    finally:
        cv2.destroyAllWindows()
    return np.float32(points) / scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true")
    mode.add_argument("--corners", type=float, nargs=8, metavar="XY")
    args = parser.parse_args()
    photo = cv2.imread(str(args.image))
    if photo is None:
        parser.error("Cannot read image")
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    if args.manual:
        corners = select_corners(photo)
    elif args.corners:
        corners = np.float32(args.corners).reshape(4, 2)
    else:
        corners = detect_board(rgb)
        if corners is None:
            parser.error("Board not detected. Retry with --manual or --corners.")
    if args.corners and (
        (corners < 0).any() or (corners >= np.array(photo.shape[1::-1])).any()
    ):
        parser.error("Corner coordinates must fall inside the input image")
    try:
        board = rectify_board(rgb, corners, rotation=args.rotate)
    except ValueError as error:
        parser.error(str(error))

    out = args.output
    (out / "squares").mkdir(parents=True, exist_ok=True)

    def save(name, image):
        if not cv2.imwrite(str(out / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Cannot write {name}")

    for name, crop in zip(SQUARES, extract_squares(board)):
        save(f"squares/{name}.png", crop)
    save("board.png", board)
    cv2.polylines(
        rgb, [corners.astype(np.int32)], True, (0, 255, 0), max(2, len(rgb) // 300)
    )
    save("outline.jpg", rgb)
    for pos in range(100, 800, 100):
        board[pos - 1 : pos + 1, :] = board[:, pos - 1 : pos + 1] = (0, 210, 150)
    save("grid.png", board)
    metadata = {
        "automatic": not (args.manual or args.corners),
        "corners": corners.tolist(),
        "rotation": args.rotate,
        "squares": SQUARES,
    }
    (out / "board.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved 64 squares and previews to {out}. Check grid.png and orientation.")


if __name__ == "__main__":
    main()
