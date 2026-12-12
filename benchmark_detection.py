"""Run automatic detection and save outlines for visual review."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.board_detection import detect_board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path("data/chess_photos")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/current"))
    args = parser.parse_args()
    files = sorted(args.folder.glob("*.jpg"))
    if not files:
        parser.error("No JPG photos found")
    args.output.mkdir(parents=True, exist_ok=True)
    tiles = []
    detected = 0
    with (args.output / "results.jsonl").open("w") as log:
        for path in files:
            photo = cv2.imread(str(path))
            if photo is None:
                parser.error(f"Unreadable photo {path}")
            start = perf_counter()
            corners = detect_board(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
            record = {
                "file": str(path),
                "corners": None,
                "seconds": perf_counter() - start,
            }
            color = (50, 70, 255)
            if corners is not None:
                detected += 1
                record["corners"] = corners.tolist()
                color = (40, 255, 60)
                cv2.polylines(
                    photo,
                    [corners.round().astype(np.int32)],
                    True,
                    color,
                    max(1, photo.shape[1] // 160),
                )
            print(json.dumps(record), file=log)
            tile = np.zeros((160, 200, 3), np.uint8)
            h, w = photo.shape[:2]
            scale = min(200 / w, 136 / h)
            thumb = cv2.resize(
                photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            tile[: thumb.shape[0], : thumb.shape[1]] = thumb
            cv2.putText(
                tile, path.stem, (5, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color
            )
            tiles.append(tile)
    tiles.extend([np.zeros_like(tiles[0])] * (-len(tiles) % 5))
    sheet = np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)])
    if not cv2.imwrite(str(args.output / "review.jpg"), sheet):
        raise OSError("Could not save review sheet")
    print(
        f"Returned corners on {detected}/{len(files)} ({detected / len(files):.1%}). "
        "Review green outlines for correctness. Red labels indicate misses."
    )


if __name__ == "__main__":
    main()
