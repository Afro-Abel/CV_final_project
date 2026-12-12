"""Score a fixed, game-balanced sample from the official ChessReD2K splits."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.board_detection import detect_board


def sample(data, cohort="baseline"):
    split = "val" if cohort == "validation" else "test"
    ids = set(data["splits"]["chessred2k"][split]["image_ids"])
    labels = {r["image_id"]: r["corners"] for r in data["annotations"]["corners"]}
    for game in (6, 47, 58) if split == "val" else (0, 33, 76):
        images = [
            im for im in data["images"] if im["game_id"] == game and im["id"] in ids
        ]
        original = [round(k * (len(images) - 1) / 9) for k in range(10)]
        if cohort == "fresh":
            images = [im for j, im in enumerate(images) if j not in original]
        indices = (
            original
            if cohort == "baseline"
            else [round((k + 0.5) * len(images) / 10) for k in range(10)]
        )
        for index in indices:
            im = images[index]
            points = np.float32(list(labels[im["id"]].values()))
            yield im, cv2.convexHull(points).reshape(4, 2)


def overlap(pred, truth):
    if pred is None:
        return 0.0
    shared, _ = cv2.intersectConvexConvex(pred, truth)
    return shared / (cv2.contourArea(pred) + cv2.contourArea(truth) - shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("data/chessred2k"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--cohort", choices=["baseline", "validation", "fresh"], default="baseline"
    )
    parser.add_argument(
        "--original", action="store_true", help="Disable the revised frame detector"
    )
    args = parser.parse_args()
    version = "original-" if args.original else "phase3-"
    args.output = args.output or Path("outputs") / (version + args.cohort)
    data = json.loads((args.folder / "annotations.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    for im, truth in sample(data, args.cohort):
        path = args.folder / im["path"]
        if not path.exists():
            path = args.folder / im["file_name"]
        photo = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if photo is None or photo.shape[:2] != (im["height"], im["width"]):
            raise ValueError(f"Missing or incorrectly sized image {path}")
        pred = detect_board(
            cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), use_frame=not args.original
        )
        score = overlap(pred, truth)
        rows.append((path.name, im["camera"], pred is not None, score, score >= 0.90))
        for points, color in [(truth, (255, 200, 0)), (pred, (0, 255, 0))]:
            if points is not None:
                cv2.polylines(photo, [points.round().astype(np.int32)], True, color, 20)
        tile = cv2.resize(photo, (190, 190), interpolation=cv2.INTER_AREA)
        label = f"{score:.3f}" if pred is not None else "miss"
        cv2.rectangle(tile, (0, 170), (190, 190), (0, 0, 0), -1)
        cv2.putText(tile, f"{path.stem} {label}", (3, 185), 0, 0.43, (255, 255, 255), 1)
        tiles.append(tile)
    with (args.output / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "camera", "detected", "iou", "success"])
        writer.writerows(rows)
    sheet = np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)])
    if not cv2.imwrite(str(args.output / "review.jpg"), sheet):
        raise OSError("Failed to save review sheet")
    for i in range(0, len(rows), 10):
        group = rows[i : i + 10]
        print(
            group[0][1],
            sum(r[2] for r in group),
            "returned,",
            sum(r[4] for r in group),
            "passed",
        )


if __name__ == "__main__":
    main()
