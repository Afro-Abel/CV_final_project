"""Evaluate automatic recognition with known orientation on ChessReD2K."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from evaluate_detection import overlap
from recognize import recognize
from src.classifier import load_model, predict_squares
from src.grid_extraction import SQUARES
from src.reconstruction import board_to_fen

DATA = Path("data/chessred2k")
MODEL = Path("models/chess_classifier.pth")


def examples(folder):
    data = json.loads((folder / "annotations.json").read_text())
    ids = set(data["splits"]["chessred2k"]["test"]["image_ids"])
    corners = {c["image_id"]: c["corners"] for c in data["annotations"]["corners"]}
    pieces = defaultdict(dict)
    for p in data["annotations"]["pieces"]:
        if p["image_id"] in ids:
            pieces[p["image_id"]][p["chessboard_position"]] = "PRNBQKprnbqk."[
                p["category_id"]
            ]
    for im in data["images"]:
        i = im["id"]
        if i in ids:
            path = folder / im["file_name"]
            if not path.exists():
                path = folder / im["path"]
            truth = np.float32(
                [
                    corners[i][k]
                    for k in ("top_left", "top_right", "bottom_right", "bottom_left")
                ]
            )
            yield path, im["game_id"], truth, [pieces[i].get(s, ".") for s in SQUARES]


def score(example, predictor):
    path, game, truth, expected = example
    photo = cv2.imread(str(path))
    if photo is None:
        raise OSError(f"Cannot read {path}")
    rgb = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
    # Supply only the quarter turn. The corner coordinates never enter recognition.
    rotation = int(truth.sum(axis=1).argmin()) * 90
    row = {
        "image": path.name,
        "game": game,
        "rotation": rotation,
        "iou": 0.0,
        "correct": 0,
        "expected": board_to_fen([expected[j : j + 8] for j in range(0, 64, 8)]),
        "predicted": "",
        "errors": "",
    }
    try:
        result, _ = recognize(rgb, predictor, rotation)
    except ValueError as error:
        if not str(error).startswith(("Board not detected", "Corner coordinates must")):
            raise
        row["errors"] = str(error)
        return row
    pred = [piece for rank in result["board"] for piece in rank]
    differences = [
        f"{sq} {a}>{b}"
        for sq, a, b in zip(SQUARES, expected, pred, strict=True)
        if a != b
    ]
    row.update(
        iou=overlap(np.float32(result["corners"]), truth),
        correct=64 - len(differences),
        predicted=result["fen_piece_placement"],
        errors=", ".join(differences),
    )
    return row


def report(rows, output):
    rows.sort(key=lambda r: r["image"])
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for game in sorted({r["game"] for r in rows}) + [None]:
        group = [r for r in rows if game is None or r["game"] == game]
        n = len(group)
        print(game if game is not None else "Overall", n, "photos")
        for name, count, total in [
            ("IoU >= 0.90", sum(r["iou"] >= 0.90 for r in group), n),
            ("Squares", sum(r["correct"] for r in group), 64 * n),
            ("Exact boards", sum(r["correct"] == 64 for r in group), n),
        ]:
            print(f"  {name} {count}/{total} ({count / total:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch annotations and missing test photos from 4TU using curl",
    )
    args = parser.parse_args()
    if args.download:
        from download_chessred import download

        if not (DATA / "annotations.json").exists():
            download(DATA, set())
        download(
            DATA, {case[0].name for case in examples(DATA) if not case[0].exists()}
        )
    cases = list(examples(DATA))
    if len(cases) != 306 or len({c[0].name for c in cases}) != 306:
        raise ValueError("Expected 306 unique test photos")
    model = load_model(MODEL)
    rows = []
    for number, case in enumerate(cases, 1):
        rows.append(score(case, lambda crops: predict_squares(model, crops)))
        if number % 10 == 0:
            print(f"Scored {number}/{len(cases)}", flush=True)
    report(rows, Path("outputs/end-to-end/scores.csv"))
