# End-to-end chess recognition on ChessReD2K

The integrated application ran on the 306 photographs in the official ChessReD2K test split. The detector found the playing area, the trained ResNet-18 labeled each crop, and the application reconstructed the FEN piece-placement field.

| Game | Localization at IoU ≥ 0.90 | Correct squares | Exact positions |
|---|---:|---:|---:|
| 0 | 99/103 (96.12%) | 6,230/6,592 (94.51%) | 86/103 (83.50%) |
| 33 | 101/103 (98.06%) | 6,478/6,592 (98.27%) | 93/103 (90.29%) |
| 76 | 97/100 (97.00%) | 6,251/6,400 (97.67%) | 90/100 (90.00%) |
| Overall | 297/306 (97.06%) | 18,959/19,584 (96.81%) | 269/306 (87.91%) |

[Per-photo scores and predicted positions](end-to-end.csv)

## Scoring and limitations

The application returned no position for 5 photographs. Each counted as 64 incorrect squares and one failed board. Another 4 returned corners below the localization threshold. Their predictions were scored as returned. An exact position requires all 64 squares to match.

The application requires a user-provided rotation. We simulated that input by selecting the annotated corner with the smallest x + y and applying the corresponding clockwise quarter-turn. No labeled corner coordinates or piece labels were supplied to the detector or classifier. On diagonal boards the predicted and annotated corners can disagree about which vertex comes first. We applied no corrections after inference.

These photographs cover only three games. Earlier detector work inspected a subset of test frames. The full split includes those frames and is not an entirely new benchmark. The classifier-only evaluation used labeled corners and JPEG-encoded boards, so differences cannot be attributed to detection alone.

## Reproduction

Install requirements-classifier.txt and run `python evaluate_pipeline.py --download` from the repository root with curl available. This uses the [ChessReD2K dataset](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f) and models/chess_classifier.pth. Omit --download if the files are already present. Per-photo results are written to outputs/end-to-end/scores.csv.
