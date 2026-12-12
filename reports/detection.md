# Board localization on ChessReD2K

## Revised detector

With a fixed polygon IoU threshold of 0.90, the revised detector passed
**30/30 fresh frames** versus 6/30 for the original detector on the same
images. Mean IoU was 0.987 and minimum IoU was 0.968. Each of three cameras
contributed ten frames. [Per-image comparison](phase3.csv)

| Sample | Original passes | Revised passes | Revised mean IoU |
|---|---:|---:|---:|
| Validation games 6, 47, 58 | 6/30 | 30/30 | 0.984 |
| Previously reviewed test frames | 2/30 | 30/30 | 0.986 |
| Fresh frames from test games 0, 33, 76 | 6/30 | 30/30 | 0.987 |

We used validation images for development. Two-scale contours from edges
and low-saturation masks gave 28/30 validation passes. Robust line fitting
along the frame sides corrected the last two failures. We intersect adjacent
sides and use a homography to rectify the frame, so no separate vanishing
point estimate is needed. Seven equally spaced gradient peaks per axis
locate the grid inside the frame. Checker contrast ranks candidates before
falling back to the original detector.

We froze the detector before scoring fresh frames. The 90 image IDs are
distinct, but fresh frames share games and camera setups with earlier test
frames. The sample exceeds the 95% target on these frames only. It cannot
establish a 95% rate on new board designs, backgrounds or camera setups.
A visible frame against a contrasting table favors this method. Localization
does not establish square orientation, classification or complete-board accuracy.

Run `.venv/bin/python evaluate_detection.py --cohort fresh` or replace
`fresh` with `validation` or `baseline` to select images. Each command uses
the current detector and writes to outputs/phase3-<cohort>/. Supply the
images in phase3.csv as described below. For fresh frames, first exclude
the original ten indices per game. For both validation and fresh frames,
select indices round((k + 0.5) × N / 10) in the remaining annotation order
for k = 0 through 9.

## Original detector

The original detector localized the playing area on **2 of 30 photos (6.7%)** using
a polygon intersection-over-union (IoU) threshold of 0.90. We selected this
threshold before running the detector. The project target is 95% successful
localization. This run falls short.

| Game and camera | Photos | No prediction | IoU below 0.90 with prediction | Passed |
|---|---:|---:|---:|---:|
| 0 · Huawei P40 Pro | 10 | 6 | 3 | 1 |
| 33 · Apple iPhone 12 | 10 | 10 | 0 | 0 |
| 76 · Samsung Galaxy S8 | 10 | 2 | 7 | 1 |
| Total | 30 | 18 | 10 | 2 |

We divided the intersection area of the predicted and annotated playing
quadrilaterals by their union area. Misses scored zero. Mean IoU was 0.305.
This metric ignores board orientation and piece identity. No manual fallback
was used. See [per-photo scores](chessred2k-baseline.csv).

## Interpretation

On the fixed-camera development set the detector returned 50 outlines in
50 attempts. That experiment lacked corner labels. Its return rate cannot
establish localization accuracy. On the independent sample the return rate
was 40%. Several outlines aligned with the internal pattern while extending
past one edge and excluding the opposite rank or file (e.g. G076_IMG011).
A one-square translation of an ideal square board gives IoU 7/9.
The repeating pattern can therefore support the wrong boundary. Rotated and
strongly foreshortened boards often produced no outline. Each camera appears
in only one sampled game, so camera, viewpoint and position effects cannot
be separated. The 30 frames represent three games, not 30 independent setups.

## Reproduction

Use Athanasios Masouris's [ChessReD dataset on 4TU](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
After [environment setup](../README.md#prepare-a-board-photograph), run
the following commands from the repository root. The downloader requires
curl. It uses byte ranges and a temporary sparse ZIP file with a logical
size of 4.68 GB. Photos and annotations stay in the ignored data/chessred2k/
directory. To download only the 30 fresh images, omit `--cohort all`.

```bash
python download_chessred.py --cohort all
python evaluate_detection.py --cohort fresh --original
python evaluate_detection.py --cohort fresh
```

The original and revised scores and review sheets go into separate
directories under outputs/ named original-fresh and phase3-fresh.
Cyan marks labels and green marks predictions. Repeat both evaluations
with `--cohort validation` or `--cohort baseline` for the other samples.
The cohort selects the images. The flag `--original` disables frame search
and retains the earlier intersection, contour and Hough detector.

Alternatively place annotations.json and the images/ tree from chessred2k.zip
under data/chessred2k/. The JPEGs named in phase3.csv can also sit directly
beside annotations.json. For the original test cohort, filter the official
image list to each game's ChessReD2K test IDs in annotation order and take
indices round(k × (N − 1) / 9) for k from 0 through 9.

The reported runs used Python 3.12, NumPy 2.5.5 and opencv-python 4.14.0.94.
