---
title: Chessboard Recognition from a Photograph
subtitle: CPSC 480/580 Computer Vision, Final Project, Yale University
author: Abel Adugna, Ronald Milgo, Kevin Rusagara
date: December 2026
---

## Abstract

We built an application that takes one photograph of a physical chessboard
and returns the position as the piece-placement field of a FEN string. The
pipeline finds the board with classical geometry, warps it to a top-down
view, classifies each of the 64 squares with a fine-tuned ResNet-18 and
assembles the predictions into a board. We trained and tested on ChessReD2K,
a set of real smartphone photos with labeled corners and pieces, keeping
whole games in one split. On the 306 test photos the full pipeline located
the board in 97.06% of photos, labeled 96.81% of squares correctly and
recovered 87.91% of positions exactly. When the board was located and
oriented correctly, the classifier made only 38 mistakes on 294 boards.

## 1. Introduction

Players who use a physical board often want the position on a computer, to
analyze a game with an engine or to share it. Typing a position square by
square is slow and easy to get wrong. Our goal was a program that does this
from a single photo taken with a phone.

The task has three parts, and each is hard for its own reason. First, the
board has to be found in a cluttered photo taken from an arbitrary angle,
and its four corners located well enough that a perspective correction lines
up all 64 squares. Second, every square has to be labeled as empty or as one
of twelve pieces. Pieces are three-dimensional, so in an oblique photo a tall
piece covers part of the square behind it, and pieces of one color differ
mostly in their upper half. Third, the 64 labels have to be put together in
the right order and orientation. A photo alone does not say which side is
White's, so the program has to get that from the user or infer it.

We kept these parts separate so each team member could build and test one of
them: board detection and perspective correction (Ronald), the dataset and
square classifier (Kevin), and reconstruction, integration and evaluation
tools (Abel). The parts share a fixed interface: 64 crops of 100 × 100 RGB
pixels in the order a8, b8, ..., h1, and 13 class IDs. Our proposal set
targets of 95% board detection, 90% square accuracy and 50% full-board
accuracy. The final system exceeds all three on the ChessReD2K test games.

## 2. Related Work

Chess recognition systems usually follow the same order as ours: find the
board, rectify it, then classify squares. Czyzewski et al. [3] detect
straight lines, find lattice points with a learned detector and use them to
position the board before recognizing pieces. Wölflein and Arandjelović [4]
split the problem into board localization, occupancy classification and
piece classification. They locate the board with Canny edges, Hough lines,
line clustering and a RANSAC fit of a projective transform to the grid, then
classify occupancy with a fine-tuned ResNet and pieces with InceptionV3.
Their training data is synthetic: 4,888 positions sampled from Magnus
Carlsen's games and rendered with a 3D chess set. On their rendered test set
they report a per-square error of 0.23% and 93.86% of positions with no
mistakes, and they adapt to a new chess set from two photos of the starting
position.

Masouris and van Gemert [1] argue that such pipelines accumulate errors from
stage to stage. They released ChessReD, 10,800 smartphone photos of 100 games taken with three
phones, and trained a ResNeXt to predict all 64 squares directly from the
whole image. On the ChessReD test set their model recovers 15.26% of
positions with no mistakes, with 3.40 wrong squares per board on average. The
same paper reports 2.30% and 42.87 for the chesscog pipeline of [4] on that
test set. They also released ChessReD2K, 2,078 photos of 20 games with piece boxes and
board corners, which we use [2].

Our design is closer to [4] than to [1]: explicit geometry followed by
per-square classification. The differences are that we train the classifier
on real photos instead of renders, use one 13-way classifier instead of
separate occupancy and piece stages, and ask the user for the board
orientation. Our results are on the three ChessReD2K test games with that
user-supplied rotation, so they are not directly comparable to the numbers
in [1], which cover the larger ChessReD test set and need no orientation
input.

We also rely on standard tools: homography estimation and warping [7],
OpenCV [8] including its checkerboard corner detector [9], Canny edges [14],
the Hough transform [15], RANSAC [10], and a ResNet-18 [5] pretrained on
ImageNet [6], trained in PyTorch [13] with AdamW [11] and a one-cycle
learning-rate schedule [12].

## 3. Data

ChessReD2K [1, 2] contains 2,078 photos of 20 games, taken with an Apple
iPhone 12, a Huawei P40 Pro and a Samsung Galaxy S8 from many angles, all of
the same physical board. Each photo has a bounding box and
board square for every piece, and the four board corners named by board
coordinates (a8, h8, h1, a1). We used the official split by game: 14 games
(1,442 photos) for training, 3 games (330) for validation and 3 games (306)
for testing. Splitting by game matters because consecutive photos in a game
differ by one move and are taken from similar positions. Splitting by photo
would put almost identical boards in training and test.

To build the square dataset, we warped each photo with its labeled corners
to an 800 × 800 board with a8 at the top left and cut it into 64 crops of
100 × 100 pixels. This uses the same `rectify_board` and `extract_squares`
functions as the application, pinned to one commit, so training crops match
what the classifier sees at inference. Each piece annotation gives the label
of its square, and squares without a piece are empty. As a check on the
corner convention, we projected a point near the base of every piece box
into the rectified board. All 43,149 pieces landed on their labeled square.
The result is 92,288 training, 21,120 validation and 19,584 test squares.
The classes are very unbalanced: 66.7% of training squares are empty and each
queen class is under 1%. The rectified boards were stored as JPEG files
(quality 95), 356 MB in total.

For board detection, development used 50 photos from a public Roboflow chess
dataset [16] that have no corner labels, then ChessReD2K validation photos with
labeled corners. A sample of test photos was also reviewed while the detector
was being developed, which we come back to in Section 7.

## 4. Methodology

![Figure 1. The pipeline on test photo G000_IMG000. (a) Corners found by the detector. (b) Board after the perspective warp, with a8 at the top left. (c) Some of the 64 crops passed to the classifier. Tall pieces reach into the square above them, and their tops are cut off.](figures/pipeline.png)

### 4.1 Board localization

The detector works on a copy of the photo downscaled to at most 900 pixels on
the long side. It first looks for the board's outer frame. At two scales it
builds masks from Canny edges and, for color photos, from low-saturation
regions, since a board and its border are often less saturated than the
table around them.
Large contours that simplify to four sides become candidates. Pieces near
the edge can bend a contour, so each side is refit with a robust line fit
(Welsch loss) and the corners are taken as intersections of the fitted
lines. The frame is then warped to a 320 × 320 square, where a gradient
profile along each axis finds the seven internal grid lines. Extending them
by one square on each side gives the playing area without the decorative
border.

Every candidate is scored by checking the 49 internal corners of the
rectified board. At a real grid corner the two diagonal squares have
opposite contrast. A candidate needs at least 16 net agreements, which
allows some corners to be hidden by pieces but rejects plain rectangles.
If no frame candidate passes, the detector falls back to OpenCV's checkerboard
corner detector [9] with a RANSAC homography [10], then to large four-sided
contours, and finally to a Hough line search [15]. The Hough step fits nine
grid lines per axis with a spacing model that follows perspective, so up to
two lines per axis can be missing. The corners are returned clockwise,
starting from the corner with the smallest x + y in the image.

### 4.2 Perspective correction and squares

Given four corners, `rectify_board` computes the homography [7] that maps
them to an 800 × 800 square and warps the photo. The detector cannot tell
which corner is a8, so the user gives a clockwise rotation of 0, 90, 180 or
270 degrees that puts a8 at the top left. `extract_squares` then cuts the
board into 64 crops of 100 × 100 pixels in the order a8 to h1. If detection
fails, the user can click the four corners or pass them on the command line.

### 4.3 Square classifier

The classifier is a ResNet-18 [5] pretrained on ImageNet [6], with its final
layer replaced by a 13-way output. It takes the crops exactly as they come
from `extract_squares`, as 8-bit RGB arrays. Resizing to 224 × 224 and
ImageNet normalization happen inside the model, so training and inference
cannot drift apart in preprocessing.

We trained with cross-entropy loss, AdamW [11] (learning rate 5e-4, weight
decay 0.01), a one-cycle schedule [12], batch size 256 and 8 epochs, using
mixed precision on a Colab T4 GPU. Augmentation runs on the GPU and only
uses changes that keep the label correct: small shifts and zooms (up to 5%
of the crop, scale 0.92 to 1.08) that imitate slightly misplaced corners,
contrast, brightness and color-balance changes, horizontal flips and quarter
turns. Quarter turns are safe because the photos show the board from all
four sides. We did not invert colors, because that would turn a white piece
into a black one.

To handle the class imbalance, we picked the checkpoint by balanced accuracy
on the validation set, the mean of the 13 per-class accuracies. A model that
predicts "empty" everywhere scores 66.7% plain accuracy but only 7.7%
balanced accuracy. The loss itself was unweighted. We also implemented
inverse square-root class weights but did not need them.

### 4.4 Reconstruction and the application

`reconstruct_board` checks that it received exactly 64 integer class IDs and
turns them into an 8 × 8 board of symbols, and `board_to_fen` writes the
piece-placement field of FEN. The other five FEN fields (side to move,
castling, en passant, move counters) cannot be read from a photo, so we do
not output them. The program `recognize.py` runs the whole pipeline: it
detects the board or takes manual corners, applies the user's rotation,
classifies the crops and writes the rectified board, a side-by-side image of
the photo and the predicted board, and a JSON file with the corners,
predictions, confidences and FEN. A separate evaluation tool compares
predicted boards with ground truth and reports square accuracy, exact-board
accuracy and the most common confusions.

## 5. Implementation Details

Everything is written in Python. Detection, rectification and square
extraction use OpenCV and NumPy, and the classifier uses PyTorch and
torchvision. The code is in `src/`, with one module per stage, and the
command-line programs are in the repository root. The trained model
(`models/chess_classifier.pth`, 45 MB) runs on a CPU, so no GPU is needed to
use the program.

Data preparation and training ran in three Google Colab notebooks, with the
data kept in Google Drive. The first downloads ChessReD2K from 4TU and checks
its checksums, the second builds the rectified boards, and the third trains
and evaluates the classifier. Training took about 111 seconds per epoch on a
T4, about 15 minutes in total. For the evaluations, a download script fetches
single photos from the 4.4 GB archive with HTTP range requests, so the full
archive is never needed.

The repository has unit tests for each stage and for the integration: board
detection on synthetic and labeled boards, rotation and square order, the
classifier's input checks and checkpoint loading, dataset ordering,
reconstruction and FEN, and the end-to-end scoring. All tests pass. The
README gives setup and run instructions, and each report in `reports/`
explains how to reproduce its numbers.

## 6. Results

### 6.1 Board localization

We count a detection as correct when the polygon IoU between the predicted
and labeled playing area is at least 0.90, a threshold fixed before
evaluation. The first version of the detector, without the frame search,
passed only 2 of 30 sampled test photos and 6 of 30 fresh test photos.
Rotated and strongly foreshortened boards often produced no outline, and
some outlines locked onto the grid pattern one square off. After adding the
frame search, the detector passed 30 of 30 on each of three samples of 30
photos (validation games, previously reviewed test photos and fresh test
photos), with a mean IoU between 0.984 and 0.987. On all 306 test photos it
passed 297 (97.06%). It returned nothing for 5 photos, and 4 more fell below
the threshold.

### 6.2 Square classification with labeled corners

To measure the classifier alone, we ran it on the test boards rectified with
the labeled corners. It labeled 99.77% of the 19,584 squares correctly
(balanced accuracy 99.04%). Empty squares were almost never mistaken for
pieces (99.98%), and occupied squares were right 99.32% of the time. 89.9% of
boards (275 of 306) were completely correct and 97.1% had at most one error.
The weakest class was the white bishop at 97.37%, and every other class was
above 98%. Figure 2 shows the confusion matrix. Training and validation
accuracy stayed close for all 8 epochs, and the last epoch had the best
validation balanced accuracy (98.93%).

![Figure 2. Test confusion matrix for the classifier on boards rectified with labeled corners. Rows are true classes and are normalized; numbers are counts.](../reports/classifier_confusion_matrix.png){width=62%}

### 6.3 Full pipeline

For the end-to-end evaluation, the program ran on the 306 test photos with
automatic detection. Labels were used for one thing only: to supply the
rotation a user would type, taken from the labeled corner with the smallest
x + y. A photo with no detection counts as 64 wrong squares.

| Game | Located (IoU ≥ 0.90) | Correct squares | Exact positions |
|---|---:|---:|---:|
| 0 | 99/103 (96.12%) | 6,230/6,592 (94.51%) | 86/103 (83.50%) |
| 33 | 101/103 (98.06%) | 6,478/6,592 (98.27%) | 93/103 (90.29%) |
| 76 | 97/100 (97.00%) | 6,251/6,400 (97.67%) | 90/100 (90.00%) |
| All | 297/306 (97.06%) | 18,959/19,584 (96.81%) | 269/306 (87.91%) |

: Table 1. End-to-end results on the ChessReD2K test photos.

| Measure | Target | Full pipeline | Labeled corners |
|---|---:|---:|---:|
| Board detection | 95% | 97.06% | not applicable |
| Square accuracy | 90% | 96.81% | 99.77% |
| Full-board accuracy | 50% | 87.91% | 89.87% |

: Table 2. Results against the targets in our proposal.

## 7. Discussion

**Where the errors come from.** The pipeline got 625 squares wrong. Of these,
320 come from the 5 photos where nothing was detected and 159 from the 4
photos with poor corners, so 9 photos account for 77% of the errors. The
other 297 photos have 146 wrong squares, and 108 of those are on just three
boards. Each of those three is rotated by exactly one quarter turn. When the
camera looks at a corner of the board, the detected and labeled corners can
disagree about which corner has the smallest x + y, and our simulated user
then picks the wrong rotation. Turned back by a quarter turn, two of those
boards are exactly right and the third has one error. The remaining 294
boards have 38 wrong squares in total, fewer than the 45 errors the
classifier made on all 306 boards with labeled corners. So once the board is found and
oriented correctly, the automatic corners are good enough, and almost all of
the remaining gap is in detection and orientation. All three rotated boards
and 4 of the 9 detection failures are in game 0, which is why game 0 scores
lowest.

**What the classifier gets wrong.** The classifier never gave a piece the
wrong color: every error in Figure 2 stays inside the white block or the
black block. Of its 45 errors with labeled corners, 41 confuse one piece
type with another of the same color, and 4 confuse a pawn with an empty
square. The most frequent is white bishop to white rook (5 times), followed
by white rook to white pawn and black rook to black knight (3 each). In the
end-to-end run the common errors are tall pieces read as pawns. This fits
what Figure 1 shows. With a8 at the top left, each crop covers the base of
its piece while the top, which is what separates a bishop from a rook or a
king from a queen, is cut off and reaches into the square behind. A crop
that also covers some space above the square would probably fix many of
these errors, and it would be our next experiment.

**Orientation.** Asking the user for the rotation is a real limitation. It
takes one look at the rectified board, but the program cannot run without
it. The board's printed coordinates, the colors of the pieces near each edge
early in a game, or a small classifier on the rectified board could predict
it automatically.

**Limits of the evaluation.** All ChessReD2K photos show the same board, so
we do not know how the classifier does on other piece sets, boards or
lighting. The test set has only three games, so differences between games,
phones and viewpoints rest on a few dozen errors. Some test photos were
inspected while the detector was being developed, so the full test split is
not a completely fresh benchmark. The classifier-only evaluation used boards
saved as JPEG, which adds a small difference from the end-to-end run. Our
numbers are also not comparable to those in [1], which cover the larger
ChessReD test set and do not get the rotation from the user.

**Future work.** Taller crops for tall pieces, automatic orientation and
training on more piece sets would address the three main limitations. For
video of a full game, predictions could also be checked against legal moves
from the previous position.

## 8. Contributions

Ronald Milgo built board detection, perspective correction and square
extraction, the detection evaluation and the end-to-end evaluation. Kevin
Rusagara prepared the ChessReD2K data and trained and evaluated the square
classifier. Abel Adugna wrote the project plan and built reconstruction, FEN
generation, the board-level evaluation tool and the integrated recognition
program.

## References

[1] A. Masouris and J. van Gemert. End-to-end chess recognition. In *Proc.
19th International Joint Conference on Computer Vision, Imaging and Computer
Graphics Theory and Applications (VISAPP)*, pages 393–403, 2024.

[2] A. Masouris and J. van Gemert. Chess Recognition Dataset (ChessReD).
4TU.ResearchData, 2023. https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f.
CC BY-NC-SA 4.0.

[3] M. A. Czyzewski, A. Laskowski, and S. Wasik. Chessboard and chess piece
recognition with the support of neural networks. arXiv:1708.03898, 2020.

[4] G. Wölflein and O. Arandjelović. Determining chess game state from an
image. *Journal of Imaging*, 7(6):94, 2021.

[5] K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image
recognition. In *CVPR*, 2016.

[6] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei. ImageNet: A
large-scale hierarchical image database. In *CVPR*, 2009.

[7] R. Hartley and A. Zisserman. *Multiple View Geometry in Computer Vision*,
2nd edition. Cambridge University Press, 2004.

[8] G. Bradski. The OpenCV library. *Dr. Dobb's Journal of Software Tools*,
2000.

[9] A. Duda and U. Frese. Accurate detection and localization of
checkerboard corners for calibration. In *BMVC*, 2018.

[10] M. A. Fischler and R. C. Bolles. Random sample consensus: A paradigm for
model fitting with applications to image analysis and automated cartography.
*Communications of the ACM*, 24(6):381–395, 1981.

[11] I. Loshchilov and F. Hutter. Decoupled weight decay regularization. In
*ICLR*, 2019.

[12] L. N. Smith and N. Topin. Super-convergence: Very fast training of
neural networks using large learning rates. In *Proc. SPIE 11006*, 2019.

[13] A. Paszke et al. PyTorch: An imperative style, high-performance deep
learning library. In *NeurIPS*, 2019.

[14] J. Canny. A computational approach to edge detection. *IEEE
Transactions on Pattern Analysis and Machine Intelligence*, 8(6):679–698,
1986.

[15] R. O. Duda and P. E. Hart. Use of the Hough transformation to detect
lines and curves in pictures. *Communications of the ACM*, 15(1):11–15, 1972.

[16] Roboflow. Chess Pieces dataset.
https://public.roboflow.ai/object-detection/chess-full.
