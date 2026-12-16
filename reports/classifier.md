# Square classifier on ChessReD2K

## Result

On the 306 test photographs, from three games used neither for training nor
for model selection, the classifier labels **99.77%** of 19,584 squares
correctly. **89.9%** of boards (275/306) have all 64 squares correct and
97.1% have at most one error. The proposal targets were 90% square accuracy
and 50% full-board accuracy.

| Test metric | Value |
|---|---:|
| Square accuracy | 99.77% |
| Balanced accuracy (mean of per-class accuracies) | 99.04% |
| Occupied-square accuracy | 99.32% |
| Empty-square accuracy | 99.98% |
| Boards fully correct | 89.9% |
| Boards with at most one error | 97.1% |
| Mean errors per board | 0.15 |

The test boards were rectified with the labeled corners, so these numbers
measure classification alone. In the full pipeline, detection errors add to
them (see [Limitations](#limitations)).

The 45 errors are concentrated on a few boards: 22 boards have one error
and the other 23 errors fall on 9 boards. Independent errors at the same rate
would leave only 0.9977^64 ≈ 86% of boards fully correct.

## Per-class accuracy

| Class | Test squares | Errors | Accuracy |
|---|---:|---:|---:|
| `.` empty | 13,290 | 2 | 99.98% |
| `P` white pawn | 1,624 | 2 | 99.88% |
| `N` white knight | 278 | 5 | 98.20% |
| `B` white bishop | 304 | 8 | 97.37% |
| `R` white rook | 433 | 5 | 98.85% |
| `Q` white queen | 160 | 1 | 99.38% |
| `K` white king | 306 | 1 | 99.67% |
| `p` black pawn | 1,719 | 4 | 99.77% |
| `n` black knight | 278 | 1 | 99.64% |
| `b` black bishop | 296 | 5 | 98.31% |
| `r` black rook | 433 | 7 | 98.38% |
| `q` black queen | 157 | 2 | 98.73% |
| `k` black king | 306 | 2 | 99.35% |

## Most frequent mistakes

No square received the wrong color: in the confusion matrix every error lies
inside the white block or the black block. Of the 45 errors, 41 confuse one
piece type with another of the same color and 4 confuse a pawn with an empty
square.

| True | Predicted | Errors |
|---|---|---:|
| `B` white bishop | `R` white rook | 5 |
| `R` white rook | `P` white pawn | 3 |
| `r` black rook | `n` black knight | 3 |

Nine further pairs occur twice and sixteen once. Most confusions involve
pieces that differ mainly in their upper part, which in the rectified board
extends into the square behind. Notebook 03 shows a sample of misclassified
squares.

![Test confusion matrix](classifier_confusion_matrix.png)

## By viewpoint and phone

Camera position is the side of the board nearest the camera, taken from the
labeled corners as the board edge lowest in the image.

| Camera position | Test squares | Accuracy |
|---|---:|---:|
| Black's side | 4,288 | 99.95% |
| White's side | 4,864 | 99.79% |
| a-file side | 5,504 | 99.64% |
| h-file side | 4,928 | 99.74% |

| Phone | Test squares | Accuracy |
|---|---:|---:|
| Apple iPhone 12 | 6,592 | 99.85% |
| Huawei P40 Pro | 6,592 | 99.62% |
| Samsung Galaxy S8 | 6,400 | 99.84% |

The test set has three games, so a difference of a few tenths of a percent
corresponds to 10 to 20 squares.

## Training

| Epoch | Train loss | Train accuracy | Val accuracy | Val balanced accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.3204 | 90.76% | 91.76% | 79.41% |
| 2 | 0.0465 | 98.39% | 98.29% | 91.19% |
| 3 | 0.0301 | 99.00% | 99.37% | 96.63% |
| 4 | 0.0207 | 99.29% | 99.15% | 95.71% |
| 5 | 0.0141 | 99.54% | 99.44% | 97.48% |
| 6 | 0.0089 | 99.73% | 99.72% | 98.41% |
| 7 | 0.0050 | 99.85% | 99.78% | 98.77% |
| 8 | 0.0042 | 99.89% | 99.77% | 98.93% |

The saved checkpoint is epoch 8, the best by validation balanced accuracy.
Validation accuracy tracks training accuracy, with no sign of overfitting.
Training accuracy is measured on augmented squares.

![Training curves](classifier_training_curves.png)

## Method

**Data.** ChessReD2K is the subset of ChessReD (Masouris and van Gemert,
TU Delft, CC BY-NC-SA 4.0) with labeled board corners: 2,078 photographs of
20 games, taken with an Apple iPhone 12, a Huawei P40 Pro and a Samsung
Galaxy S8. The official split keeps each game in one split: 14 training
games (1,442 photographs), 3 validation games (330) and 3 test games (306).
Neighboring photographs of a game are nearly identical, so splitting by
photograph would leak test positions into training.

**Squares.** Each photograph is rectified from its labeled corners with
`rectify_board` (800 × 800, a8 at the top left) and cut with
`extract_squares` into 64 crops of 100 × 100 in a8-to-h1 order. These are
the functions the application uses, pinned to commit cefd890. Each piece
annotation gives its square; squares without a piece are empty. As a check,
a point near the base of every annotated piece (43,149 pieces) projects into
its labeled square. The splits contain 92,288, 21,120 and 19,584 squares;
two thirds are empty and each queen class is under 1%.

**Model.** ResNet-18 pretrained on ImageNet, with a 13-class output layer.
The model takes uint8 RGB crops and resizes them to 224 × 224 with ImageNet
normalization internally, so training and inference preprocess identically.

**Training.** Cross-entropy loss, AdamW (learning rate 5e-4, weight decay
0.01), a one-cycle learning-rate schedule, batch size 256, 8 epochs and mixed
precision on a Colab T4 GPU (about 15 minutes). Augmentation on the GPU:
shifts of up to 5% of the crop and zoom of 0.92 to 1.08, which imitate small
corner errors; contrast, brightness and color-balance changes; horizontal
flips; and quarter turns. Color inversion is excluded because it would swap
white and black pieces. The loss is unweighted; checkpoint selection by
balanced validation accuracy keeps rare pieces from being ignored.

## Limitations

- Test boards use labeled corners. The detector's corners differ slightly
  (mean IoU 0.987 on 30 fresh frames, [detection report](detection.md)).
  The shift and zoom augmentation covers small errors, but accuracy on
  photographs with detected corners must be measured separately.
- All photographs come from one dataset and recording setup. Other boards,
  piece designs and lighting are untested.
- With a8 at the top left, tall pieces extend above their square in the
  rectified board. Their tops are cut off, and neighboring pieces can appear
  in a crop.
- The classifier labels squares but cannot determine board orientation. The
  rotation passed to `rectify_board` decides which square each crop belongs
  to. Because training used quarter turns, the classifier itself works on
  crops in any orientation.
- Training is not bit-for-bit deterministic on the GPU; a rerun gives
  similar but not identical numbers.

## Reproduction

The three notebooks run on Google Colab and keep data in Google Drive under
`chess_project/`.

1. `notebooks/01_get_and_inspect_data.ipynb` (CPU runtime) downloads
   ChessReD2K from 4TU.ResearchData, verifies its checksums and stores it in
   Drive.
2. `notebooks/02_make_board_dataset.ipynb` (CPU runtime) rectifies every
   photograph with the board code at commit cefd890 and writes
   `boards_v1.zip` (800 × 800 boards and `labels.json`).
3. `notebooks/03_train_and_evaluate.ipynb` (GPU runtime) runs the tests,
   trains the model, evaluates it on the test games and saves
   `models/chess_classifier.pth` and the files below.

[`classifier_test_results.json`](classifier_test_results.json) holds the
test metrics, the confusion matrix, the breakdowns above and the per-epoch
history.
