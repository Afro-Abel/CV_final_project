# Chessboard Recognition from a Photograph

**CPSC 480/580: Computer Vision — Final Project**

**Instructor:** Alex Wong  
**University:** Yale University

## Team Members

- Abel Adugna
- Ronald Milgo
- Kevin Rusagara

## Quick start

The application takes a photo of a chessboard and prints the position as the
piece-placement field of a FEN string. It was tested with Python 3.12 and
3.13. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python recognize.py examples/sample_board.jpg --rotate 0 --model models/chess_classifier.pth --output outputs/sample
```

On Linux without a GPU, first running
`python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
avoids downloading the CUDA libraries. The model runs on a CPU.

The last command should print

```text
8  r n b q k b n r
7  p p p p p p p p
6  . . . . . . . .
5  . . . . . . . .
4  . . . . . . . .
3  . . . . . . . .
2  P P P P P P P P
1  R N B Q K B N R
   a b c d e f g h

FEN piece placement: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR
```

and save `rectified.png`, `comparison.png` and `result.json` in
`outputs/sample`. The program never overwrites an existing output directory,
so give each run a new `--output`.

`examples/sample_board.jpg` is test photo G000_IMG000 from ChessReD2K
(Masouris and van Gemert, [4TU.ResearchData](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f),
CC BY-NC-SA 4.0). It was taken from White's side, so a8 is already at the
top left and the rotation is 0. For another photo, pick `--rotate 90`, `180`
or `270` (clockwise) so that a8 ends up at the top left, and check
`rectified.png`. If the board is not found, add `--manual` to click the
corners or `--corners` to type them. See
[Recognize a photograph](#recognize-a-photograph).

### Results

| Measured on the 306 ChessReD2K test photos | Result | Details |
|---|---|---|
| Board localization (IoU ≥ 0.90) | 97.06% of photos | [End-to-end report](reports/end-to-end.md), [detection report](reports/detection.md) |
| Classifier alone, boards rectified with labeled corners | 99.77% of squares, 89.9% of boards | [Classifier report](reports/classifier.md) |
| Full pipeline | 96.81% of squares, 87.91% of boards | [End-to-end report](reports/end-to-end.md) |

The final report is [report/final_report.pdf](report/final_report.pdf).
Sections 1 to 5 below are the plan written at the start of the project. The
sections after them document the finished code.

## 1. Project Overview

The goal of this project is to develop a computer vision application that takes a photograph of a physical chessboard and automatically reconstructs its digital representation.

Given an image containing a chessboard, our system will:

1. Detect the chessboard within the image.
2. Identify its four corners and correct for camera perspective.
3. Divide the corrected chessboard into 64 squares.
4. Classify each square as empty or containing a specific chess piece.
5. Reconstruct the complete chess position.
6. Display the reconstructed board and generate its FEN piece-placement representation.

We will implement the application in Python using OpenCV for image processing and PyTorch for chess piece recognition.

The project will combine traditional computer vision techniques with deep learning to demonstrate how structured information can be extracted from real-world images.

## 2. Team Responsibilities

The project is divided into three primary components so that each member can develop and test their work independently before integrating everything into the final system.

### Ronald — Chessboard Detection and Perspective Correction

**Primary responsibility:** Develop the image-processing pipeline that detects a chessboard and transforms it into a standardized top-down view.

Ronald will be responsible for the first stage of the system, which takes an arbitrary photograph of a physical chessboard and identifies the region containing the board.

#### Tasks

**Task 1: Chessboard Detection**

- Implement image preprocessing using OpenCV.
- Convert the input image to grayscale where appropriate.
- Experiment with Gaussian blur to reduce noise.
- Apply edge detection techniques such as Canny edge detection.
- Experiment with contour detection and line detection to identify the chessboard's boundaries.
- Identify the four outer corners of the chessboard.
- Develop a method to distinguish the chessboard from other rectangular objects in the image.

**Task 2: Perspective Correction**

- Use the four detected corners to calculate a homography matrix.
- Apply OpenCV's `getPerspectiveTransform()` and `warpPerspective()` functions.
- Transform the chessboard into a standardized top-down image.
- Ensure the transformed chessboard has consistent dimensions, such as 800×800 pixels.
- Establish a consistent board orientation so that the squares can be mapped correctly.

**Task 3: Grid Extraction**

- Divide the corrected chessboard into an 8×8 grid.
- Generate the coordinates of all 64 squares.
- Implement a function that extracts individual square images from the transformed board.
- Ensure the ordering of the squares is consistent, starting from a8 and ending at h1.
- Coordinate with Kevin to determine the best square crop dimensions and whether neighboring context is needed for classification.

**Task 4: Robustness and Testing**

- Test board detection using photographs taken from different angles.
- Evaluate the effects of lighting, shadows, and backgrounds.
- Implement a manual corner-selection fallback for photographs where automatic detection fails.
- Save intermediate results for debugging and visualization.

#### Expected Functions

```python
def detect_board(image):
    """
    Detect the four corners of the chessboard.

    Args:
        image: Input image as a NumPy array.

    Returns:
        Four corner coordinates in a consistent order,
        or None if detection fails.
    """
```

```python
def rectify_board(image, corners):
    """
    Transform the detected chessboard into
    a standardized top-down view.

    Returns:
        Rectified chessboard image.
    """
```

```python
def extract_squares(board_image):
    """
    Divide a rectified board into 64 square images.

    Returns:
        List of 64 square images ordered from a8 to h1.
    """
```

#### Deliverables

- Working automatic chessboard detector.
- Perspective correction implementation.
- Grid extraction module.
- Manual corner-selection fallback.
- Sample images demonstrating each processing stage.
- Evaluation of board detection performance.

**Primary files:**

```text
src/board_detection.py
src/perspective.py
src/grid_extraction.py
```

---

### Kevin — Dataset Preparation and Chess Piece Classification

**Primary responsibility:** Prepare the training data and develop a machine learning model that recognizes the contents of chessboard squares.

Kevin will work on the classification component of the project. His model will receive images of individual chessboard squares and predict which piece, if any, occupies each square.

#### Tasks

**Task 1: Dataset Acquisition and Preparation**

- Research and download a publicly available chessboard recognition dataset, such as ChessReD.
- Examine the dataset annotations and determine how to extract square-level labels.
- Build a data-loading pipeline using Python and PyTorch.
- Coordinate with Ronald to ensure square crops from the inference pipeline have the same format as the training images.
- Create training, validation, and testing splits.
- Prevent data leakage by keeping related photographs or the same physical board position within a single split.
- Collect additional photographs with the rest of the team if necessary.

**Task 2: Chess Piece Classification**

Develop a convolutional neural network capable of recognizing 13 different categories:

| Label | Category |
|---|---|
| 0 | Empty |
| 1 | White Pawn |
| 2 | White Knight |
| 3 | White Bishop |
| 4 | White Rook |
| 5 | White Queen |
| 6 | White King |
| 7 | Black Pawn |
| 8 | Black Knight |
| 9 | Black Bishop |
| 10 | Black Rook |
| 11 | Black Queen |
| 12 | Black King |

The model will take an image of an individual square and produce probabilities for each of these categories.

**Task 3: Model Implementation**

- Implement a CNN classifier using PyTorch.
- Experiment with a lightweight pretrained model such as ResNet-18 or a custom CNN.
- Resize and normalize input images.
- Use cross-entropy loss for classification.
- Train the model and monitor training and validation accuracy.
- Experiment with data augmentation, including brightness changes, rotations, and perspective distortions.
- Save the best-performing trained model.

**Task 4: Evaluation and Improvement**

- Evaluate classification accuracy using held-out test images.
- Generate a confusion matrix to identify commonly confused pieces.
- Compare performance across different piece types.
- Investigate whether piece occlusion or lighting conditions reduce accuracy.
- Experiment with class weighting or balanced sampling if the dataset contains substantially more empty squares than occupied ones.
- Coordinate with Abel to evaluate classification on complete chessboards.

#### Expected Functions

```python
def load_dataset(data_dir):
    """
    Load labeled chess square images for
    model training and evaluation.
    """
```

```python
def train_model(train_loader, val_loader):
    """
    Train the chess piece classification model.

    Returns:
        Trained PyTorch model.
    """
```

```python
def predict_square(model, square_image):
    """
    Predict the contents of a chessboard square.

    Returns:
        Predicted class and confidence score.
    """
```

#### Deliverables

- Prepared chess square dataset.
- PyTorch training and evaluation pipeline.
- Trained chess piece classification model.
- Saved model weights.
- Classification accuracy results and confusion matrix.
- Documentation describing the model architecture and training parameters.

**Primary files:**

```text
src/classifier.py
src/dataset.py
src/train.py
src/model_evaluation.py

models/chess_classifier.pth
```

---

### Abel — System Integration, Board Reconstruction, and Evaluation

**Primary responsibility:** Combine the computer vision components into a complete application, reconstruct the digital chessboard, and evaluate the performance of the final system.

Abel will develop the application that connects Ronald's board detection pipeline with Kevin's chess piece classifier.

#### Tasks

**Task 1: System Architecture and Integration**

- Establish the overall project structure and common interfaces.
- Create the main Python application.
- Integrate Ronald's board detection and perspective correction functions.
- Integrate Kevin's trained classification model.
- Ensure the output of each stage is compatible with the next stage.
- Handle errors such as missing files, failed board detection, and missing model weights.
- Implement command-line arguments for input images and output locations.

**Task 2: Digital Chessboard Reconstruction**

- Receive the predicted classes for all 64 chessboard squares.
- Construct an 8×8 matrix representing the position.
- Map classification results to their corresponding chess squares.
- Convert the recognized board into FEN piece-placement notation.
- Display the board using Unicode chess symbols or a chess visualization library.
- Save the reconstructed board as an image.

For example, an empty square will be represented by a period internally, while pieces will use letters corresponding to their types.

```python
board = [
    ["r", "n", "b", "q", "k", "b", "n", "r"],
    ["p", "p", "p", "p", "p", "p", "p", "p"],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", ".", "."],
    ["P", "P", "P", "P", "P", "P", "P", "P"],
    ["R", "N", "B", "Q", "K", "B", "N", "R"]
]
```

**Task 3: FEN Generation**

Implement a function to convert the predicted board matrix into FEN piece-placement notation.

For example, the starting chess position should produce:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR
```

Since a single photograph cannot reliably determine whose turn it is, castling rights, or en passant availability, the application will initially generate only the piece-placement component of FEN.

**Task 4: Evaluation of the Complete System**

Develop scripts to evaluate the system using ground-truth chess positions.

The evaluation will measure:

- Board detection accuracy.
- Square-level classification accuracy.
- Full-board reconstruction accuracy.
- Classification accuracy under different camera angles.
- Classification accuracy under different lighting conditions.

Compare the performance of the classifier on manually rectified boards against the complete automatic pipeline. This will help identify whether errors arise from board detection or piece classification.

**Task 5: Visualizing the recognition pipeline**

Make the following outputs available for inspecting a recognition run.

1. The original input photograph.
2. The detected chessboard boundaries.
3. The perspective-corrected board.
4. The reconstructed digital chessboard.
5. The generated FEN piece-placement string.

The application should allow a user to provide an image path and receive the recognized chess position as output.

**Task 6: Integration Testing and Documentation**

- Test the complete pipeline on previously unseen chessboard photographs.
- Handle failed detection and unexpected model outputs gracefully.
- Prepare the final application README and execution instructions.
- Coordinate the integration of the final report contributions.
- Verify that the project runs successfully in a clean Python environment.

#### Expected Functions

```python
def reconstruct_board(predictions):
    """
    Convert 64 square predictions into an 8x8 board.

    Returns:
        8x8 matrix of chess piece symbols.
    """
```

```python
def board_to_fen(board):
    """
    Convert an 8x8 chessboard into
    FEN piece-placement notation.

    Returns:
        FEN piece-placement string.
    """
```

```python
def recognize_chessboard(image_path, model_path):
    """
    Run the complete chessboard recognition pipeline.

    Returns:
        Reconstructed board and FEN representation.
    """
```

#### Deliverables

- Main Python application.
- Digital chessboard reconstruction module.
- FEN generation functionality.
- Visualization of predictions.
- Complete integration and evaluation scripts.
- End-to-end integration tests.
- Final README and execution instructions.

**Primary files:**

```text
main.py
src/reconstruction.py
src/visualization.py
src/evaluate.py
```

---

## 3. System Architecture

The complete application will follow this pipeline:

```text
Input Chessboard Photograph
            |
            v
Chessboard Detection
        (Ronald)
            |
            v
Perspective Correction
        (Ronald)
            |
            v
8x8 Grid and Square Extraction
        (Ronald)
            |
            v
Chess Piece Classification
         (Kevin)
            |
            v
64 Predicted Square Labels
            |
            v
Digital Board Reconstruction
         (Abel)
            |
            v
FEN Generation and Visualization
         (Abel)
            |
            v
Final Evaluation and Visualization
         (All)
```

### Integration Contracts

To ensure each component works independently, we will use the following interface requirements.

**Ronald's output:**

- A corrected chessboard image, preferably 800×800 pixels.
- A list of 64 square images, ordered from a8 to h1.
- An indication of whether automatic board detection succeeded.
- The original detected corner coordinates for visualization.

**Kevin's output:**

- A saved PyTorch model checkpoint.
- A prediction function that accepts a square image and returns a class ID.
- A fixed mapping between class IDs and chess piece symbols.
- Documentation specifying the expected input image dimensions, color format, and normalization.
- Classification confidence scores for each predicted square.

**Abel's input and output:**

- Accept Ronald's list of square images.
- Pass each square through Kevin's classifier.
- Convert the 64 predictions into an 8×8 matrix.
- Generate the FEN piece-placement representation.
- Produce a visualization and evaluation results.

**Important:** The team must agree on the ordering of squares, board orientation, class labels, and image preprocessing before implementing the integration. If an image does not provide enough information to determine board orientation reliably, the application will allow the user to specify it.

---

## 4. Repository Structure

```text
CV_final_project/
|-- README.md
|-- requirements.txt              # everything needed to run the application
|-- requirements-board.txt        # detection only (OpenCV, NumPy)
|-- requirements-classifier.txt   # same packages as requirements.txt
|-- recognize.py                  # photo to FEN (Abel)
|-- prepare_board.py              # photo to rectified board and 64 crops (Ronald)
|-- main.py                       # 64 class IDs to board and FEN (Abel)
|-- evaluate.py                   # board-level evaluation of predictions (Abel)
|-- evaluate_detection.py         # detection IoU on ChessReD2K (Ronald)
|-- evaluate_pipeline.py          # end-to-end evaluation on the test split (Ronald)
|-- benchmark_detection.py        # detection on a folder of photos (Ronald)
|-- download_chessred.py          # fetches selected ChessReD2K photos (Ronald)
|
|-- src/
|   |-- board_detection.py        # Ronald
|   |-- perspective.py            # Ronald
|   |-- grid_extraction.py        # Ronald
|   |-- dataset.py                # Kevin
|   |-- classifier.py             # Kevin
|   |-- train.py                  # Kevin
|   |-- model_evaluation.py       # Kevin
|   |-- reconstruction.py         # Abel
|   |-- visualization.py          # Abel
|   |-- evaluate.py               # Abel
|
|-- models/chess_classifier.pth   # trained classifier (45 MB)
|-- notebooks/                    # Colab notebooks: data, board dataset, training
|-- tests/                        # unit and integration tests
|-- reports/                      # detection, classifier and end-to-end results
|-- report/                       # final report (PDF and Markdown source)
|-- examples/                     # sample photo and example evaluation input
```

Datasets and generated outputs (`data/`, `outputs/`) are not tracked by Git.

## 5. Development Timeline

### Phase 1: Setup and Data Preparation

**Ronald:**
- Set up OpenCV and explore chessboard detection approaches.
- Implement basic edge and contour detection.
- Test on a small set of sample photographs.

**Kevin:**
- Download and inspect the chessboard dataset.
- Implement the dataset loader.
- Define the 13 classification categories.
- Prepare training and validation data.

**Abel:**
- Create the GitHub repository and project structure.
- Define the module interfaces.
- Implement initial board representation and FEN conversion.
- Prepare sample ground-truth positions for evaluation.

**Milestone:** Repository is initialized, data is available, and the interfaces between components are defined.

### Phase 2: Core Computer Vision Implementation

**Ronald:**
- Implement chessboard corner detection.
- Implement perspective correction.
- Extract individual chessboard squares.

**Kevin:**
- Implement the CNN classifier.
- Train an initial model.
- Evaluate preliminary classification accuracy.

**Abel:**
- Implement the digital board reconstruction module.
- Implement board visualization.
- Develop the main pipeline using mock classification predictions.

**Milestone:** Each component works independently on controlled test cases.

### Phase 3: Integration and Improvements

**Ronald:**
- Improve board detection for angled photographs.
- Implement manual corner selection as a fallback.
- Fix issues with grid alignment.

**Kevin:**
- Improve classification accuracy.
- Experiment with data augmentation.
- Analyze misclassified pieces.
- Finalize model checkpoint loading and inference.

**Abel:**
- Integrate all components.
- Implement end-to-end evaluation.
- Debug errors across module boundaries.
- Generate reconstructed board visualizations.

**Milestone:** The application can accept a chessboard photograph and produce a digital position.

### Phase 4: Final Evaluation and Submission

**Ronald:**
- Evaluate board detection accuracy.
- Document detection methods and limitations.

**Kevin:**
- Evaluate the final classifier.
- Generate classification accuracy tables and confusion matrices.
- Document training methodology and parameters.

**Abel:**
- Evaluate end-to-end reconstruction accuracy.
- Compare results under different conditions.
- Complete application testing.
- Consolidate the final report and verify the README instructions.

**All team members:**
- Review the final report.
- Extract the code ZIP into a clean directory and follow the README to verify that the application runs.
- Submit the report PDF and code ZIP.

**Milestone:** Complete system, evaluation results, report, and reproducible code submission.

---

## Prepare a board photograph

This standalone OpenCV stage runs independently of the classifier and main.py.
From the repository root with Python 3.10 or newer, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-board.txt
python -m unittest discover -s tests
python prepare_board.py photo.jpg --output outputs/example
```

Replace `photo.jpg` with a local file. To try a real example after setup, run

```bash
python download_chessred.py
python prepare_board.py data/chessred2k/G000_IMG006.jpg --output outputs/demo
```

Check outline.jpg for the playing boundary and grid.png for alignment.
The default assumes a8 is at the upper left. Use `--rotate 90`, `180` or
`270` for clockwise correction before naming squares. Orientation is user-supplied.
Each successful run replaces the previews, board.png (800×800), board.json
(source corners, automatic flag, rotation and order), and 64 clean 100×100
PNGs in squares/. Use separate output directories for different photos.

Detection first searches for a board frame at two resolutions using edges
and, for RGB input, low-saturation regions. It fits lines to the sides,
rectifies the frame, and estimates the playing boundary from the seven
interior grid lines in each direction. Alternating corner contrast ranks
the candidates. If no frame passes, the fallback fits a homography to 7×7 internal intersections or tries large
four-sided contours. If those fail, a Hough transform finds two families
of grid lines. The detector fits nine projected positions per axis, allowing
up to two missing lines per axis, then estimates a homography from the
intersections using RANSAC. This fallback assumes roughly horizontal and
vertical grid directions. All paths check for alternating contrast. Obscured
intersections, shadows and steep angles can defeat detection. A failed run
exits without updating the output. Count failures separately when evaluating.

Retry with `--manual` on a desktop and click the playing area corners in
screen order (top left, top right, bottom right, bottom left), excluding the
frame. R resets and Escape cancels. Alternatively pass `--corners` followed
by eight source pixel coordinates in the same x y order.

The Python API uses RGB arrays. Call detect_board(image), check for None,
then rectify_board(image, corners, rotation=0) and extract_squares(board).
Tall pieces can extend across boundaries even after correction. Optional
padding in extract_squares adds context and clips at the board edges.

### Detection benchmark

Run `python benchmark_detection.py data/chess_photos --output outputs/current`
on a folder of lowercase .jpg files. Inspect review.jpg for alignment and
results.jsonl for source coordinates and timings. Use a different output
folder to preserve earlier runs.

On 50 development photos from the [Roboflow Chess Pieces dataset](https://public.roboflow.ai/object-detection/chess-full),
the original detector returned corners on 24/50 images (48%). Adding the
Hough fallback recovered all 26 misses and preserved the previous 24 corner
sets. The 50/50 figure measures returned detections. Outlines were visually
reviewed without annotated corner ground truth. The photos share a board and
camera angle. See the [labeled ChessReD2K evaluation](reports/detection.md). The local photos and generated results are ignored by Git.

## Square classifier

The classifier labels each crop from `extract_squares` with a class ID from
the table above and a confidence between 0 and 1. It needs PyTorch and
torchvision (`pip install -r requirements.txt`) and runs on a CPU.

```python
from src.classifier import load_model, predict_square, predict_squares

model = load_model("models/chess_classifier.pth")
class_ids, confidences = predict_squares(model, crops)  # 64 crops, a8 to h1
class_id, confidence = predict_square(model, crops[0])
```

Pass the crops unchanged: unpadded uint8 RGB arrays of shape (100, 100, 3).
The model resizes them to 224 × 224 and normalizes them internally.

`models/chess_classifier.pth` is a ResNet-18 pretrained on ImageNet and
fine-tuned on 92,288 squares from the 14 training games of ChessReD2K. On
the 3 held-out test games it labels 99.77% of squares correctly, and 89.9%
of boards have all 64 squares correct. Those boards were rectified with
labeled corners, so the numbers measure the classifier alone. The
[classifier report](reports/classifier.md) gives per-class results, the
confusion matrix, training settings and limitations.

Training and evaluation run on Google Colab; see
[Reproduction](reports/classifier.md#reproduction). The tests in
`tests/test_classification.py` use an untrained model and are skipped when
PyTorch is not installed.

## Recognize a photograph

`recognize.py` runs the whole pipeline: board detection, perspective correction, square classification and reconstruction. Choose the clockwise rotation that places a8 at the top left, and use a new output directory for each run. The program cannot infer orientation from the photograph.

To try the pipeline without PyTorch (only `requirements-board.txt` is needed), put 64 class IDs in a8-to-h1 order in a JSON file and run:

```bash
python recognize.py photo.jpg --rotate 0 --predictions predictions.json --output outputs/integration-demo
```

The predictions in this mode come from the JSON file, not the photograph. If automatic detection fails, retry with `--manual` to select corners, or use `--corners x1 y1 x2 y2 x3 y3 x4 y4` in clockwise screen order starting at the top left. Inspect `rectified.png` for alignment and orientation. `comparison.png` shows the photograph and the predicted board side by side; uppercase letters are white pieces and lowercase letters are black pieces. `result.json` records corners, detection mode, rotation, predictions, confidences when available, board and FEN piece placement. Existing output directories are not overwritten.

To classify the squares with the trained model (`requirements.txt`), run:

```bash
python recognize.py photo.jpg --rotate 0 --model models/chess_classifier.pth --output outputs/recognition
```

This mode loads the checkpoint with `load_model` and classifies the crops with `predict_squares`. On the 306 ChessReD2K test photographs with automatic detection and annotation-derived rotation, the pipeline correctly reconstructed 269 complete positions (87.91%). See the [end-to-end evaluation](reports/end-to-end.md) for scoring, limitations and reproduction steps.

## Reconstruction from class IDs

`main.py` builds a board and its FEN from 64 class IDs without a photograph. It needs only the Python standard library.

```bash
python3 main.py
python3 -m unittest discover -s tests
```

The first command displays the starting position and its FEN piece-placement field. To try another position, provide a JSON array of exactly 64 integer class IDs in the label order above, from a8 across each rank through h1:

```bash
python3 main.py --predictions path/to/predictions.json
```

The output is a text board (`.` means empty) and the FEN piece-placement field. Board orientation must be established before predictions are supplied. A photograph cannot determine all the information needed for a complete FEN.

### Evaluate labeled boards

Run the evaluation example with:

```bash
python3 evaluate.py examples/evaluation_boards.json
```

The example contains two synthetic board positions and deliberately introduces two errors; its results do not measure the real system. To evaluate your own results, supply a JSON array of records, each with a unique `id`, a `truth` array, and a `predictions` array. Each array must contain 64 class IDs in the label order above, from a8 to h1. Use independently labeled ground truth and keep evaluation boards separate from training data.

The report gives square accuracy, exact full-board accuracy, and counts of true-to-predicted class errors. It evaluates only the boards supplied, so measure and report board detection failures separately.

## 6. Installation and Running the Project

### Requirements

- Python 3.10 or later (tested with 3.12 and 3.13)
- NumPy, OpenCV (`opencv-python`), PyTorch, torchvision and Matplotlib, listed in `requirements.txt`
- curl, only for downloading ChessReD2K photos for the evaluations

### Installation

```bash
git clone https://github.com/Afro-Abel/CV_final_project.git
cd CV_final_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. When starting from the submitted ZIP file, extract it and run the commands from the extracted folder, skipping `git clone`.

### Running the application

```bash
python recognize.py examples/sample_board.jpg --rotate 0 --model models/chess_classifier.pth --output outputs/sample
```

[Quick start](#quick-start) shows the expected output, and [Recognize a photograph](#recognize-a-photograph) lists the options. The other entry points are `prepare_board.py` (board preparation only), `main.py` (reconstruction from class IDs) and `evaluate.py` (board-level evaluation).

### Reproducing the results

- Board detection: [reports/detection.md](reports/detection.md#reproduction)
- Classifier training and evaluation, with the notebooks in `notebooks/` on Google Colab: [reports/classifier.md](reports/classifier.md#reproduction)
- Full pipeline, with `python evaluate_pipeline.py --download`: [reports/end-to-end.md](reports/end-to-end.md)

## 7. Evaluation and Success Criteria

Evaluate on held-out board photographs and report both automatic detection success and classification accuracy. Keep related photographs and board positions in the same data split to avoid leakage. Measure square-level accuracy, complete-board accuracy (all 64 squares correct), and performance by viewing angle and lighting. Compare manually rectified boards with the automatic pipeline to isolate detection errors.

The project proposal sets targets of 95% successful board detection, 90% square-level accuracy, and 50% full-board reconstruction accuracy on the test dataset. On the 306 ChessReD2K test photos the full pipeline reached 97.06% board localization, 96.81% square accuracy and 87.91% full-board accuracy ([end-to-end report](reports/end-to-end.md)).

## 8. Collaboration and Final Deliverables

Agree on image format, crop size, square ordering, orientation, class mapping, and preprocessing before integration. Each member should document assumptions, test their module, and share example inputs and outputs. Use separate branches and review changes together.

### Final submission checklist

The CPSC 480/580 final project instructions require two files.

- **Report (PDF)** — Submit the report to Canvas. Include the project title, all group members’ names, introduction, related work, methodology, data, implementation details, results, and discussion.
- **Code (ZIP)** — Include the source code and a README with detailed setup and execution instructions for grading. The instructor states that code that produces errors will receive zero points.

For this project, include `models/chess_classifier.pth` and the dependency files in the ZIP so the grader can run the trained classifier. Check the [Quick start](#quick-start) commands against the extracted files before submitting.

The report is `report/final_report.pdf`. To build the code ZIP from the repository, run `git archive --format=zip -o CV_final_project.zip HEAD`. It contains every tracked file, including the model and the sample photo, and leaves out `data/`, `outputs/` and `.git`.

The assignment does not list slides, an oral presentation, or a live or recorded demonstration as required deliverables.

