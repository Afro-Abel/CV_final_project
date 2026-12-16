"""Evaluation of the square classifier: accuracy, confusion matrix and board-level results."""

import numpy as np
import torch

from .classifier import NUM_CLASSES, autocast_for
from .reconstruction import CLASS_SYMBOLS


@torch.no_grad()
def predict_loader(model, loader, device=None):
    """Run the model over a DataLoader of (squares, labels).

    Returns:
        labels, predictions, confidences as NumPy arrays, in loader order.
    """
    device = torch.device(device) if device else next(model.parameters()).device
    model.eval()
    labels, predictions, confidences = [], [], []
    for squares, targets in loader:
        with autocast_for(device):
            logits = model(squares.to(device, non_blocking=True))
        confidence, prediction = torch.softmax(logits.float(), dim=1).max(dim=1)
        labels.append(targets.numpy())
        predictions.append(prediction.cpu().numpy())
        confidences.append(confidence.cpu().numpy())
    return np.concatenate(labels), np.concatenate(predictions), np.concatenate(confidences)


def confusion_matrix(labels, predictions, num_classes=NUM_CLASSES):
    """Rows are true classes, columns are predicted classes."""
    matrix = np.zeros((num_classes, num_classes), np.int64)
    np.add.at(matrix, (np.asarray(labels), np.asarray(predictions)), 1)
    return matrix


def per_class_accuracy(matrix):
    """Fraction of each true class predicted correctly (NaN for classes with no examples)."""
    matrix = np.asarray(matrix)
    totals = matrix.sum(axis=1)
    return np.divide(np.diag(matrix), totals, out=np.full(len(matrix), np.nan), where=totals > 0)


def balanced_accuracy(labels, predictions, num_classes=NUM_CLASSES):
    """Mean of the per-class accuracies, so rare pieces count as much as empty squares."""
    return float(np.nanmean(per_class_accuracy(confusion_matrix(labels, predictions, num_classes))))


def summarize(labels, predictions):
    """Square-level and board-level results for squares stored 64 per board."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if len(labels) % 64:
        raise ValueError("Expected 64 squares per board")
    matrix = confusion_matrix(labels, predictions)
    correct = labels == predictions
    occupied = labels != 0
    errors_per_board = (~correct).reshape(-1, 64).sum(axis=1)
    per_class = per_class_accuracy(matrix)
    return {
        "squares": int(len(labels)),
        "boards": int(len(errors_per_board)),
        "square_accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.nanmean(per_class)),
        "occupied_square_accuracy": float(correct[occupied].mean()),
        "empty_square_accuracy": float(correct[~occupied].mean()),
        "board_accuracy": float((errors_per_board == 0).mean()),
        "boards_with_at_most_one_error": float((errors_per_board <= 1).mean()),
        "mean_errors_per_board": float(errors_per_board.mean()),
        "per_class_accuracy": {CLASS_SYMBOLS[i]: float(per_class[i]) for i in range(len(per_class))},
        "confusion_matrix": matrix.tolist(),
    }


def accuracy_by_group(labels, predictions, groups):
    """Square accuracy for each group (e.g. camera position), as {group: (accuracy, squares)}."""
    labels, predictions, groups = np.asarray(labels), np.asarray(predictions), np.asarray(groups)
    return {
        str(group): (float((labels[groups == group] == predictions[groups == group]).mean()),
                     int((groups == group).sum()))
        for group in sorted(set(groups.tolist()))
    }


def most_confused(matrix, top=10):
    """The most frequent mistakes as (true symbol, predicted symbol, count)."""
    matrix = np.asarray(matrix)
    pairs = [
        (CLASS_SYMBOLS[t], CLASS_SYMBOLS[p], int(matrix[t, p]))
        for t in range(len(matrix)) for p in range(len(matrix))
        if t != p and matrix[t, p] > 0
    ]
    return sorted(pairs, key=lambda pair: -pair[2])[:top]


def format_report(summary):
    lines = [
        f"Squares: {summary['squares']}  Boards: {summary['boards']}",
        f"Square accuracy:            {summary['square_accuracy']:.4f}",
        f"Balanced accuracy:          {summary['balanced_accuracy']:.4f}",
        f"Occupied-square accuracy:   {summary['occupied_square_accuracy']:.4f}",
        f"Empty-square accuracy:      {summary['empty_square_accuracy']:.4f}",
        f"Boards fully correct:       {summary['board_accuracy']:.4f}",
        f"Boards with <= 1 error:     {summary['boards_with_at_most_one_error']:.4f}",
        f"Mean errors per board:      {summary['mean_errors_per_board']:.2f}",
        "",
        "Per-class accuracy:",
    ]
    matrix = np.asarray(summary["confusion_matrix"])
    for i, (symbol, accuracy) in enumerate(summary["per_class_accuracy"].items()):
        lines.append(f"  {symbol}  {accuracy:.4f}  ({matrix[i].sum()} squares)")
    return "\n".join(lines)


def plot_confusion_matrix(matrix, ax=None, normalize=True):
    """Heat map of the confusion matrix; rows are normalized to sum to 1 by default."""
    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix, dtype=float)
    shown = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) if normalize else matrix
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ticks = range(len(CLASS_SYMBOLS))
    ax.set_xticks(ticks, CLASS_SYMBOLS)
    ax.set_yticks(ticks, CLASS_SYMBOLS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for t in ticks:
        for p in ticks:
            if matrix[t, p]:
                ax.text(p, t, int(matrix[t, p]), ha="center", va="center", fontsize=7,
                        color="white" if shown[t, p] > 0.5 else "black")
    ax.figure.colorbar(image, ax=ax, fraction=0.046)
    return ax.figure
