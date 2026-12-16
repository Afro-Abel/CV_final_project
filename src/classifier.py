"""Chess square classifier: a ResNet-18 that labels one board square.

Input: square images exactly as produced by extract_squares, uint8 RGB arrays
of shape (100, 100, 3) with values 0-255. Resizing and ImageNet normalization
happen inside the model, so training and inference preprocess identically.

Output: one of the 13 class IDs in CLASS_SYMBOLS (0 = empty, 1-6 = white
P N B R Q K, 7-12 = black p n b r q k) and its softmax confidence.
"""

import contextlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .reconstruction import CLASS_SYMBOLS

NUM_CLASSES = len(CLASS_SYMBOLS)
INPUT_SIZE = 224                       # squares are resized to the ImageNet input size
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SquareClassifier(nn.Module):
    """ResNet-18 with a 13-class output layer and built-in preprocessing."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, NUM_CLASSES)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def preprocess(self, squares):
        """uint8 RGB batch (B, H, W, 3) -> normalized float batch (B, 3, INPUT_SIZE, INPUT_SIZE)."""
        if squares.dtype != torch.uint8 or squares.ndim != 4 or squares.shape[-1] != 3:
            raise ValueError("Expected a uint8 RGB batch shaped (B, H, W, 3)")
        x = squares.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, squares):
        return self.backbone(self.preprocess(squares))


def build_model(pretrained=True):
    return SquareClassifier(pretrained=pretrained)


def autocast_for(device):
    """Mixed precision on CUDA GPUs; full precision elsewhere."""
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def save_checkpoint(model, path, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": "resnet18",
            "class_symbols": list(CLASS_SYMBOLS),
            "input_size": INPUT_SIZE,
            **extra,
        },
        path,
    )


def load_model(path, device="cpu"):
    """Load a saved classifier in evaluation mode."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("class_symbols") != list(CLASS_SYMBOLS):
        raise ValueError("Checkpoint uses a different class mapping than src/reconstruction.py")
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict_squares(model, square_images):
    """Predict a list of squares (e.g. the 64 from extract_squares).

    Returns:
        (class_ids, confidences): two lists of Python ints and floats.
    """
    arrays = [np.asarray(square, dtype=np.uint8) for square in square_images]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("All squares must have the same shape; use extract_squares without padding")
    device = next(model.parameters()).device
    batch = torch.from_numpy(np.stack(arrays)).to(device)
    model.eval()
    with autocast_for(device):
        logits = model(batch)
    confidences, class_ids = torch.softmax(logits.float(), dim=1).max(dim=1)
    return class_ids.tolist(), confidences.tolist()


def predict_square(model, square_image):
    """Predict the contents of one chessboard square.

    Returns:
        Predicted class ID and confidence score.
    """
    class_ids, confidences = predict_squares(model, [square_image])
    return class_ids[0], confidences[0]
