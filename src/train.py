"""Training for the square classifier."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .classifier import NUM_CLASSES, autocast_for, build_model, save_checkpoint
from .model_evaluation import balanced_accuracy, predict_loader


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment(squares):
    """Random label-preserving changes to a uint8 RGB batch (B, H, W, 3) with H == W."""
    b, device = squares.shape[0], squares.device
    x = squares.permute(0, 3, 1, 2).float()

    # Small shifts and zoom, as from slightly misplaced board corners.
    scale = torch.empty(b, device=device).uniform_(0.92, 1.08)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, :, 2] = torch.empty(b, 2, device=device).uniform_(-0.1, 0.1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Lighting: contrast, brightness and color balance.
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    contrast = torch.empty(b, 1, 1, 1, device=device).uniform_(0.75, 1.25)
    brightness = torch.empty(b, 1, 1, 1, device=device).uniform_(-20, 20)
    gain = torch.empty(b, 3, 1, 1, device=device).uniform_(0.92, 1.08)
    x = ((x - mean) * contrast + mean + brightness) * gain

    # Mirror images and quarter turns; pieces lean in all four directions in the photos.
    flip = torch.rand(b, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    turns = torch.randint(0, 4, (b,), device=device)
    for k in range(1, 4):
        chosen = turns == k
        if chosen.any():
            x[chosen] = torch.rot90(x[chosen], k, dims=(2, 3))

    return x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def inverse_sqrt_class_weights(labels, num_classes=NUM_CLASSES):
    """Loss weights proportional to 1/sqrt(class frequency), averaging 1."""
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(float)
    weights = 1 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def train_model(train_loader, val_loader, epochs=8, lr=5e-4, weight_decay=0.01,
                class_weights=None, device=None, checkpoint_path=None,
                checkpoint_extra=None, log=print):
    """Train the chess piece classification model.

    Fine-tunes an ImageNet-pretrained ResNet-18 with cross-entropy loss, AdamW and a
    one-cycle learning-rate schedule. After every epoch it measures validation
    accuracy and keeps the weights with the best balanced accuracy, so rare pieces
    count as much as empty squares when choosing the model.

    Returns:
        Trained PyTorch model (best epoch), with the per-epoch log in model.history.
    """
    device = torch.device(device) if device else default_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    weight = class_weights.to(device) if class_weights is not None else None

    history, best_score, best_state, best_epoch = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        seen = 0
        for squares, labels in train_loader:
            squares = augment(squares.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)
            with autocast_for(device):
                logits = model(squares)
                loss = F.cross_entropy(logits, labels, weight=weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.detach() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum()
            seen += len(labels)

        val_labels, val_predictions, _ = predict_loader(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / seen,
            "train_accuracy": correct.item() / seen,
            "val_accuracy": float((val_labels == val_predictions).mean()),
            "val_balanced_accuracy": balanced_accuracy(val_labels, val_predictions),
            "seconds": time.time() - start,
        }
        history.append(record)
        log(f"epoch {epoch}/{epochs}  loss {record['train_loss']:.4f}  "
            f"train acc {record['train_accuracy']:.4f}  val acc {record['val_accuracy']:.4f}  "
            f"val balanced acc {record['val_balanced_accuracy']:.4f}  ({record['seconds']:.0f}s)")
        if record["val_balanced_accuracy"] > best_score:
            best_score, best_epoch = record["val_balanced_accuracy"], epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    model.history = history
    log(f"best epoch: {best_epoch} (val balanced acc {best_score:.4f})")

    if checkpoint_path:
        settings = {
            "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
            "batch_size": train_loader.batch_size,
            "class_weights": None if class_weights is None else class_weights.tolist(),
            "optimizer": "AdamW", "schedule": "OneCycleLR", "loss": "cross-entropy",
        }
        save_checkpoint(model, checkpoint_path, best_epoch=best_epoch,
                        val_balanced_accuracy=best_score, history=history,
                        training=settings, **(checkpoint_extra or {}))
    return model
