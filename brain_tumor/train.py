"""Training script: fine-tune ResNet-18, keep the checkpoint with best val loss.

Only the train split is used for weight updates; only the val split is used
for model selection, learning-rate scheduling and early stopping. The test
split is stored in the checkpoint for `evaluate.py` and never loaded here.
"""
import argparse
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn.utils import clip_grad_norm_  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from brain_tumor.data import (  # noqa: E402
    MRIDataset,
    build_transforms,
    class_weights,
    scan_dataset,
    split_dataset,
)
from brain_tumor.model import build_model  # noqa: E402

VAL_FRAC = 0.15
TEST_FRAC = 0.15
CLASS_NAMES = ["no_tumor", "tumor"]
LR_FACTOR = 0.5      # ReduceLROnPlateau: multiply lr by this on a plateau
LR_PATIENCE = 2      # ...after this many epochs without val-loss improvement


def _relative(items, data_dir):
    return [(Path(p).relative_to(data_dir).as_posix(), int(l)) for p, l in items]


def _evaluate(model, loader, criterion, device):
    """Mean loss and accuracy of `model` over `loader` (no gradients)."""
    model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total / n, correct / n


def _plot_history(history, out_png):
    epochs = [r["epoch"] for r in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    try:
        ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train")
        ax_loss.plot(epochs, [r["val_loss"] for r in history], label="val")
        ax_loss.set(title="Loss", xlabel="epoch")
        ax_acc.plot(epochs, [r["train_acc"] for r in history], label="train")
        ax_acc.plot(epochs, [r["val_acc"] for r in history], label="val")
        ax_acc.set(title="Accuracy", xlabel="epoch", ylim=(0, 1))
        for ax in (ax_loss, ax_acc):
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_png, dpi=100)
    finally:
        plt.close(fig)


def train(data_dir, out_path, epochs=30, batch_size=16, lr=1e-4, seed=42,
          pretrained=True, device=None, weight_decay=1e-4, patience=5,
          max_grad_norm=1.0):
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    items = scan_dataset(data_dir)
    train_items, val_items, test_items = split_dataset(items, VAL_FRAC, TEST_FRAC, seed)

    for name, part in (("train", train_items), ("val", val_items), ("test", test_items)):
        print(f"{name}: {len(part)} images "
              f"(no_tumor={sum(1 for _, l in part if l == 0)}, "
              f"tumor={sum(1 for _, l in part if l == 1)})")

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        MRIDataset(train_items, build_transforms(train=True)),
        batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=0, drop_last=(len(train_items) % batch_size == 1),
    )
    val_loader = DataLoader(
        MRIDataset(val_items, build_transforms(train=False)),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    model = build_model(pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_items).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)

    config = {
        "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "weight_decay": weight_decay, "patience": patience,
        "max_grad_norm": max_grad_norm, "lr_factor": LR_FACTOR,
        "lr_patience": LR_PATIENCE, "pretrained": pretrained,
        "val_frac": VAL_FRAC, "test_frac": TEST_FRAC,
    }
    saved = {
        "test_items": _relative(test_items, data_dir),
        "val_items": _relative(val_items, data_dir),
        "train_items": _relative(train_items, data_dir),
        "seed": seed,
        "class_names": list(CLASS_NAMES),
        "config": config,
    }
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(out_path)[0]
    history_path = stem + "_history.json"
    curves_path = stem + "_curves.png"

    history = []
    best_val_loss, best_epoch, best_acc = float("inf"), 0, 0.0
    epochs_without_improvement = 0
    stopped_early = False
    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        total, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            total += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        train_loss, train_acc = total / n, correct / n

        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_acc": train_acc, "val_loss": val_loss,
                        "val_acc": val_acc, "lr": current_lr})
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        print(f"epoch {epoch}/{epochs} lr={current_lr:.2e} "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")
        if val_loss < best_val_loss:
            best_val_loss, best_epoch, best_acc = val_loss, epoch, val_acc
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(), **saved,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss}, out_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                stopped_early = True
                print(f"early stopping: no val-loss improvement for {patience} "
                      f"epochs (best epoch {best_epoch})")
                break

    if best_epoch == 0:
        raise RuntimeError(
            "no checkpoint saved: validation loss was never finite; "
            "check the data and learning rate")
    _plot_history(history, curves_path)
    return {"val_loss": best_val_loss, "best_epoch": best_epoch,
            "train_loss": train_loss, "val_accuracy": best_acc,
            "epochs_run": len(history), "stopped_early": stopped_early,
            "history_path": history_path, "curves_path": curves_path}


def build_parser():
    p = argparse.ArgumentParser(description="Train the brain MRI tumor classifier.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30,
                   help="maximum epochs; early stopping usually ends sooner")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5,
                   help="stop after this many epochs without val-loss improvement")
    p.add_argument("--max_grad_norm", type=float, default=1.0,
                   help="gradient-norm clipping threshold")
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:
        result = train(a.data_dir, a.out, epochs=a.epochs, batch_size=a.batch_size,
                       lr=a.lr, seed=a.seed, pretrained=not a.no_pretrained,
                       weight_decay=a.weight_decay, patience=a.patience,
                       max_grad_norm=a.max_grad_norm)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(result)


if __name__ == "__main__":
    main()
