"""Training script: fine-tune ResNet-18, keep the checkpoint with best val loss."""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from brain_tumor.data import (
    MRIDataset,
    build_transforms,
    class_weights,
    scan_dataset,
    split_dataset,
)
from brain_tumor.model import build_model

VAL_FRAC = 0.15
TEST_FRAC = 0.15
CLASS_NAMES = ["no_tumor", "tumor"]


def _relative(items, data_dir):
    return [(Path(p).relative_to(data_dir).as_posix(), int(l)) for p, l in items]


def train(data_dir, out_path, epochs=5, batch_size=32, lr=1e-4, seed=42,
          pretrained=True, device=None):
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    saved = {
        "test_items": _relative(test_items, data_dir),
        "val_items": _relative(val_items, data_dir),
        "train_items": _relative(train_items, data_dir),
        "seed": seed,
        "class_names": list(CLASS_NAMES),
    }
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    best_val_loss, best_epoch, best_acc = float("inf"), 0, 0.0
    train_loss = float("nan")
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
        train_loss = total / n

        model.eval()
        v_total, v_correct, v_n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                v_total += criterion(logits, y).item() * len(y)
                v_correct += (logits.argmax(1) == y).sum().item()
                v_n += len(y)
        val_loss, val_acc = v_total / v_n, v_correct / v_n

        print(f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")
        if val_loss < best_val_loss:
            best_val_loss, best_epoch, best_acc = val_loss, epoch, val_acc
            torch.save({"model_state": model.state_dict(), **saved}, out_path)

    if best_epoch == 0:
        raise RuntimeError(
            "no checkpoint saved: validation loss was never finite; "
            "check the data and learning rate")
    return {"val_loss": best_val_loss, "best_epoch": best_epoch,
            "train_loss": train_loss, "val_accuracy": best_acc}


def main(argv=None):
    p = argparse.ArgumentParser(description="Train the brain MRI tumor classifier.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_pretrained", action="store_true")
    a = p.parse_args(argv)
    try:
        result = train(a.data_dir, a.out, epochs=a.epochs, batch_size=a.batch_size,
                       lr=a.lr, seed=a.seed, pretrained=not a.no_pretrained)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(result)


if __name__ == "__main__":
    main()
