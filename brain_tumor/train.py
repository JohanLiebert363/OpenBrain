"""Training script: fine-tune ResNet-18, keep the checkpoint with best val loss.

Strategies:
  full   - fine-tune every layer with one learning rate (original behaviour).
  staged - stage 1 trains only the classifier head on the frozen ImageNet
           backbone; stage 2 starts from the best stage-1 weights, unfreezes
           layer4 and fine-tunes it with a lower learning rate than the head.

Only the train split is used for weight updates; only the val split is used
for model selection, learning-rate scheduling and early stopping. The test
split is stored in the checkpoint for `evaluate.py` and never loaded here.
"""
import argparse
import copy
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
    AUGMENT_MODES,
    NEAR_DUP_CORR,
    NEAR_DUP_HASH_BITS,
    RESIZE_MODES,
    MRIDataset,
    build_transforms,
    class_weights,
    find_cross_split_duplicates,
    scan_dataset,
    split_dataset,
)
from brain_tumor.model import build_model, set_train_mode, set_trainable  # noqa: E402

VAL_FRAC = 0.15
TEST_FRAC = 0.15
CLASS_NAMES = ["no_tumor", "tumor"]
STRATEGIES = ("full", "staged")
LR_FACTOR = 0.5      # ReduceLROnPlateau: multiply lr by this on a plateau
LR_PATIENCE = 2      # ...after this many epochs without val-loss improvement


def _relative(items, data_dir):
    return [(Path(p).relative_to(data_dir).as_posix(), int(l)) for p, l in items]


def _evaluate(model, loader, criterion, device):
    """Validation metrics: loss, accuracy, tumor recall and missed tumors."""
    model.eval()
    total, correct, n, tp, fn = 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(1)
            total += criterion(logits, y).item() * len(y)
            correct += (pred == y).sum().item()
            tp += ((pred == 1) & (y == 1)).sum().item()
            fn += ((pred == 0) & (y == 1)).sum().item()
            n += len(y)
    return {"loss": total / n, "acc": correct / n,
            "tumor_recall": tp / (tp + fn) if tp + fn else 0.0,
            "false_negatives": fn}


def _plot_history(history, out_png):
    epochs = list(range(1, len(history) + 1))
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    try:
        ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train")
        ax_loss.plot(epochs, [r["val_loss"] for r in history], label="val")
        ax_loss.set(title="Loss", xlabel="epoch (all stages)")
        ax_acc.plot(epochs, [r["train_acc"] for r in history], label="train")
        ax_acc.plot(epochs, [r["val_acc"] for r in history], label="val")
        ax_acc.plot(epochs, [r["val_tumor_recall"] for r in history],
                    label="val tumor recall", linestyle="--")
        ax_acc.set(title="Accuracy / recall", xlabel="epoch (all stages)", ylim=(0, 1))
        switches = [i + 1 for i in range(1, len(history))
                    if history[i]["stage"] != history[i - 1]["stage"]]
        for ax in (ax_loss, ax_acc):
            for x in switches:
                ax.axvline(x - 0.5, color="grey", linestyle=":")
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_png, dpi=100)
    finally:
        plt.close(fig)


def train(data_dir, out_path, epochs=30, batch_size=16, lr=1e-4, seed=42,
          pretrained=True, device=None, weight_decay=1e-4, patience=5,
          max_grad_norm=1.0, strategy="full", resize="stretch",
          augment="current", head_epochs=10, head_lr=1e-3, backbone_lr=1e-5,
          split_seed=None):
    """Train and save the best-val-loss checkpoint to `out_path`.

    `epochs` is the maximum for the full strategy, or for stage 2 of the
    staged strategy (stage 1 runs at most `head_epochs`). `lr` is the head
    learning rate in stage 2 (and the single rate in the full strategy);
    `backbone_lr` is layer4's rate in stage 2; `head_lr` is stage 1's rate.
    `seed` controls training randomness; `split_seed` (default: `seed`)
    controls the train/val/test split, so runs can vary one but not the other.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if strategy == "staged" and head_epochs < 1:
        raise ValueError(f"head_epochs must be >= 1, got {head_epochs}")
    if resize not in RESIZE_MODES:
        raise ValueError(f"resize must be one of {RESIZE_MODES}, got {resize!r}")
    if augment not in AUGMENT_MODES:
        raise ValueError(f"augment must be one of {AUGMENT_MODES}, got {augment!r}")
    split_seed = seed if split_seed is None else split_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    items = scan_dataset(data_dir)
    train_items, val_items, test_items = split_dataset(
        items, VAL_FRAC, TEST_FRAC, split_seed)
    leaks = find_cross_split_duplicates(
        {"train": train_items, "val": val_items, "test": test_items})
    if leaks:  # cannot happen with split_dataset; kept as a hard guard
        raise RuntimeError(f"{len(leaks)} near-duplicate pairs cross splits, "
                           f"e.g. {leaks[0]}")

    for name, part in (("train", train_items), ("val", val_items), ("test", test_items)):
        print(f"{name}: {len(part)} images "
              f"(no_tumor={sum(1 for _, l in part if l == 0)}, "
              f"tumor={sum(1 for _, l in part if l == 1)})")

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        MRIDataset(train_items, build_transforms(True, resize=resize, augment=augment)),
        batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=0, drop_last=(len(train_items) % batch_size == 1),
    )
    val_loader = DataLoader(
        MRIDataset(val_items, build_transforms(False, resize=resize)),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    model = build_model(pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_items).to(device))

    config = {
        "strategy": strategy, "resize": resize, "augment": augment,
        "epochs": epochs, "head_epochs": head_epochs if strategy == "staged" else 0,
        "batch_size": batch_size, "lr": lr, "head_lr": head_lr,
        "backbone_lr": backbone_lr, "weight_decay": weight_decay,
        "patience": patience, "max_grad_norm": max_grad_norm,
        "lr_factor": LR_FACTOR, "lr_patience": LR_PATIENCE,
        "pretrained": pretrained, "seed": seed, "split_seed": split_seed,
        "val_frac": VAL_FRAC, "test_frac": TEST_FRAC,
        "near_dup_hash_bits": NEAR_DUP_HASH_BITS, "near_dup_corr": NEAR_DUP_CORR,
        "cross_split_duplicates": len(leaks),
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
    best = {"val_loss": float("inf"), "epoch": 0, "acc": 0.0, "state": None}
    last = {"train_loss": float("nan"), "stopped_early": False}

    def run_stage(stage, optimizer, max_epochs, backbone_group):
        """Train until max_epochs or `patience` epochs without beating the best
        val loss so far (across stages). Returns True if stopped early."""
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)
        trainable = [p for p in model.parameters() if p.requires_grad]
        without_improvement = 0
        for _ in range(max_epochs):
            epoch = len(history) + 1
            head_lr_now = optimizer.param_groups[-1]["lr"]
            bb_lr_now = (optimizer.param_groups[backbone_group]["lr"]
                         if backbone_group is not None else 0.0)
            set_train_mode(model)
            total, correct, n = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                total += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                n += len(y)
            train_loss, train_acc = total / n, correct / n
            last["train_loss"] = train_loss

            val = _evaluate(model, val_loader, criterion, device)
            scheduler.step(val["loss"])
            history.append({
                "epoch": epoch, "stage": stage,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val["loss"], "val_acc": val["acc"],
                "val_tumor_recall": val["tumor_recall"],
                "val_false_negatives": val["false_negatives"],
                "lr": head_lr_now, "backbone_lr": bb_lr_now})
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
            print(f"epoch {epoch} [{stage}] lr={head_lr_now:.2e} "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
                  f"val_loss={val['loss']:.4f} val_acc={val['acc']:.3f} "
                  f"val_recall={val['tumor_recall']:.3f} "
                  f"val_missed_tumors={val['false_negatives']}")

            if val["loss"] < best["val_loss"]:
                best.update(val_loss=val["loss"], epoch=epoch, acc=val["acc"],
                            state=copy.deepcopy(model.state_dict()))
                without_improvement = 0
                torch.save({"model_state": model.state_dict(), **saved,
                            "best_epoch": epoch, "best_val_loss": val["loss"]},
                           out_path)
            else:
                without_improvement += 1
                if without_improvement >= patience:
                    print(f"early stopping [{stage}]: no val-loss improvement for "
                          f"{patience} epochs (best epoch {best['epoch']})")
                    return True
        return False

    def adamw(params, **kw):
        return torch.optim.AdamW(params, weight_decay=weight_decay, **kw)

    if strategy == "full":
        set_trainable(model, "full")
        last["stopped_early"] = run_stage(
            "full", adamw(model.parameters(), lr=lr), epochs, backbone_group=None)
        # full fine-tuning: backbone and head share one rate
        for r in history:
            r["backbone_lr"] = r["lr"]
    else:
        set_trainable(model, "head")
        run_stage("head", adamw(model.fc.parameters(), lr=head_lr),
                  head_epochs, backbone_group=None)
        if best["state"] is not None:
            model.load_state_dict(best["state"])
        set_trainable(model, "layer4")
        optimizer = adamw([
            {"params": model.layer4.parameters(), "lr": backbone_lr},
            {"params": model.fc.parameters(), "lr": lr},
        ])
        last["stopped_early"] = run_stage("layer4", optimizer, epochs,
                                          backbone_group=0)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    if best["epoch"] == 0:
        raise RuntimeError(
            "no checkpoint saved: validation loss was never finite; "
            "check the data and learning rate")
    _plot_history(history, curves_path)
    return {"val_loss": best["val_loss"], "best_epoch": best["epoch"],
            "train_loss": last["train_loss"], "val_accuracy": best["acc"],
            "epochs_run": len(history), "stopped_early": last["stopped_early"],
            "history_path": history_path, "curves_path": curves_path}


def build_parser():
    p = argparse.ArgumentParser(description="Train the brain MRI tumor classifier.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30,
                   help="maximum epochs (stage 2 for --strategy staged); "
                        "early stopping usually ends sooner")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="learning rate (head rate in stage 2 when staged)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5,
                   help="stop after this many epochs without val-loss improvement")
    p.add_argument("--max_grad_norm", type=float, default=1.0,
                   help="gradient-norm clipping threshold")
    p.add_argument("--strategy", choices=STRATEGIES, default="full",
                   help="full: fine-tune all layers; staged: head, then layer4")
    p.add_argument("--resize", choices=RESIZE_MODES, default="stretch",
                   help="stretch to 224x224, or pad to keep the aspect ratio")
    p.add_argument("--augment", choices=AUGMENT_MODES, default="current",
                   help="training augmentation preset")
    p.add_argument("--head_epochs", type=int, default=10,
                   help="staged: maximum epochs of stage 1 (head only)")
    p.add_argument("--head_lr", type=float, default=1e-3,
                   help="staged: learning rate of the head in stage 1")
    p.add_argument("--backbone_lr", type=float, default=1e-5,
                   help="staged: learning rate of layer4 in stage 2")
    p.add_argument("--split_seed", type=int, default=None,
                   help="seed for the data split (default: --seed)")
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:
        result = train(a.data_dir, a.out, epochs=a.epochs, batch_size=a.batch_size,
                       lr=a.lr, seed=a.seed, pretrained=not a.no_pretrained,
                       weight_decay=a.weight_decay, patience=a.patience,
                       max_grad_norm=a.max_grad_norm, strategy=a.strategy,
                       resize=a.resize, augment=a.augment,
                       head_epochs=a.head_epochs, head_lr=a.head_lr,
                       backbone_lr=a.backbone_lr, split_seed=a.split_seed)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(result)


if __name__ == "__main__":
    main()
