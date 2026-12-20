"""Duplicate-aware stratified k-fold cross-validation for model selection.

The dataset is grouped by near-duplicate image (data.near_duplicate_groups),
groups are binned by majority label and dealt to `folds` folds per class, so
a duplicate group never spans folds and every fold keeps the class balance.
For each fold k, that fold is held out; an inner validation split (for early
stopping, LR scheduling and the decision threshold) is carved group-aware
from the remaining folds, and train() fits on the rest. train() receives the
held-out fold as its "test" split, which it never loads; it is evaluated
here afterwards with the checkpoint's own threshold.

Every item is held out exactly once. Per-fold metrics and their mean / sample
standard deviation are written to <out_dir>/cv_summary.json. These estimates
are for comparing configurations; the CV data should not include a final
test set you intend to report on.
"""
import argparse
import json
import math
import os
import random
import statistics

import numpy as np
from sklearn.metrics import roc_auc_score

from brain_tumor.data import (
    AUGMENT_MODES,
    RESIZE_MODES,
    near_duplicate_groups,
    scan_dataset,
    split_dataset,
)
from brain_tumor.inference import load_trained, predict_items
from brain_tumor.model import ARCHS, DEFAULT_ARCH
from brain_tumor.train import (
    STRATEGIES,
    THRESHOLD_STRATEGIES,
    VAL_FRAC,
    _relative,
    threshold_metrics,
    train,
)

METRIC_KEYS = ("loss", "accuracy", "tumor_recall", "tumor_precision", "roc_auc")
CLASS_LABELS = {0: "no_tumor", 1: "tumor"}
_EPS = 1e-7


def _check_folds(folds):
    if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
        raise ValueError(f"folds must be >= 2, got {folds!r}")


def make_folds(items, folds, seed):
    """Split [(path, label)] into `folds` lists, keeping near-duplicate groups
    whole and stratifying groups by majority label (as split_dataset does).

    Within a class, groups are shuffled (seeded), then dealt largest first
    to the fold that currently holds the fewest images of that class.
    Deterministic for a given seed.
    """
    _check_folds(folds)
    by_label = {0: [], 1: []}
    for g in near_duplicate_groups(items):
        ones = sum(1 for _, l in g if l == 1)
        by_label[1 if ones * 2 >= len(g) else 0].append(g)
    for label, groups in by_label.items():
        if len(groups) < folds:
            raise ValueError(
                f"folds={folds} exceeds the {len(groups)} near-duplicate group(s) "
                f"of class {CLASS_LABELS[label]}; use fewer folds")
    rng = random.Random(seed)
    out = [[] for _ in range(folds)]
    for label in (0, 1):
        groups = list(by_label[label])
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)  # stable: ties keep shuffled order
        count = [0] * folds
        for g in groups:
            k = min(range(folds), key=lambda i: (count[i], len(out[i]), i))
            out[k].extend(g)
            count[k] += len(g)
    return out


def fold_metrics(probs, labels, threshold):
    """Held-out metrics at `threshold` (tumor iff P(tumor) >= threshold).

    loss is the unweighted mean cross-entropy of P(true class), so it is
    comparable across folds whatever their class balance. roc_auc is None
    when the fold holds a single class.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels).astype(np.int64)
    pred = p >= threshold
    p_true = np.clip(np.where(y == 1, p, 1.0 - p), _EPS, 1.0)
    at = threshold_metrics(p, y, threshold)
    auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None
    return {
        "n": int(len(y)), "n_tumor": int((y == 1).sum()),
        "loss": float(-np.log(p_true).mean()),
        "accuracy": float((pred == (y == 1)).mean()),
        "tumor_recall": at["recall"], "tumor_precision": at["precision"],
        "roc_auc": auc,
        "false_negatives": int((~pred & (y == 1)).sum()),
        "false_positives": int((pred & (y != 1)).sum()),
    }


def _mean_std(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return {"mean": None, "std": None, "n_folds": 0}
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": statistics.fmean(values), "std": std, "n_folds": len(values)}


def cross_validate(data_dir, out_dir, folds=5, seed=42, device=None, **train_kwargs):
    """Run duplicate-aware stratified k-fold CV; returns and writes the summary.

    `seed` sets the fold assignment, the inner train/val split and training
    randomness. `train_kwargs` go to train() (arch, strategy, resize, augment,
    epochs, lr, batch_size, patience, pretrained, threshold_strategy,
    target_recall, ...); the split is controlled here, so `splits` and
    `split_seed` are not accepted.
    """
    _check_folds(folds)
    for key in ("splits", "split_seed"):
        if key in train_kwargs:
            raise ValueError(f"cross_validate controls the data split; "
                             f"do not pass {key!r}")
    items = scan_dataset(data_dir)
    fold_items = make_folds(items, folds, seed)
    os.makedirs(out_dir, exist_ok=True)

    per_fold = []
    for k, heldout in enumerate(fold_items):
        rest = [it for j, f in enumerate(fold_items) if j != k for it in f]
        inner_train, inner_val, _ = split_dataset(rest, VAL_FRAC, 0.0, seed + k)
        ckpt = os.path.join(out_dir, f"fold{k}", "best.pt")
        print(f"=== fold {k + 1}/{folds}: train={len(inner_train)} "
              f"inner_val={len(inner_val)} held_out={len(heldout)} ===")
        res = train(data_dir, ckpt, seed=seed, split_seed=seed, device=device,
                    splits=(inner_train, inner_val, heldout), **train_kwargs)
        tm = load_trained(ckpt, device=device)
        probs, labels = predict_items(tm, heldout)
        per_fold.append({
            "fold": k, "checkpoint": ckpt, "threshold": tm.threshold,
            "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
            "inner_val_loss": res["val_loss"],
            "n_train": len(inner_train), "n_inner_val": len(inner_val),
            "n_heldout": len(heldout),
            **fold_metrics(probs, labels, tm.threshold),
            "heldout_items": _relative(heldout, data_dir),
        })

    summary = {
        "folds": folds, "seed": seed, "n_items": len(items),
        "inner_val_frac": VAL_FRAC,
        "train_options": dict(train_kwargs),
        "metrics": {key: _mean_std([f[key] for f in per_fold]) for key in METRIC_KEYS},
        "per_fold": per_fold,
    }
    with open(os.path.join(out_dir, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def _print_summary(summary):
    print(f"{'fold':>4} {'loss':>7} {'acc':>7} {'recall':>7} {'prec':>7} "
          f"{'auc':>7} {'thr':>7}")
    for f in summary["per_fold"]:
        print(f"{f['fold']:>4} {_fmt(f['loss']):>7} {_fmt(f['accuracy']):>7} "
              f"{_fmt(f['tumor_recall']):>7} {_fmt(f['tumor_precision']):>7} "
              f"{_fmt(f['roc_auc']):>7} {_fmt(f['threshold']):>7}")
    for key in METRIC_KEYS:
        m = summary["metrics"][key]
        print(f"{key}: {_fmt(m['mean'])} +- {_fmt(m['std'])} "
              f"(over {m['n_folds']} folds)")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42,
                   help="seed for the folds, inner split and training")
    p.add_argument("--arch", choices=list(ARCHS), default=DEFAULT_ARCH)
    p.add_argument("--strategy", choices=STRATEGIES, default="full")
    p.add_argument("--resize", choices=RESIZE_MODES, default="stretch")
    p.add_argument("--augment", choices=AUGMENT_MODES, default="current")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--head_epochs", type=int, default=10)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr", type=float, default=1e-5)
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--threshold_strategy", choices=THRESHOLD_STRATEGIES,
                   default="fixed")
    p.add_argument("--target_recall", type=float, default=0.95)
    return p


def main(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:
        summary = cross_validate(
            a.data_dir, a.out_dir, folds=a.folds, seed=a.seed, arch=a.arch,
            strategy=a.strategy, resize=a.resize, augment=a.augment,
            epochs=a.epochs, lr=a.lr, batch_size=a.batch_size, patience=a.patience,
            weight_decay=a.weight_decay, head_epochs=a.head_epochs,
            head_lr=a.head_lr, backbone_lr=a.backbone_lr,
            pretrained=not a.no_pretrained,
            threshold_strategy=a.threshold_strategy, target_recall=a.target_recall)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    _print_summary(summary)


if __name__ == "__main__":
    main()
