"""Ensemble several trained checkpoints by averaging P(tumor) on their shared
held-out test split, and report whether the ensemble beats its members.

All members must store the identical test split (and validation split, where
stored). Otherwise one member's training images could be another member's test
images, and the ensemble's test score would be inflated.
"""
import argparse
import json
import os

from sklearn.metrics import roc_auc_score

from brain_tumor.evaluate import compute_metrics
from brain_tumor.inference import (
    DEFAULT_THRESHOLD,
    apply_threshold,
    default_device,
    load_trained,
    predict_items,
)
from brain_tumor.model import load_checkpoint


def roc_auc(y_true, probs):
    """ROC AUC of P(tumor), or None when only one class is present."""
    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, probs))


def _split_set(items):
    return {(str(rel), int(label)) for rel, label in items}


def check_same_split(ckpts, paths):
    """Raise ValueError unless every checkpoint has the same test split, and
    the same validation split among checkpoints that store one."""
    ref_test = _split_set(ckpts[0]["test_items"])
    for ckpt, path in zip(ckpts[1:], paths[1:]):
        other = _split_set(ckpt["test_items"])
        if other != ref_test:
            raise ValueError(
                f"{path} has a different test split than {paths[0]} "
                f"({len(other - ref_test)} item(s) only in {path}, "
                f"{len(ref_test - other)} only in {paths[0]}); ensembling "
                "checkpoints trained on different splits would leak test "
                "images into the training of another member")
    with_val = [(c, p) for c, p in zip(ckpts, paths) if "val_items" in c]
    if with_val:
        ref_val, ref_path = _split_set(with_val[0][0]["val_items"]), with_val[0][1]
        for ckpt, path in with_val[1:]:
            if _split_set(ckpt["val_items"]) != ref_val:
                raise ValueError(
                    f"{path} has a different validation split than {ref_path}; "
                    "members must come from the same data split")


def _scores(y_true, probs, threshold):
    return {**compute_metrics(y_true, apply_threshold(probs, threshold)),
            "roc_auc": roc_auc(y_true, probs)}


def ensemble(checkpoint_paths, data_dir, tta=False, threshold=DEFAULT_THRESHOLD,
             device=None):
    """Average P(tumor) over `checkpoint_paths` on their shared test split.

    Each member is run with its own arch and resize mode. One `threshold` is
    applied to the ensemble and to every member (per-member tuned thresholds
    are reported as `checkpoint_threshold` but not averaged or used).
    """
    paths = [str(p) for p in checkpoint_paths]
    if len(paths) < 2:
        raise ValueError(f"an ensemble needs at least 2 checkpoints, got {len(paths)}")
    norm = [os.path.normcase(os.path.abspath(p)) for p in paths]
    if len(set(norm)) != len(norm):
        raise ValueError("the same checkpoint is listed more than once")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    device = default_device(device)

    check_same_split([load_checkpoint(p, "cpu") for p in paths], paths)

    members, member_probs, y_true, items, rels = [], [], None, None, None
    for path in paths:
        tm = load_trained(path, device)
        if items is None:
            # every member has the same split; use the first member's order
            rels = [str(rel) for rel, _ in tm.ckpt["test_items"]]
            items = [(os.path.join(data_dir, rel), int(label))
                     for rel, label in tm.ckpt["test_items"]]
            missing = [p for p, _ in items if not os.path.isfile(p)]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} of {len(items)} test images missing under "
                    f"'{data_dir}'; first missing: {missing[0]}")
            if not items:
                raise ValueError("the checkpoints' test split is empty")
        probs, labels = predict_items(tm, items, tta=tta)
        y_true = labels
        member_probs.append(probs)
        members.append({"checkpoint": path, "arch": tm.arch, "resize": tm.resize,
                        "checkpoint_threshold": tm.threshold,
                        **_scores(labels, probs, threshold)})
        del tm

    ens_probs = [sum(ps) / len(ps) for ps in zip(*member_probs)]
    predictions = [
        {"image": rel, "label": label, "prob": p,
         "predicted": int(p >= threshold), "member_probs": list(mp)}
        for rel, label, p, mp in zip(rels, y_true, ens_probs, zip(*member_probs))]
    return {"n_test": len(items), "threshold": threshold, "tta": bool(tta),
            "ensemble": _scores(y_true, ens_probs, threshold),
            "members": members, "predictions": predictions}


def _fmt(v, spec):
    return "n/a" if v is None else format(v, spec)


def _print_report(res):
    rows = [("ensemble", res["ensemble"])] + [
        (os.path.basename(m["checkpoint"]) + f" ({m['arch']}, {m['resize']})", m)
        for m in res["members"]]
    w = max(len(name) for name, _ in rows) + 2
    print(f"Test images: {res['n_test']}  threshold: {res['threshold']:.2f}  "
          f"TTA: {'on' if res['tta'] else 'off'}")
    print(f"{'model':<{w}}{'acc':>7}{'recall':>8}{'prec':>7}{'AUC':>7}{'FN':>5}{'FP':>5}")
    for name, m in rows:
        print(f"{name:<{w}}{m['accuracy']:>7.3f}{m['tumor_recall']:>8.3f}"
              f"{m['tumor_precision']:>7.3f}{_fmt(m['roc_auc'], '.3f'):>7}"
              f"{m['false_negatives']:>5}{m['false_positives']:>5}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Average P(tumor) of several checkpoints on their shared test split.")
    p.add_argument("--checkpoints", nargs="+", required=True,
                   help="2 or more checkpoints trained on the same split")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--tta", action="store_true",
                   help="average each member over the image and its left-right flip")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="tumor if mean P(tumor) >= threshold (default 0.5); "
                        "applied to the ensemble and every member")
    p.add_argument("--json", help="write the full results (with per-image probabilities) here")
    a = p.parse_args(argv)
    try:
        res = ensemble(a.checkpoints, a.data_dir, tta=a.tta, threshold=a.threshold)
    except (ValueError, OSError, RuntimeError) as e:
        # OSError: missing/corrupt image or checkpoint; RuntimeError: weights
        # that do not fit the stored arch
        p.error(str(e))
    _print_report(res)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Results saved to {a.json}")
    return res


if __name__ == "__main__":
    main()
