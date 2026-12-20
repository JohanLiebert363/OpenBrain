"""Evaluate a trained checkpoint on its stored held-out test split.

A test image is called tumor when P(tumor) >= threshold. The threshold is the
one stored in the checkpoint (0.5 for checkpoints that store none) unless
--threshold overrides it. At 0.5 this matches the old argmax rule except on an
exact 0.5/0.5 tie, which now counts as tumor.

Reports the confusion matrix, threshold metrics with Wilson and bootstrap
confidence intervals, ROC AUC, PR AUC, Brier score and expected calibration
error; saves confusion-matrix, ROC, PR and reliability plots next to the
checkpoint and writes every number to a JSON file.
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from brain_tumor import metrics as M  # noqa: E402
from brain_tumor.inference import apply_threshold, load_trained, predict_items  # noqa: E402

SMALL_TEST_SET = 100
N_BINS = 10
MAX_LISTED_ERRORS = 10


def compute_metrics(y_true, y_pred):
    """Metrics of hard predictions. Undefined ratios (empty denominator) are
    reported as 0.0, as sklearn's zero_division=0 did in v0.1."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    m = M.threshold_metrics(y_true, y_pred)
    return {
        "confusion_matrix": cm.tolist(),
        "false_negatives": int(cm[1][0]),   # tumors predicted as no_tumor
        "false_positives": int(cm[0][1]),   # healthy scans flagged as tumor
        **{k: (m[k] or 0.0) for k in ("tumor_recall", "tumor_precision", "accuracy",
                                      "specificity", "npv", "f1")},
    }


# ---- plots -------------------------------------------------------------------

def _save_confusion_matrix(cm, class_names, path):
    fig, ax = plt.subplots(figsize=(4, 4))
    try:
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)), labels=class_names)
        ax.set_yticks(range(len(class_names)), labels=class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        top = max(max(r) for r in cm) or 1
        for i, row in enumerate(cm):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center",
                        color="white" if v > top / 2 else "black")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)


def _save_roc(pts, auc, point, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    try:
        ax.plot(pts["fpr"], pts["tpr"], label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", label="chance")
        ax.plot(*point, "o", color="black", label="chosen threshold")
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("True positive rate (tumor recall)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)


def _save_pr(pts, ap, point, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    try:
        ax.step(pts["recall"], pts["precision"], where="post",
                label=f"PR (AP = {ap:.3f})")
        ax.axhline(pts["prevalence"], ls="--", color="grey",
                   label=f"chance (prevalence {pts['prevalence']:.2f})")
        ax.plot(*point, "o", color="black", label="chosen threshold")
        ax.set_xlabel("Tumor recall")
        ax.set_ylabel("Tumor precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)


def _save_calibration(bins, y_true, probs, ece, path):
    fig, (ax, hx) = plt.subplots(2, 1, figsize=(4.5, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    try:
        used = [b for b in bins if b["count"]]
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
        ax.plot([b["mean_prob"] for b in used], [b["frac_pos"] for b in used],
                "o-", label=f"model (ECE = {ece:.3f})")
        ax.set_ylabel("Observed tumor fraction")
        ax.set_ylim(0, 1.02)
        ax.set_title("Reliability diagram")
        ax.legend(loc="upper left")
        edges = [bins[0]["lower"]] + [b["upper"] for b in bins]
        for label, name in ((0, "no_tumor"), (1, "tumor")):
            hx.hist([p for p, y in zip(probs, y_true) if y == label], bins=edges,
                    alpha=0.6, label=name)
        hx.set_xlabel("Predicted P(tumor)")
        hx.set_ylabel("Images")
        hx.set_xlim(0, 1)
        hx.legend(loc="upper center")
        fig.tight_layout()
        fig.savefig(path)
    finally:
        plt.close(fig)


# ---- report ------------------------------------------------------------------

def _fmt(v, digits=3):
    return "n/a" if v is None else f"{v:.{digits}f}"


def _fmt_ci(lo, hi):
    return "n/a" if lo is None else f"[{lo:.3f}, {hi:.3f}]"


def _print_report(res, class_names):
    cm = res["confusion_matrix"]
    n_tumor, n_healthy = sum(cm[1]), sum(cm[0])
    w = max(len(n) for n in class_names) + 2
    src = "override" if res["threshold_source"] == "override" else "from checkpoint"
    print(f"Test images: {res['n_test']} ({n_tumor} tumor, {n_healthy} no_tumor)")
    print(f"Decision rule: tumor if P(tumor) >= {res['threshold']:.3f} ({src}); "
          f"test-time flip augmentation: {'on' if res['tta'] else 'off'}")
    if res["n_test"] < SMALL_TEST_SET:
        print(f"NOTE: small test set ({res['n_test']} images, under {SMALL_TEST_SET}): "
              f"one image moves accuracy by {100 / res['n_test']:.1f} points. "
              "Read the confidence intervals, not the point estimates.")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(" " * w + "".join(f"{n:>{w}}" for n in class_names))
    for name, row in zip(class_names, cm):
        print(f"{name:<{w}}" + "".join(f"{v:>{w}}" for v in row))
    print(f"False negatives (missed tumors): {res['false_negatives']} of {n_tumor}")
    print(f"False positives (false alarms):  {res['false_positives']} of {n_healthy}")
    missed = res["missed_tumors"]
    if missed:
        shown = missed[:MAX_LISTED_ERRORS]
        print(f"Missed tumors, most confidently missed first "
              f"({len(shown)} of {len(missed)}):")
        for m in shown:
            print(f"  P(tumor)={m['prob']:.3f}  {m['path']}")

    ci = res["confidence_intervals"]
    pct = round(100 * (1 - ci["alpha"]))
    boot = ci["bootstrap"]
    print()
    print(f"{'Metric':<18}{'value':>8}   {f'{pct}% CI (Wilson)':<20}"
          f"{f'{pct}% CI (bootstrap)':<20}")
    rows = [("Tumor recall", "tumor_recall"), ("Tumor precision", "tumor_precision"),
            ("Specificity", "specificity"), ("NPV", "npv"), ("Accuracy", "accuracy"),
            ("F1", "f1"), ("ROC AUC", "roc_auc"), ("PR AUC", "pr_auc")]
    for label, key in rows:
        wil = ci["wilson"].get(key)
        wtxt = _fmt_ci(wil["low"], wil["high"]) if wil else ""
        b = boot["metrics"].get(key) if boot else None
        btxt = _fmt_ci(b["low"], b["high"]) if b else ""
        if b and b["n_used"] < boot["n_boot"] and b["n_used"]:
            btxt += f" (used {b['n_used']}/{boot['n_boot']})"
        print(f"{label:<18}{_fmt(res[key]):>8}   {wtxt:<20}{btxt}")
    print(f"{'Brier score':<18}{_fmt(res['brier']):>8}   (0 is perfect; lower is better)")
    print(f"{'ECE':<18}{_fmt(res['ece']):>8}   ({N_BINS} equal-width bins)")
    if boot is None:
        print("(bootstrap disabled: --n_boot 0)")
    else:
        print(f"(bootstrap: {boot['n_boot']} resamples of the test cases, seed "
              f"{boot['seed']}; Wilson is more reliable for proportions on small sets)")
    print()
    for key, what in (("confusion_matrix_path", "Confusion matrix"),
                      ("roc_curve_path", "ROC curve"), ("pr_curve_path", "PR curve"),
                      ("calibration_path", "Reliability diagram"),
                      ("per_image_csv_path", "Per-image predictions"),
                      ("json_path", "Metrics JSON")):
        if res.get(key):
            print(f"{what} saved to {res[key]}")


# ---- main entry points -------------------------------------------------------

def _operating_point(y_true, y_pred):
    tn, fp, fn, tp = M.confusion_counts(y_true, y_pred)
    fpr = fp / (fp + tn) if fp + tn else 0.0
    tpr = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 1.0
    return (fpr, tpr), (tpr, prec)


def _write_csv(path, rows):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "prob", "pred"])
        for r in rows:
            w.writerow([r["path"], r["label"], f"{r['prob']:.6f}", r["pred"]])


def evaluate(checkpoint_path, data_dir, device=None, threshold=None, tta=False,
             n_boot=2000, json_path=None, per_image_csv=None, alpha=0.05, seed=0):
    """Evaluate the checkpoint on its test split; print a report, save plots
    and a JSON file next to the checkpoint, and return the same dict."""
    if threshold is not None and not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold}")
    if n_boot < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot}")
    try:
        tm = load_trained(checkpoint_path, device)
    except RuntimeError as e:   # load_state_dict: missing / unexpected / wrong-shape keys
        raise ValueError(f"checkpoint {checkpoint_path} does not match the model "
                         f"architecture: {e}") from e
    thr = tm.threshold if threshold is None else float(threshold)
    class_names = tm.class_names

    items = [(os.path.join(data_dir, rel), int(label))
             for rel, label in tm.ckpt["test_items"]]
    missing = [p for p, _ in items if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(items)} test images missing under "
            f"'{data_dir}'; first missing: {missing[0]}")

    try:
        probs, y_true = predict_items(tm, items, tta=tta)
    except OSError as e:        # PIL.UnidentifiedImageError, truncated files, ...
        raise OSError(f"could not read a test image under '{data_dir}': {e}") from e
    probs = [float(p) for p in probs]
    y_true = [int(y) for y in y_true]
    y_pred = [int(v) for v in apply_threshold(probs, thr)]

    metrics = compute_metrics(y_true, y_pred)
    roc_auc = M.roc_auc(y_true, probs)
    pr_auc = M.average_precision(y_true, probs)
    bins = M.reliability_bins(y_true, probs, N_BINS)
    ece = M.expected_calibration_error(y_true, probs, N_BINS)
    boot = None
    if n_boot:
        boot = {"n_boot": int(n_boot), "seed": seed, "method": "percentile",
                "metrics": M.bootstrap_cis(y_true, probs, thr, n_boot=n_boot,
                                           alpha=alpha, seed=seed,
                                           metrics=M.DEFAULT_BOOTSTRAP_METRICS
                                           + ("npv", "f1", "pr_auc"))}
    per_image = [{"path": p, "label": y, "prob": pr, "pred": yp}
                 for (p, _), y, pr, yp in zip(items, y_true, probs, y_pred)]
    missed = sorted((r for r in per_image if r["label"] == 1 and r["pred"] == 0),
                    key=lambda r: r["prob"])
    false_alarms = sorted((r for r in per_image if r["label"] == 0 and r["pred"] == 1),
                          key=lambda r: -r["prob"])

    base = os.path.splitext(checkpoint_path)[0]
    paths = {"confusion_matrix_path": base + "_confusion_matrix.png",
             "roc_curve_path": None, "pr_curve_path": None,
             "calibration_path": base + "_calibration.png",
             "json_path": json_path or base + "_metrics.json",
             "per_image_csv_path": per_image_csv}
    _save_confusion_matrix(metrics["confusion_matrix"], class_names,
                           paths["confusion_matrix_path"])
    roc_pt, pr_pt = _operating_point(y_true, y_pred)
    if roc_auc is not None:
        paths["roc_curve_path"] = base + "_roc.png"
        _save_roc(M.roc_curve_points(y_true, probs), roc_auc, roc_pt,
                  paths["roc_curve_path"])
        paths["pr_curve_path"] = base + "_pr.png"
        _save_pr(M.pr_curve_points(y_true, probs), pr_auc, pr_pt, paths["pr_curve_path"])
    _save_calibration(bins, y_true, probs, ece, paths["calibration_path"])
    if per_image_csv:
        errors = {id(r) for r in missed + false_alarms}
        _write_csv(per_image_csv, missed + false_alarms
                   + [r for r in per_image if id(r) not in errors])

    res = {
        **metrics,
        "n_test": len(items),
        "threshold": float(thr),
        "threshold_source": "checkpoint" if threshold is None else "override",
        "tta": bool(tta),
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "brier": M.brier_score(y_true, probs), "ece": ece,
        "confidence_intervals": {"alpha": float(alpha),
                                 "wilson": M.proportion_cis(y_true, y_pred, alpha),
                                 "bootstrap": boot},
        "calibration_bins": bins,
        "missed_tumors": missed,
        "false_alarms": false_alarms,
        "small_test_set": len(items) < SMALL_TEST_SET,
        **paths,
    }
    _print_report(res, class_names)

    d = os.path.dirname(paths["json_path"])
    if d:
        os.makedirs(d, exist_ok=True)
    with open(paths["json_path"], "w") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate on the checkpoint's test split.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--threshold", type=float, default=None,
                   help="call tumor when P(tumor) >= this; default: the "
                        "checkpoint's stored threshold (0.5 if none)")
    p.add_argument("--tta", action="store_true",
                   help="average P(tumor) over the image and its left-right flip")
    p.add_argument("--n_boot", type=int, default=2000,
                   help="bootstrap resamples for confidence intervals (0 disables)")
    p.add_argument("--json", default=None,
                   help="metrics JSON path (default: <checkpoint>_metrics.json)")
    p.add_argument("--per_image_csv", default=None,
                   help="write path,label,prob,pred per test image, errors first")
    a = p.parse_args(argv)
    try:
        evaluate(a.checkpoint, a.data_dir, threshold=a.threshold, tta=a.tta,
                 n_boot=a.n_boot, json_path=a.json, per_image_csv=a.per_image_csv)
    except (ValueError, OSError, RuntimeError) as e:
        # OSError covers FileNotFoundError and unreadable / corrupt images
        p.error(str(e))


if __name__ == "__main__":
    main()
