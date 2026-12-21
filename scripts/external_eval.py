"""External test on PMRAM (Bangladeshi hospitals): a source none of the
models was trained on. Nothing here is tuned on these images.

    python scripts/external_eval.py --data data/external/pmram --out outputs/external_pmram

1. Overlap check: near-duplicates between PMRAM and data_mix (the training
   pool), with the same dHash / correlation rule as the splitter. Any hit is
   excluded and reported.
2. Tumor / no-tumor: each checkpoint through the same Analyzer as the app
   (brain crop if the checkpoint needs it, calibration + not-MRI check if it
   has a trust sidecar).
3. Tumor type: the subtype model on every PMRAM tumor image.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brain_tumor.analyzer import Analyzer  # noqa: E402
from brain_tumor.data import (NEAR_DUP_CORR, NEAR_DUP_HASH_BITS, _fingerprint,  # noqa: E402
                              build_transforms, load_grayscale, scan_dataset)
from brain_tumor.metrics import (expected_calibration_error, roc_auc,  # noqa: E402
                                 wilson_interval)
from brain_tumor.standardize import standardize_gray  # noqa: E402
from brain_tumor.subtype import SUBTYPES, load_subtype, subtype_probs  # noqa: E402


def fingerprints(paths):
    out = []
    for p in paths:
        _, d, v = _fingerprint(p)
        out.append((d, v))
    return out


def cross_duplicates(ext_fps, train_fps):
    """Indices of external images with a near-duplicate in the training pool."""
    ok_t = [f for f in train_fps if f[0] is not None and f[1] is not None]
    H = np.stack([f[0] for f in ok_t]).astype(np.int16)
    V = np.stack([f[1] for f in ok_t]).astype(np.float32)
    hits = []
    for i, (d, v) in enumerate(ext_fps):
        if d is None or v is None:
            continue
        dist = (H != d.astype(np.int16)).sum(1)
        cor = V @ v.astype(np.float32) / V.shape[1]
        if ((dist <= NEAR_DUP_HASH_BITS) | (cor >= NEAR_DUP_CORR)).any():
            hits.append(i)
    return hits


def type_of(path):
    parts = path.replace("\\", "/").split("/")
    sub = parts[-2]
    return sub.replace("pmram_", "") if sub.startswith("pmram_") else None


def binary_metrics(y, prob, pred):
    y, prob, pred = np.asarray(y), np.asarray(prob), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"n": len(y), "accuracy": (tp + tn) / len(y),
            "sensitivity": tp / (tp + fn), "sensitivity_ci": wilson_interval(tp, tp + fn),
            "specificity": tn / (tn + fp), "specificity_ci": wilson_interval(tn, tn + fp),
            "auc": roc_auc(y, prob), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external/pmram")
    ap.add_argument("--train_pool", default="data_mix")
    ap.add_argument("--models", nargs="+", default=["checkpoints/mix_clean.pt",
                                                     "checkpoints/mix_raw_joint.pt"])
    ap.add_argument("--subtype", default="checkpoints/subtype_clean.pt")
    ap.add_argument("--out", default="outputs/external_pmram")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    items = scan_dataset(a.data)  # [(path, 0/1)]
    print(f"{len(items)} external images")
    train_paths = [p for p, _ in scan_dataset(a.train_pool)]
    print(f"overlap check against {len(train_paths)} training-pool images ...")
    dups = cross_duplicates(fingerprints([p for p, _ in items]), fingerprints(train_paths))
    print(f"{len(dups)} external images have a near-duplicate in the training pool")
    drop = set(dups)
    items = [it for i, it in enumerate(items) if i not in drop]
    summary = {"n_external": len(items) + len(drop), "n_overlap_excluded": len(drop),
               "n_evaluated": len(items), "models": {}}

    for ck in a.models:
        name = os.path.splitext(os.path.basename(ck))[0]
        an = Analyzer.from_checkpoint(ck, subtype_path=None)
        rows = []
        for p, y in items:
            r = an.analyze_path(p)
            rows.append({**r, "label": y, "type": type_of(p) or "none"})
        y = [r["label"] for r in rows]
        res = {"brain_crop": an.standardize, "calibrated": an.trust is not None,
               "raw": binary_metrics(y, [r["raw_prob"] for r in rows],
                                     [int(r["prediction"] == "tumor") for r in rows])}
        res["recall_by_type"] = {}
        for t in SUBTYPES:
            hits = [r["prediction"] == "tumor" for r in rows if r["type"] == t]
            res["recall_by_type"][t] = float(np.mean(hits)) if hits else None  # None: absent
        res["ece_raw"] = expected_calibration_error(y, [r["raw_prob"] for r in rows])
        if an.trust:
            res["ece_calibrated"] = expected_calibration_error(y, [r["tumor_prob"] for r in rows])
            v = [r["verdict"] for r in rows]
            res["verdicts"] = {k: int(sum(x == k for x in v))
                               for k in ("tumor", "no_tumor", "unsure", "not_mri")}
            sure = [r for r in rows if r["verdict"] in ("tumor", "no_tumor")]
            res["accuracy_when_sure"] = float(np.mean(
                [(r["verdict"] == "tumor") == (r["label"] == 1) for r in sure])) if sure else None
            res["not_mri_fraction"] = res["verdicts"]["not_mri"] / len(rows)
        summary["models"][name] = res
        with open(os.path.join(a.out, f"{name}_rows.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, json.dumps(res["raw"], default=float))

    if a.subtype and os.path.exists(a.subtype):
        sm = load_subtype(a.subtype)
        tf = build_transforms(False)
        conf = np.zeros((3, 3), dtype=int)
        for p, y in items:
            t = type_of(p)
            if t not in SUBTYPES:
                continue
            img = standardize_gray(load_grayscale(p))[0].convert("L")
            probs = subtype_probs(sm, tf(img).unsqueeze(0))
            conf[SUBTYPES.index(t), int(np.argmax(probs))] += 1
        summary["subtype"] = {
            "n": int(conf.sum()), "accuracy": float(np.trace(conf) / conf.sum()),
            "recall": {t: (float(conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
                       for i, t in enumerate(SUBTYPES)},
            "confusion": conf.tolist(), "confusion_axes": "rows=true, cols=predicted"}
        print("subtype", json.dumps(summary["subtype"]))

    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"wrote {a.out}/summary.json")


if __name__ == "__main__":
    main()
