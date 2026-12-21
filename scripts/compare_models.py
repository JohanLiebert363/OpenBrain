"""Compare the raw-image and cleaned-image models trained on the joint split.

  python scripts/compare_models.py --split outputs/joint_split.json \
      --raw_ckpt checkpoints/mix_raw_joint.pt --clean_ckpt checkpoints/mix_clean.pt \
      --out_dir outputs/compare

Writes, under --out_dir:
  <name>_per_image.csv / <name>_metrics.json   (brain_tumor.evaluate, same test split)
  <name>_per_source.json                       (brain_tumor.source_eval)
  raw_model_on_clean_images_per_image.csv      (diagnostic, see below)
  no_anatomy_baselines.json                    (train split -> test split)
  summary.md

Diagnostic: the raw-image model is also run on the CLEANED test images. If it
relied on cues that cleaning removed (borders, framing, background), its
scores should drop there.
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor.audit import FEATURE_SETS, image_features  # noqa: E402
from brain_tumor.evaluate import evaluate  # noqa: E402
from brain_tumor.inference import apply_threshold, load_trained, predict_items  # noqa: E402
from brain_tumor.source_eval import format_table, per_source_metrics, source_of  # noqa: E402


def write_csv(path, items, probs, preds):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "prob", "pred"])
        for (p, l), pr, yp in zip(items, probs, preds):
            w.writerow([p, l, f"{pr:.6f}", int(yp)])


def baselines(sp, which, root):
    feats = {}
    for k in ("train", "test"):
        feats[k] = [(image_features(os.path.join(root, p)), int(l), source_of(p))
                    for p, l in sp[which][k]]
    out = {}
    for name, cols in FEATURE_SETS.items():
        Xtr = np.array([[f[c] for c in cols] for f, _, _ in feats["train"]], float)
        ytr = np.array([l for _, l, _ in feats["train"]])
        Xte = np.array([[f[c] for c in cols] for f, _, _ in feats["test"]], float)
        yte = np.array([l for _, l, _ in feats["test"]])
        ste = np.array([s for _, _, s in feats["test"]])
        clf = HistGradientBoostingClassifier(random_state=0, max_iter=200).fit(Xtr, ytr)
        pr = clf.predict_proba(Xte)[:, 1]
        res = {"ALL": round(float(roc_auc_score(yte, pr)), 4),
               "constant_features": bool(np.all(np.nanmax(Xtr, 0) == np.nanmin(Xtr, 0)))}
        for s in sorted(set(ste)):
            m = ste == s
            if len(set(yte[m])) == 2:
                res[s] = round(float(roc_auc_score(yte[m], pr[m])), 4)
        out[name] = res
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--raw_ckpt", required=True)
    p.add_argument("--clean_ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.split) as f:
        sp = json.load(f)
    summary = ["# Raw vs cleaned model, joint leak-free split", ""]
    per_source = {}
    for name, ck, root in (("raw_model", a.raw_ckpt, sp["raw_dir"]),
                           ("clean_model", a.clean_ckpt, sp["clean_dir"])):
        csv_path = os.path.join(a.out_dir, f"{name}_per_image.csv")
        evaluate(ck, root, json_path=os.path.join(a.out_dir, f"{name}_metrics.json"),
                 per_image_csv=csv_path)
        import csv
        with open(csv_path, newline="") as f:
            per_source[name] = per_source_metrics(list(csv.DictReader(f)))
        with open(os.path.join(a.out_dir, f"{name}_per_source.json"), "w") as f:
            json.dump(per_source[name], f, indent=2)
        summary += [f"## {name} ({ck}, images from {root})", "```",
                    format_table(per_source[name]), "```", ""]

    # diagnostic: raw model on cleaned test images
    tm = load_trained(a.raw_ckpt)
    items = [(os.path.join(sp["clean_dir"], p), int(l)) for p, l in sp["clean"]["test"]]
    probs, ys = predict_items(tm, items)
    preds = [int(v) for v in apply_threshold(probs, tm.threshold)]
    diag_csv = os.path.join(a.out_dir, "raw_model_on_clean_images_per_image.csv")
    write_csv(diag_csv, items, probs, preds)
    import csv
    with open(diag_csv, newline="") as f:
        per_source["raw_model_on_clean_images"] = per_source_metrics(list(csv.DictReader(f)))
    summary += ["## Diagnostic: raw model on CLEANED test images", "```",
                format_table(per_source["raw_model_on_clean_images"]), "```", ""]

    bl = {w: baselines(sp, w, sp[f"{w}_dir"]) for w in ("raw", "clean")}
    with open(os.path.join(a.out_dir, "no_anatomy_baselines.json"), "w") as f:
        json.dump(bl, f, indent=2)
    summary += ["## No-anatomy baselines (trained on train split, ROC AUC on test split)", ""]
    for w, res in bl.items():
        summary.append(f"### {w} images")
        for name, r in res.items():
            summary.append(f"- {name}: " + ", ".join(f"{k}={v}" for k, v in r.items()))
        summary.append("")
    text = "\n".join(summary)
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
