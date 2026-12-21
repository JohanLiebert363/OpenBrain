"""Per-source test metrics from evaluate's per-image CSV.

Data folders are laid out as <root>/<class>/<source>/...; the source is the
folder right after the class folder. Sources with only one class (e.g. the
tumor-only figshare/SARTAJ images) get recall but no specificity or AUC, and
are flagged binary_evaluable=False: they cannot show tumor-vs-no-tumor skill.

CLI:  python -m brain_tumor.source_eval --csv outputs/x_per_image.csv [--json out.json]
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

CLASS_DIRS = ("tumor", "no_tumor")


def source_of(path):
    parts = str(path).replace("\\", "/").split("/")
    idx = [i for i, p in enumerate(parts[:-1]) if p in CLASS_DIRS]
    if not idx or idx[-1] + 1 >= len(parts) - 1:
        return "(none)"
    s = parts[idx[-1] + 1]
    return "figshare_sartaj" if s.startswith("figshare_sartaj") else s


def _ratio(a, b):
    return float(a / b) if b else None


def metrics_for(rows):
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["prob"]) for r in rows])
    yp = np.array([int(r["pred"]) for r in rows])
    tp = int(((yp == 1) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    rec, prec = _ratio(tp, tp + fn), _ratio(tp, tp + fp)
    both = bool(tp + fn) and bool(tn + fp)
    return {
        "n": len(rows), "n_tumor": tp + fn, "n_no_tumor": tn + fp,
        "recall": rec, "specificity": _ratio(tn, tn + fp), "precision": prec,
        "f1": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None and rec is not None else None),
        "accuracy": _ratio(tp + tn, len(rows)),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],   # rows true no/yes, cols pred
        "missed_tumors": fn, "false_alarms": fp, "binary_evaluable": both,
    }


def per_source_metrics(rows):
    by = defaultdict(list)
    for r in rows:
        by[source_of(r["path"])].append(r)
    out = {s: metrics_for(rs) for s, rs in sorted(by.items())}
    out["ALL"] = metrics_for(rows)
    return out


def read_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def format_table(res):
    f = lambda v: "-" if v is None else f"{v:.3f}"
    lines = [f"{'source':16s} {'n':>5s} {'tumor':>6s} {'no_t':>5s} {'recall':>7s} {'missed':>6s} "
             f"{'specif':>7s} {'f_alarm':>7s} {'prec':>6s} {'F1':>6s} {'acc':>6s} {'AUC':>6s}"]
    for s, m in res.items():
        note = "" if m["binary_evaluable"] else "  (one class only: no binary evidence)"
        lines.append(f"{s:16s} {m['n']:5d} {m['n_tumor']:6d} {m['n_no_tumor']:5d} "
                     f"{f(m['recall']):>7s} {m['missed_tumors']:6d} {f(m['specificity']):>7s} "
                     f"{m['false_alarms']:7d} {f(m['precision']):>6s} {f(m['f1']):>6s} "
                     f"{f(m['accuracy']):>6s} {f(m['roc_auc']):>6s}{note}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Per-source metrics from a per-image CSV.")
    p.add_argument("--csv", required=True)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    res = per_source_metrics(read_rows(a.csv))
    print(format_table(res))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
