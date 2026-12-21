"""Shortcut audit: can the label be predicted from things that are not anatomy?

For a dataset laid out as <root>/<class>/<source>/..., it reports
  * dimension, file-format and colour-mode distributions per source x class;
  * background / foreground intensity statistics per source x class;
  * exact and near-duplicate groups (label conflicts, cross-source groups);
  * source/class association (Cramer's V, and how well source alone
    predicts the label);
  * "no-anatomy" baselines: a gradient-boosted classifier trained on one
    feature family at a time, scored by 5-fold out-of-fold ROC AUC with
    near-duplicate groups kept inside one fold. Scored on all images and
    within each source that has both classes (the only place a shortcut
    cannot hide behind source):
      geometry          width, height, aspect ratio of the stored file
      content_geometry  head bounding box size/aspect and mask area,
                        relative to the image (what survives cropping)
      encoding          format, mode, file size, bytes/pixel, JPEG blockiness
      background        border mean/std, background fraction

An AUC near 0.5 means the family carries no label information; near 1.0
means a model could classify without looking at the brain. Constant feature
sets (e.g. geometry after resizing everything to 224x224) score exactly 0.5
and are flagged constant_features=True: that is trivially true, not evidence.

CLI:  python -m brain_tumor.audit --data_dir data_mix --json outputs/audit_data_mix.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_grayscale, near_duplicate_groups, scan_dataset
from .source_eval import source_of
from .standardize import _border, brain_mask, mask_bbox

FORMATS = ["PNG", "JPEG", "BMP", "TIFF", "GIF", "WEBP"]
MODES = ["L", "RGB", "RGBA", "P", "LA", "I;16", "I", "F", "CMYK"]
FEATURE_SETS = {
    "geometry": ["width", "height", "aspect"],
    "content_geometry": ["content_w_frac", "content_h_frac", "content_aspect", "mask_frac"],
    "encoding": ["format_code", "mode_code", "file_size", "bytes_per_pixel", "jpeg_blockiness"],
    "background": ["border_mean", "border_std", "background_frac"],
}


def _blockiness(a):
    """Mean gradient across 8-px block boundaries / mean gradient elsewhere
    (both axes). About 1 for unblocked images, >1 for JPEG blocking."""
    a = a.astype(np.float64)
    if min(a.shape) < 17:
        return float("nan")
    dx = np.abs(np.diff(a, axis=1))
    dy = np.abs(np.diff(a, axis=0))
    bx = (np.arange(dx.shape[1]) % 8) == 7
    by = (np.arange(dy.shape[0]) % 8) == 7
    on = np.concatenate([dx[:, bx].ravel(), dy[by].ravel()]).mean()
    off = np.concatenate([dx[:, ~bx].ravel(), dy[~by].ravel()]).mean()
    return float(on / off) if off > 0 else float("nan")


def image_features(path):
    path = str(path)
    with Image.open(path) as im:
        fmt, mode, (w, h) = im.format, im.mode, im.size
    size = os.path.getsize(path)
    a = np.asarray(load_grayscale(path))
    b = _border(a.astype(np.float64))
    bg = float(np.median(b))
    f = {"format": fmt, "mode": mode, "width": w, "height": h, "aspect": w / h,
         "file_size": size, "bytes_per_pixel": size / (w * h),
         "format_code": FORMATS.index(fmt) if fmt in FORMATS else -1,
         "mode_code": MODES.index(mode) if mode in MODES else -1,
         "jpeg_blockiness": _blockiness(a),
         "border_mean": float(b.mean()), "border_std": float(b.std()),
         "background_frac": float((np.abs(a.astype(np.float64) - bg) <= 10).mean())}
    mask, _ = brain_mask(a)
    if mask is None:
        f.update(mask_frac=np.nan, fg_mean=np.nan, fg_std=np.nan,
                 content_w_frac=np.nan, content_h_frac=np.nan, content_aspect=np.nan)
    else:
        x0, y0, x1, y1 = mask_bbox(mask)
        fg = a[mask].astype(np.float64)
        f.update(mask_frac=float(mask.mean()), fg_mean=float(fg.mean()), fg_std=float(fg.std()),
                 content_w_frac=(x1 - x0) / w, content_h_frac=(y1 - y0) / h,
                 content_aspect=(x1 - x0) / (y1 - y0))
    return f


def baseline_auc(X, y, groups, n_splits=5, seed=0):
    """Out-of-fold ROC AUC / accuracy of a gradient-boosted classifier on X,
    with each group confined to one fold."""
    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    res = {"n": int(len(y)), "auc": None, "accuracy": None,
           "constant_features": bool(np.all(np.nanmax(X, 0) == np.nanmin(X, 0)))
           if len(X) else True}
    counts = Counter(y.tolist())
    if len(counts) < 2:
        return res
    k = min(n_splits, min(counts.values()))
    if k < 2:
        return res
    oof = np.full(len(y), np.nan)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, groups):
        if len(set(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        clf = HistGradientBoostingClassifier(random_state=seed, max_iter=200)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    res["auc"] = float(roc_auc_score(y, oof))
    res["accuracy"] = float(((oof >= 0.5) == y).mean())
    return res


def cramers_v(a, b):
    ca, cb = sorted(set(a)), sorted(set(b))
    t = np.zeros((len(ca), len(cb)))
    for x, z in zip(a, b):
        t[ca.index(x), cb.index(z)] += 1
    if min(t.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1))))


def _q(v):
    v = np.asarray([x for x in v if not (isinstance(x, float) and np.isnan(x))], float)
    if not len(v):
        return None
    return [round(float(np.percentile(v, q)), 4) for q in (10, 50, 90)]


def audit_dataset(data_dir, progress=False):
    items = scan_dataset(str(data_dir))
    rows = []
    for i, (p, label) in enumerate(items):
        f = image_features(p)
        f.update(path=os.path.relpath(p, data_dir), label=int(label), source=source_of(p))
        rows.append(f)
        if progress and (i + 1) % 1000 == 0:
            print(f"  features {i + 1}/{len(items)}", flush=True)
    if progress:
        print("  near-duplicate grouping ...", flush=True)
    gid = {}
    groups = near_duplicate_groups(items)
    for g_i, g in enumerate(groups):
        for p, _ in g:
            gid[os.path.relpath(p, data_dir)] = g_i
    multi = [g for g in groups if len(g) > 1]
    by_path = {r["path"]: r for r in rows}
    dup = {"n_groups": len(groups), "n_multi_image_groups": len(multi),
           "n_images_in_multi_groups": sum(len(g) for g in multi),
           "label_conflict_groups": sum(1 for g in multi if len({l for _, l in g}) > 1),
           "cross_source_groups": sum(1 for g in multi if len({source_of(p) for p, _ in g}) > 1)}

    cells = defaultdict(list)
    for r in rows:
        cells[(r["source"], "tumor" if r["label"] else "no_tumor")].append(r)
    per_cell = {}
    for (s, c), rs in sorted(cells.items()):
        sizes = Counter((r["width"], r["height"]) for r in rs)
        per_cell[f"{s}/{c}"] = {
            "n": len(rs), "n_unique_sizes": len(sizes),
            "top_sizes": [[f"{w}x{h}", n] for (w, h), n in sizes.most_common(3)],
            "pct_square": round(100 * np.mean([r["width"] == r["height"] for r in rs]), 1),
            "formats": dict(Counter(r["format"] for r in rs)),
            "modes": dict(Counter(r["mode"] for r in rs)),
            **{k: _q([r[k] for r in rs]) for k in
               ("width", "height", "aspect", "bytes_per_pixel", "jpeg_blockiness",
                "border_mean", "background_frac", "fg_mean", "fg_std", "mask_frac",
                "content_aspect")},
        }

    srcs = [r["source"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    rate = {s: labels[[x == s for x in srcs]].mean() for s in set(srcs)}
    assoc = {"cramers_v_source_label": round(cramers_v(srcs, labels.tolist()), 4),
             "source_only_auc": round(float(roc_auc_score(labels, [rate[s] for s in srcs])), 4),
             "tumor_rate_by_source": {s: round(float(v), 4) for s, v in sorted(rate.items())}}

    scopes = {"ALL": rows}
    for s in sorted(set(srcs)):
        rs = [r for r in rows if r["source"] == s]
        if len({r["label"] for r in rs}) == 2:
            scopes[s] = rs
    baselines = {}
    for scope, rs in scopes.items():
        y = [r["label"] for r in rs]
        g = [gid[r["path"]] for r in rs]
        baselines[scope] = {name: baseline_auc([[r[c] for c in cols] for r in rs], y, g)
                            for name, cols in FEATURE_SETS.items()}
    return {"data_dir": str(data_dir), "n_images": len(rows), "duplicates": dup,
            "association": assoc, "per_source_class": per_cell, "baselines": baselines}


def format_report(rep):
    out = [f"## Audit of {rep['data_dir']} ({rep['n_images']} images)", "",
           "### No-anatomy baselines (out-of-fold ROC AUC; 0.5 = no information)", "",
           "| scope | " + " | ".join(FEATURE_SETS) + " |",
           "|---|" + "---|" * len(FEATURE_SETS)]
    for scope, b in rep["baselines"].items():
        cell = lambda r: ("-" if r["auc"] is None else
                          f"{r['auc']:.3f}" + (" (constant)" if r["constant_features"] else ""))
        out.append(f"| {scope} (n={b['geometry']['n']}) | "
                   + " | ".join(cell(b[k]) for k in FEATURE_SETS) + " |")
    a = rep["association"]
    out += ["", f"Source/label Cramer's V = {a['cramers_v_source_label']}, "
                f"source-only AUC = {a['source_only_auc']}; tumor rate by source: "
                f"{a['tumor_rate_by_source']}", "", f"Duplicates: {rep['duplicates']}", "",
            "### Per source x class", "",
            "| cell | n | sizes (unique / top) | %square | formats | modes | aspect p10/50/90 | "
            "border_mean p50 | bg_frac p50 | mask_frac p50 | content_aspect p50 | blockiness p50 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    m = lambda v, i=1: "-" if v is None else f"{v[i]:.3g}"
    for c, d in rep["per_source_class"].items():
        out.append(f"| {c} | {d['n']} | {d['n_unique_sizes']} / {d['top_sizes'][0][0]} "
                   f"({d['top_sizes'][0][1]}) | {d['pct_square']} | {d['formats']} | {d['modes']} | "
                   f"{'/'.join(m(d['aspect'], i) for i in range(3))} | {m(d['border_mean'])} | "
                   f"{m(d['background_frac'])} | {m(d['mask_frac'])} | {m(d['content_aspect'])} | "
                   f"{m(d['jpeg_blockiness'])} |")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Audit a dataset for non-anatomical shortcuts.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--json", default=None)
    p.add_argument("--md", default=None, help="also write the markdown report here")
    a = p.parse_args(argv)
    rep = audit_dataset(a.data_dir, progress=True)
    text = format_report(rep)
    print(text)
    for path, body in ((a.json, json.dumps(rep, indent=2)), (a.md, text)):
        if path:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(body)


if __name__ == "__main__":
    main()
