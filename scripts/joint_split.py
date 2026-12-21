"""One leak-free split for the raw and the standardised dataset, and training
on it, so a raw-image model and a cleaned-image model are compared on exactly
the same images.

Why: brain cropping exposes duplicates that differ only in framing/borders.
On data_mix_clean, 462 near-duplicate pairs crossed mix_full's raw-image
split (206 train<->test), all with matching labels. So images are grouped if
they are near duplicates in EITHER the raw or the cleaned version, and whole
groups are split (stratified, seed 42, 70/15/15).

  python scripts/joint_split.py make  --raw_dir data_mix --clean_dir data_mix_clean --out outputs/joint_split.json
  python scripts/joint_split.py train --split outputs/joint_split.json --which raw   --out checkpoints/mix_raw_joint.pt
  python scripts/joint_split.py train --split outputs/joint_split.json --which clean --out checkpoints/mix_clean.pt

Training settings are those of mix_full (resnet18, full fine-tune, stretch,
current augmentation, lr 1e-4, batch 16, seed 42, patience 5, threshold 0.5).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor.data import (NEAR_DUP_CORR, NEAR_DUP_HASH_BITS,  # noqa: E402
                              _fingerprint, _near_duplicate_pairs, split_dataset)
from brain_tumor.standardize import read_manifest  # noqa: E402

SETTINGS = dict(epochs=30, batch_size=16, lr=1e-4, seed=42, weight_decay=1e-4, patience=5,
                max_grad_norm=1.0, strategy="full", resize="stretch", augment="current",
                arch="resnet18", threshold_strategy="fixed", pretrained=True)


def make(raw_dir, clean_dir, out, seed=42):
    rows = [r for r in read_manifest(clean_dir) if r["status"] != "failed"]
    raw = [os.path.join(raw_dir, r["src_rel"]) for r in rows]
    clean = [os.path.join(clean_dir, r["dst_rel"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    counts = {}
    for name, paths in (("raw", raw), ("clean", clean)):
        print(f"fingerprinting {name} images ...", flush=True)
        pairs = _near_duplicate_pairs([_fingerprint(p) for p in paths],
                                      NEAR_DUP_HASH_BITS, NEAR_DUP_CORR)
        counts[name] = len(pairs)
        for i, j in pairs:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    gidx = {}
    for i in range(len(rows)):
        gidx.setdefault(find(i), []).append(i)
    items = list(zip(clean, labels))
    groups = [[items[i] for i in g] for g in gidx.values()]
    tr, va, te = split_dataset(items, 0.15, 0.15, seed, groups=groups)
    back = {c: r["src_rel"] for c, r in zip(clean, rows)}
    rel = lambda part: [[back[p], l] for p, l in part]
    rel_c = lambda part: [[os.path.relpath(p, clean_dir), l] for p, l in part]
    res = {"seed": seed, "pairs": counts, "n_groups": len(groups),
           "n_multi_groups": sum(1 for g in groups if len(g) > 1),
           "raw": {"train": rel(tr), "val": rel(va), "test": rel(te)},
           "clean": {"train": rel_c(tr), "val": rel_c(va), "test": rel_c(te)},
           "raw_dir": raw_dir, "clean_dir": clean_dir}
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f)
    print({k: res[k] for k in ("pairs", "n_groups", "n_multi_groups")},
          {k: len(v) for k, v in res["raw"].items()})


def train_on(split_path, which, out):
    from brain_tumor.train import train
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; refusing to overwrite")
    with open(split_path) as f:
        sp = json.load(f)
    root = sp["raw_dir"] if which == "raw" else sp["clean_dir"]
    parts = [[(os.path.join(root, p), int(l)) for p, l in sp[which][k]]
             for k in ("train", "val", "test")]
    print(which, root, {k: len(v) for k, v in zip(("train", "val", "test"), parts)}, SETTINGS)
    print(train(root, out, splits=parts, **SETTINGS))


def main(argv=None):
    p = argparse.ArgumentParser(description="Joint raw/clean leak-free split and training.")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--raw_dir", required=True)
    m.add_argument("--clean_dir", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=42)
    t = sub.add_parser("train")
    t.add_argument("--split", required=True)
    t.add_argument("--which", choices=["raw", "clean"], required=True)
    t.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "make":
        make(a.raw_dir, a.clean_dir, a.out, a.seed)
    else:
        train_on(a.split, a.which, a.out)


if __name__ == "__main__":
    main()
