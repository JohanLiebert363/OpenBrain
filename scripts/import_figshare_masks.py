"""Unpack the figshare brain tumor dataset (Cheng et al. 2015) with its
hand-drawn tumor masks, for training the tumor outline model.

Source: figshare 1512427 (CC BY 4.0), 3,064 T1 contrast-enhanced slices from
233 patients, via the Hugging Face mirror MedOtter/Figshare_Brain_Tumor
(figshare's own download refuses automated clients). The mirror carries the
patient id and a patient-disjoint 5-fold index.

    python scripts/import_figshare_masks.py D:/OpenBrainData/figshare_hf D:/OpenBrainData/figshare_seg

Output: <dst>/images/<id>.png (8-bit, scaled like any 16-bit upload:
data.load_grayscale), <dst>/masks/<id>.png (0 / 255) and <dst>/meta.csv
(id, pid, label, fold).
"""
import csv
import glob
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor.data import load_grayscale  # noqa: E402


def main(src, dst):
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} is not empty")
    os.makedirs(os.path.join(dst, "images"))
    os.makedirs(os.path.join(dst, "masks"))
    rows = []
    for f in sorted(glob.glob(os.path.join(src, "*.parquet"))):
        for r in pq.read_table(f, columns=["id", "pid", "label_name", "fold", "image", "mask"]
                               ).to_pylist():
            sid = str(int(r["id"]))
            load_grayscale(io.BytesIO(r["image"]["bytes"])).save(
                os.path.join(dst, "images", f"{sid}.png"))
            m = np.asarray(Image.open(io.BytesIO(r["mask"]["bytes"])).convert("L")) > 0
            Image.fromarray((m * 255).astype(np.uint8), "L").save(
                os.path.join(dst, "masks", f"{sid}.png"))
            rows.append({"id": sid, "pid": r["pid"], "label": r["label_name"],
                         "fold": int(r["fold"])})
    rows.sort(key=lambda r: int(r["id"]))
    with open(os.path.join(dst, "meta.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "pid", "label", "fold"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} image/mask pairs to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
