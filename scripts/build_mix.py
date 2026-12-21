"""Build data_mix/<class>/<source>/ from all three sets.

  tumor/figshare_sartaj_*  glioma / meningioma / pituitary from the 7,023 set
  tumor/br35h              801 Br35H tumor images (parquet)
  tumor/kaggle253          original 'yes' images
  no_tumor/br35h           2,000 Br35H no-tumor images from the 7,023 set
  no_tumor/kaggle253       original 'no' images

Usage: python build_mix.py <repo_root>
"""
import io
import shutil
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

root = Path(sys.argv[1])
dst = root / "data_mix"
if dst.exists():
    sys.exit(f"{dst} already exists; remove it first")

big = root / "data_big"
for label in ("tumor", "no_tumor"):
    for sub in (big / label).iterdir():
        src_name = "br35h" if label == "no_tumor" else f"figshare_sartaj_{sub.name}"
        shutil.copytree(sub, dst / label / src_name)

out = dst / "tumor" / "br35h"
out.mkdir(parents=True)
n = 0
for f in sorted((root / "data/external/br35h-801/data").glob("*.parquet")):
    t = pq.read_table(f, columns=["image", "image_id"]).to_pylist()
    for row in t:
        img = Image.open(io.BytesIO(row["image"]["bytes"]))
        img.load()
        name = Path(str(row["image_id"])).stem or f"img{n}"
        img.save(out / f"{f.stem.split('-')[0]}_{name}.png")
        n += 1
print("br35h tumor images written:", n)

for label in ("tumor", "no_tumor"):
    shutil.copytree(root / "data" / label, dst / label / "kaggle253")

counts = Counter()
for p in dst.rglob("*"):
    if p.is_file():
        counts[str(p.parent.relative_to(dst))] += 1
for k, v in sorted(counts.items()):
    print(f"{k:40s} {v}")
