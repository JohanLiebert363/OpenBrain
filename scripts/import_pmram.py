"""Unpack the PMRAM Bangladeshi brain MRI dataset (raw, 512x512) into folders.

Source: Mendeley Data 10.17632/m7w55sw88b (images from several hospitals in
Bangladesh), via the Hugging Face mirror
BTX24/pmram-bangladeshi-brain-cancer-mri-dataset-raw (train + test parquet;
1,505 images, the page lists 1,600). Used only as an external test set:
nothing from it is trained on.

    python scripts/import_pmram.py data/external/pmram_hf data/external/pmram

Output: <dst>/no_tumor/pmram/*.png and <dst>/tumor/pmram_<type>/*.png
"""
import io
import os
import sys

import pyarrow.parquet as pq
from PIL import Image

LABELS = {0: ("tumor", "pmram_glioma"), 1: ("tumor", "pmram_meningioma"),
          2: ("no_tumor", "pmram"), 3: ("tumor", "pmram_pituitary")}


def main(src, dst):
    if os.path.exists(dst) and os.listdir(dst):
        raise SystemExit(f"{dst} is not empty")
    n = 0
    for split in ("train", "test"):
        table = pq.read_table(os.path.join(src, f"{split}.parquet")).to_pylist()
        for i, row in enumerate(table):
            cls, sub = LABELS[row["label"]]
            out_dir = os.path.join(dst, cls, sub)
            os.makedirs(out_dir, exist_ok=True)
            img = Image.open(io.BytesIO(row["image"]["bytes"]))
            img.load()
            img.save(os.path.join(out_dir, f"{split}_{i:05d}.png"))
            n += 1
    print(f"wrote {n} images to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
