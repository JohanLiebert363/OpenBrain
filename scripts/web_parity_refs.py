"""Reference outputs of the Python app for checking the browser port (web/).

For each sampled image: the grayscale input (as data.load_grayscale gives
it), the brain crop, and the Analyzer's results computed on CPU from that
grayscale image (colour check left out: it needs the colour file and the
browser samples it differently). Grad-CAM comes from brain_tumor.gradcam.

    python scripts/web_parity_refs.py --out D:/OpenBrainData/web_parity
    cd web && npm test
"""
import argparse
import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain_tumor.analyzer import Analyzer  # noqa: E402
from brain_tumor.data import load_grayscale  # noqa: E402
from brain_tumor.gradcam import grad_cam  # noqa: E402
from brain_tumor.standardize import standardize_gray  # noqa: E402

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _files(pattern):
    return sorted(f for f in glob.glob(pattern, recursive=True) if f.lower().endswith(EXTS))


def sample(seed=0):
    rng = random.Random(seed)
    pick = lambda fs, n: rng.sample(fs, min(n, len(fs)))  # noqa: E731
    mix = _files("data_mix/**/*")
    big = sorted(mix, key=os.path.getsize)[-10:]
    sets = {"data_mix": pick(mix, 150) + big,
            "pmram": pick(_files("data/external/pmram/**/*"), 50),
            "figshare": pick(_files("D:/OpenBrainData/figshare_seg/images/*"), 30),
            "chest_xray": pick(_files("data/external/ood/chest_xray/*"), 20),
            "charts": pick(_files("data/external/ood/charts/*"), 10),
            "photos": pick(_files("data/external/ood/photos/*"), 20),
            "noise": pick(_files("data/external/ood/noise/*"), 10)}
    return [(k, f) for k, fs in sets.items() for f in fs]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/mix_clean.pt")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty")
    os.makedirs(a.out, exist_ok=True)
    an = Analyzer.from_checkpoint(a.checkpoint, device="cpu")
    refs = []
    for i, (group, path) in enumerate(sample()):
        g = load_grayscale(path)
        w, h = g.size
        np.asarray(g, dtype=np.uint8).tofile(os.path.join(a.out, f"{i}.gray"))
        crop, info = standardize_gray(g)
        crop_l = np.asarray(crop.convert("L"), dtype=np.uint8)
        crop_l.tofile(os.path.join(a.out, f"{i}.crop"))
        r = an.analyze_gray(g)
        x = an._tf(crop.convert("L")).unsqueeze(0)
        grad_cam(an.tm.model, x[0], target_class=1).astype(np.float32).tofile(
            os.path.join(a.out, f"{i}.cam"))
        if r["tumor_mask"] is not None:
            r["tumor_mask"].astype(np.uint8).tofile(os.path.join(a.out, f"{i}.mask"))
        refs.append({"i": i, "group": group, "src": path, "w": w, "h": h,
                     "crop_status": info["status"], "bbox": list(info["bbox"]),
                     **{k: r[k] for k in ("tumor_prob", "raw_prob", "prediction", "verdict",
                                          "ood_distance", "subtype", "subtype_prob",
                                          "tumor_area_pct", "preprocess")}})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} images", flush=True)
    with open(os.path.join(a.out, "refs.json"), "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=1)
    print(f"wrote {len(refs)} references to {a.out}")


if __name__ == "__main__":
    main()
