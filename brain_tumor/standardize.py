"""Brain cropping and image standardisation, to remove image-geometry,
background and encoding shortcuts before training.

For every image:
  1. load it with the project's loader (any mode -> 8-bit grayscale);
  2. estimate the background level from the image border (works for black
     AND white backgrounds);
  3. segment the head: pixels that differ from the background by more than an
     Otsu threshold, opened to cut thin text/lines, largest connected region
     (plus any other region at least a fifth of its size), thin foreground
     near it (scalp/skull lines the opening cut off, within a band of 8% of
     the image size) taken back, holes filled, then
     grown by a safety band in which pixels that still differ from the
     background (at half the threshold) are kept, so faint skull edges and
     peripheral lesions stay but no background halo does;
  4. set everything outside that mask to black (removes text, frames and
     background colour/noise);
  5. crop to the mask's bounding box plus a margin, pad to a centred square
     with black, resize to 224x224;
  6. save as RGB PNG (three equal channels) with fixed settings and no
     metadata, so every output file shares one encoding.

If segmentation fails (flat image, implausibly small or large mask) the whole
image is used instead (background left as is, padded to a square, resized)
and the row is marked status="fallback". Unreadable files are marked
"failed" and skipped. Originals are only ever read.

CLI:  python -m brain_tumor.standardize --src data_mix --dst data_mix_clean
"""
import argparse
import csv
import os
import warnings

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .data import CLASS_FOLDERS, load_grayscale

OUT_SIZE = 224
MANIFEST_NAME = "manifest.csv"
PNG_SAVE = {"format": "PNG", "compress_level": 6, "optimize": False}
MIN_MASK_FRAC = 0.03
MAX_MASK_FRAC = 0.995
MANIFEST_FIELDS = [
    "src_rel", "dst_rel", "label", "class_name", "source", "patient_id", "status",
    "reason", "orig_format", "orig_mode", "orig_width", "orig_height",
    "background_level", "mask_frac", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
]


def _otsu(values):
    """Otsu threshold of a 1-D array of values in [0, 255]."""
    hist = np.bincount(np.clip(values, 0, 255).astype(np.int64), minlength=256)
    p = hist / hist.sum()
    w = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w - m) ** 2 / (w * (1 - w))
    between = np.nan_to_num(between)
    return int(np.argmax(between))


def _border(a, frac=0.02):
    k = max(1, int(round(min(a.shape) * frac)))
    return np.concatenate([a[:k].ravel(), a[-k:].ravel(),
                           a[:, :k].ravel(), a[:, -k:].ravel()])


def _square_opening(m, r):
    """binary_opening with a (2r+1)^2 square, as two 1-D passes per step
    (identical result, much faster for large r)."""
    k = 2 * r + 1
    row, col = np.ones((1, k), bool), np.ones((k, 1), bool)
    e = ndi.binary_erosion(ndi.binary_erosion(m, structure=row), structure=col)
    return ndi.binary_dilation(ndi.binary_dilation(e, structure=row), structure=col)


def _disk_dilation(m, d):
    """binary_dilation with the disk x^2 + y^2 <= d^2: pixels within
    Euclidean distance d of the mask (identical result, much faster)."""
    if not m.any():
        return m.copy()
    return ndi.distance_transform_edt(~m) <= d


def brain_mask(gray):
    """Boolean head mask for a 2-D uint8 array, or (None, info) on failure.

    info holds background_level, threshold, mask_frac, and reason on failure.
    """
    a = np.asarray(gray, dtype=np.float64)
    h, w = a.shape
    info = {"background_level": float(np.median(_border(a))), "reason": ""}
    sigma = max(1.0, min(h, w) / 200.0)
    diff = np.abs(ndi.gaussian_filter(a, sigma) - info["background_level"])
    if diff.max() < 10:
        info["reason"] = "no foreground differs from the background"
        return None, info
    t = max(_otsu(diff.ravel()), 8)
    info["threshold"] = t
    m = diff > t
    r = max(1, int(round(min(h, w) * 0.01)))
    m = _square_opening(m, r)
    lab, n = ndi.label(m)
    if n == 0:
        info["reason"] = "no foreground region after opening"
        return None, info
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.flatnonzero(sizes >= 0.2 * sizes.max()) + 1
    m = np.isin(lab, keep)
    core = m
    # The opening also cuts thin anatomy (scalp / skull lines) off the head,
    # sometimes across a small dark gap. Take back raw foreground lying within
    # a band of 8% of the image size around the head (specks dropped); being
    # confined to the band, it can widen the crop by at most that much, and
    # text or frames farther away stay excluded.
    reach = max(1, int(round(max(h, w) * 0.08)))
    near = ndi.distance_transform_edt(~core) <= reach
    rlab, rn = ndi.label((diff > t) & near & ~core)
    if rn:
        rsz = np.bincount(rlab.ravel())
        rsz[0] = 0
        core = core | np.isin(rlab, np.flatnonzero(rsz >= max(4, 0.0005 * h * w)))
    core = ndi.binary_fill_holes(core)
    d = max(1, int(round(max(h, w) * 0.02)))
    grown = _disk_dilation(core, d)
    # In the safety band around the head keep only pixels that still differ
    # from the background (faint edges, peripheral lesions); background-like
    # pixels there would otherwise leave a halo of the original background.
    m = core | (grown & (diff > t / 2))
    frac = float(m.mean())
    info["mask_frac"] = frac
    if frac < MIN_MASK_FRAC:
        info["reason"] = f"mask too small ({frac:.3f} of the image)"
        return None, info
    if frac > MAX_MASK_FRAC:
        info["reason"] = f"mask covers the whole image ({frac:.3f})"
        return None, info
    return m, info


def mask_bbox(mask, margin=0):
    """(x0, y0, x1, y1), x1/y1 exclusive, grown by `margin` px, clipped."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
            min(w, int(xs.max()) + 1 + margin), min(h, int(ys.max()) + 1 + margin))


def pad_to_square(img, fill=0):
    """Centre `img` on a black square canvas; no resampling."""
    w, h = img.size
    if w == h:
        return img.copy()
    s = max(w, h)
    canvas = Image.new(img.mode, (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def standardize_image(path, size=OUT_SIZE):
    """Return (RGB size x size PIL image, info dict) for one image file.

    Raises on unreadable files; falls back to the whole image (status
    "fallback") when the head cannot be segmented.
    """
    return standardize_gray(load_grayscale(path), size)


def standardize_gray(gray, size=OUT_SIZE):
    """`standardize_image` for an already loaded grayscale ("L") PIL image."""
    a = np.asarray(gray)
    mask, info = brain_mask(a)
    info["orig_width"], info["orig_height"] = gray.size
    if mask is None:
        info["status"] = "fallback"
        crop = gray
        info["bbox"] = (0, 0, gray.size[0], gray.size[1])
    else:
        info["status"] = "ok"
        masked = np.where(mask, a, 0).astype(np.uint8)
        margin = max(1, int(round(max(a.shape) * 0.01)))
        box = mask_bbox(mask, margin)
        info["bbox"] = box
        crop = Image.fromarray(masked, "L").crop(box)
    sq = pad_to_square(crop, 0)
    out = sq.resize((size, size), Image.LANCZOS if sq.size[0] > size else Image.BICUBIC)
    return out.convert("RGB"), info


def clean_relpath(src_rel):
    """Output path for a source-relative path: the full name plus '.png', so
    'x.jpg' and 'x.png' can never collide."""
    return src_rel + ".png"


def _source_of(rel_parts):
    # <class>/<source>/.../file -> source; <class>/file -> ""
    return rel_parts[1] if len(rel_parts) > 2 else ""


def _is_inside(child, parent):
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return os.path.commonpath([child, parent]) == parent


def process_dataset(src_root, dst_root, size=OUT_SIZE, progress=False):
    """Standardise every image under src_root/{tumor,no_tumor} into dst_root,
    mirroring the folder tree, and write dst_root/manifest.csv.

    Returns the manifest rows. Refuses a non-empty dst_root, and a dst_root
    inside src_root. Patient IDs are not available in any current source, so
    patient_id is left empty.
    """
    src_root, dst_root = str(src_root), str(dst_root)
    if _is_inside(dst_root, src_root):
        raise ValueError(f"destination {dst_root} lies inside the source {src_root}")
    if os.path.isdir(dst_root) and os.listdir(dst_root):
        raise FileExistsError(f"destination {dst_root} exists and is not empty")
    files = []
    for cls in CLASS_FOLDERS:
        cdir = os.path.join(src_root, cls)
        if not os.path.isdir(cdir):
            raise ValueError(f"Missing class folder: {cdir}")
        for dp, dirs, names in os.walk(cdir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            files += [os.path.join(dp, n) for n in sorted(names) if not n.startswith(".")]
    os.makedirs(dst_root, exist_ok=True)
    rows = []
    for i, path in enumerate(files):
        rel = os.path.relpath(path, src_root)
        parts = rel.replace("\\", "/").split("/")
        row = {k: "" for k in MANIFEST_FIELDS}
        row.update(src_rel=rel, class_name=parts[0], label=CLASS_FOLDERS[parts[0]],
                   source=_source_of(parts))
        try:
            with Image.open(path) as im:
                row.update(orig_format=im.format, orig_mode=im.mode,
                           orig_width=im.size[0], orig_height=im.size[1])
            out, info = standardize_image(path, size)
        except Exception as exc:  # unreadable / corrupt: record, skip
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            warnings.warn(f"standardize: failed on {path}: {exc}")
            rows.append(row)
            continue
        dst_rel = clean_relpath(rel)
        out_path = os.path.join(dst_root, dst_rel)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out.save(out_path, **PNG_SAVE)
        x0, y0, x1, y1 = info["bbox"]
        row.update(dst_rel=dst_rel, status=info["status"], reason=info.get("reason", ""),
                   background_level=f"{info['background_level']:.1f}",
                   mask_frac=f"{info.get('mask_frac', float('nan')):.4f}",
                   bbox_x0=x0, bbox_y0=y0, bbox_x1=x1, bbox_y1=y1)
        rows.append(row)
        if progress and (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    with open(os.path.join(dst_root, MANIFEST_NAME), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return rows


def read_manifest(dst_root):
    with open(os.path.join(dst_root, MANIFEST_NAME), newline="") as f:
        return list(csv.DictReader(f))


def map_splits(splits, manifest, clean_root):
    """Map {name: [(src_rel, label)]} (e.g. a checkpoint's *_items) onto the
    standardised dataset. Returns ({name: [(clean_path, label)]},
    {name: [src_rel dropped because its preprocessing failed]}).
    Raises ValueError if an image is missing from the manifest or a label
    disagrees."""
    norm = lambda p: str(p).replace("\\", "/")
    by_src = {norm(r["src_rel"]): r for r in manifest}
    mapped, dropped = {}, {}
    for name, items in splits.items():
        mapped[name] = []
        for rel, label in items:
            r = by_src.get(norm(rel))
            if r is None:
                raise ValueError(f"{rel} is not in the manifest")
            if int(r["label"]) != int(label):
                raise ValueError(f"label mismatch for {rel}: split {label}, "
                                 f"manifest {r['label']}")
            if r["status"] == "failed":
                dropped.setdefault(name, []).append(rel)
                continue
            mapped[name].append((os.path.join(clean_root, norm(r["dst_rel"])), int(label)))
    return mapped, dropped


def main(argv=None):
    p = argparse.ArgumentParser(description="Crop to the brain and standardise images.")
    p.add_argument("--src", required=True, help="dataset root with tumor/ and no_tumor/")
    p.add_argument("--dst", required=True, help="new, empty output folder")
    p.add_argument("--size", type=int, default=OUT_SIZE)
    a = p.parse_args(argv)
    rows = process_dataset(a.src, a.dst, a.size, progress=True)
    from collections import Counter
    print("status:", dict(Counter(r["status"] for r in rows)))
    print(f"manifest: {os.path.join(a.dst, MANIFEST_NAME)}")


if __name__ == "__main__":
    main()
