"""Batch inference: tumor probabilities for an image file or a folder of images.

No labels are needed. Images are found recursively (hidden files and folders
are ignored, unreadable files are skipped with a warning) and processed in a
deterministic, sorted order. Results are printed and optionally written to a
CSV. Every output carries the "not a medical device" disclaimer.
"""
import argparse
import csv
import os
import warnings

from brain_tumor.data import load_grayscale
from brain_tumor.inference import apply_threshold, load_trained, predict_items

DISCLAIMER = ("Not a medical device and not for diagnosis: research and "
              "education only. Do not use for any clinical or health decision.")
CSV_COLUMNS = ["path", "tumor_prob", "prediction", "threshold", "disclaimer"]


def _readable(path):
    try:
        load_grayscale(path)
    except Exception as exc:  # corrupt or not an image
        warnings.warn(f"Skipping unreadable image {path}: {exc}")
        return False
    return True


def collect_images(input_path):
    """Readable image paths under `input_path` (a file or a folder).

    Folders are searched recursively; hidden files and folders (name starts
    with ".") are ignored and unreadable files are skipped with a warning.
    Paths are sorted by their path relative to `input_path` (with "/"
    separators), so the order is the same on every OS and every run.
    Raises FileNotFoundError if `input_path` does not exist and ValueError if
    no readable image is found.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"input not found: {input_path}")
    if os.path.isfile(input_path):
        candidates = [input_path]
    else:
        found = []
        for dirpath, dirs, files in os.walk(input_path):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                if not name.startswith("."):
                    path = os.path.join(dirpath, name)
                    rel = os.path.relpath(path, input_path).replace(os.sep, "/")
                    found.append((rel, path))
        candidates = [path for _, path in sorted(found)]
    paths = [p for p in candidates if _readable(p)]
    if not paths:
        raise ValueError(f"no readable images found in {input_path}")
    return paths


def predict_paths(tm, paths, threshold=None, tta=False, batch_size=32):
    """One result dict per path, in order: path, tumor_prob, prediction
    (class name) and the threshold used (`threshold`, else the checkpoint's)."""
    threshold = tm.threshold if threshold is None else float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    probs, _ = predict_items(tm, [(p, 0) for p in paths], tta=tta,
                             batch_size=batch_size)
    preds = apply_threshold(probs, threshold)
    return [{"path": p, "tumor_prob": float(prob),
             "prediction": tm.class_names[pred], "threshold": threshold}
            for p, prob, pred in zip(paths, probs, preds)]


def write_csv(rows, out_csv):
    """Write `rows` to `out_csv` (CSV_COLUMNS; disclaimer on every row)."""
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "tumor_prob": f"{r['tumor_prob']:.6f}",
                             "disclaimer": DISCLAIMER})


def _banner():
    line = "=" * 78
    return f"{line}\n{DISCLAIMER}\n{line}"


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Tumor probability for brain MRI slices (no labels needed). "
                    + DISCLAIMER)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="an image file or a folder")
    p.add_argument("--out_csv", default=None, help="optional CSV output path")
    p.add_argument("--threshold", type=float, default=None,
                   help="decision threshold on P(tumor); default: the checkpoint's")
    p.add_argument("--tta", action="store_true",
                   help="average with the left-right flipped image")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args(argv)
    try:
        tm = load_trained(args.checkpoint)
        paths = collect_images(args.input)
        rows = predict_paths(tm, paths, threshold=args.threshold, tta=args.tta,
                             batch_size=args.batch_size)
    except (ValueError, OSError, RuntimeError) as e:
        # OSError covers FileNotFoundError and unreadable images; RuntimeError
        # covers a checkpoint whose weights do not fit its stored arch.
        p.error(str(e))

    print(_banner())
    print(f"checkpoint: {args.checkpoint} ({tm.arch}, resize={tm.resize})  "
          f"threshold: {rows[0]['threshold']:.4f}  tta: {args.tta}  images: {len(rows)}")
    print(f"{'tumor_prob':>10}  {'prediction':<10}  path")
    for r in rows:
        print(f"{r['tumor_prob']:>10.4f}  {r['prediction']:<10}  {r['path']}")
    n_tumor = sum(r["prediction"] == tm.class_names[1] for r in rows)
    print(f"{n_tumor} of {len(rows)} predicted {tm.class_names[1]}")
    if args.out_csv:
        try:
            write_csv(rows, args.out_csv)
        except OSError as e:
            p.error(f"cannot write {args.out_csv}: {e}")
        print(f"saved predictions to {args.out_csv}")
    print(_banner())
    return rows


if __name__ == "__main__":
    main()
