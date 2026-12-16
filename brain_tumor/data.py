"""Data loading and duplicate-aware splitting for the brain MRI classifier."""
import os
import random
import warnings

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_FOLDERS = {"no_tumor": 0, "tumor": 1}
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_grayscale(path):
    """Open an image of any common mode as an 8-bit grayscale ("L") PIL image.

    16-bit / integer / float images are scaled to 0-255 by dividing by their
    maximum rather than clipped. RGB/RGBA and other modes convert to "L".
    """
    with Image.open(path) as img:
        img.load()
        if img.mode == "L":
            return img.copy()
        if img.mode.startswith("I") or img.mode == "F":
            arr = np.asarray(img, dtype=np.float64)
            peak = arr.max()
            if peak > 0:
                arr = arr / peak * 255.0
            arr = np.clip(arr, 0, 255)
            return Image.fromarray(arr.astype(np.uint8), "L")
        return img.convert("L")


def _to_rgb(im):
    return im.convert("RGB")


def build_transforms(train):
    """Preprocessing; with train=True adds conservative MRI augmentation.

    Augmentation stays within what a real scan can plausibly vary by: a
    small tilt/shift/zoom of the head, a left-right flip (brains are roughly
    symmetric; the label does not depend on side) and a mild brightness /
    contrast change between scanners. Nothing crops, warps or flips
    vertically, so a lesion is never cut off or anatomy distorted.
    """
    steps = [transforms.Lambda(_to_rgb)]
    steps.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))
    if train:
        steps += [
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05),
                                    scale=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def scan_dataset(root):
    """Return [(path, label)] for root/{no_tumor,tumor} (searched recursively);
    skip hidden and unreadable files."""
    if not os.path.isdir(root):
        raise ValueError(f"Dataset root does not exist or is not a directory: {root}")
    items = []
    for folder, label in CLASS_FOLDERS.items():
        class_dir = os.path.join(root, folder)
        if not os.path.isdir(class_dir):
            raise ValueError(f"Missing class folder: {class_dir}")
        found = 0
        for dirpath, dirs, files in os.walk(class_dir):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                if name.startswith("."):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    load_grayscale(path)
                except Exception as exc:  # corrupt or not an image
                    warnings.warn(f"Skipping unreadable image {path}: {exc}")
                    continue
                items.append((path, label))
                found += 1
        if found == 0:
            raise ValueError(f"No valid images found in class folder: {class_dir}")
    return items


def average_hash(path):
    """8x8 average hash as a 64-bit tuple of 0/1, or None for a flat image.

    A constant image carries no structure (every flat image would hash alike),
    so it returns None and the caller treats it as its own group.
    """
    img = load_grayscale(path).resize((8, 8), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float64)
    if arr.min() == arr.max():
        return None
    return tuple((arr > arr.mean()).astype(np.uint8).ravel().tolist())


def _assign_groups(groups, val_frac, test_frac, rng):
    """Assign whole groups of one class to (train, val, test)."""
    groups = list(groups)
    rng.shuffle(groups)
    n = sum(len(g) for g in groups)
    targets = {"test": test_frac * n, "val": val_frac * n}
    out = {"train": [], "val": [], "test": []}
    # guarantee each nonzero-fraction split one group when enough groups exist
    forced = [k for k in ("test", "val") if targets[k] > 0]
    queue = list(groups)
    if len(groups) >= len(forced) + 1:
        for k in forced:
            out[k].extend(queue.pop(0))
    for g in queue:
        for k in ("test", "val"):
            if len(out[k]) < targets[k] and len(out[k]) + len(g) / 2 <= targets[k]:
                out[k].extend(g)
                break
        else:
            out["train"].extend(g)
    return out


def split_dataset(items, val_frac, test_frac, seed):
    """Split into (train, val, test), keeping equal-hash images together.

    Stratified at group level (groups are binned by majority label), so each
    class is split by the given fractions. Deterministic for a given seed.
    """
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError(
            f"Invalid fractions: val_frac={val_frac}, test_frac={test_frac}; "
            "need val_frac >= 0, test_frac >= 0 and val_frac + test_frac < 1"
        )
    groups = {}
    for item in items:
        h = average_hash(item[0])
        groups.setdefault(h if h is not None else ("flat", item[0]), []).append(item)

    by_label = {0: [], 1: []}
    for g in groups.values():
        ones = sum(1 for _, l in g if l == 1)
        by_label[1 if ones * 2 >= len(g) else 0].append(g)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in (0, 1):
        out = _assign_groups(by_label[label], val_frac, test_frac, rng)
        train += out["train"]
        val += out["val"]
        test += out["test"]

    for name, part in (("train", train), ("val", val), ("test", test)):
        if not part and (name == "train" or (val_frac if name == "val" else test_frac) > 0):
            raise ValueError(
                f"{name} split is empty (train={len(train)}, val={len(val)}, "
                f"test={len(test)}); dataset too small for these fractions"
            )
    for name, part in (("train", train), ("val", val), ("test", test)):
        if part and len({l for _, l in part}) < 2:
            warnings.warn(f"{name} split lacks one of the two classes (n={len(part)})")
    return train, val, test


class MRIDataset(Dataset):
    def __init__(self, items, transform):
        self.items = list(items)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        return self.transform(load_grayscale(path)), label


def class_weights(items):
    """Weight per class = n_total / (2 * n_c), n_c clamped to >= 1."""
    counts = [max(1, sum(1 for _, l in items if l == c)) for c in (0, 1)]
    total = len(items)
    return torch.tensor([total / (2 * c) for c in counts], dtype=torch.float32)
