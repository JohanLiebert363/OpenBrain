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
    maximum rather than clipped; if they hold negative values they are
    min-max scaled instead, so signed data keeps its contrast. Transparent
    pixels (RGBA, LA, palette transparency) are composited onto black.
    RGB and other modes convert to "L". DICOM files (.dcm, or the DICM
    marker) are converted by brain_tumor.dicom (middle frame of a series).
    """
    if isinstance(path, (str, os.PathLike)):
        from brain_tumor.dicom import is_dicom
        if is_dicom(path):
            from brain_tumor.dicom import dicom_to_gray
            return dicom_to_gray(path)[0]
    with Image.open(path) as img:
        img.load()
        if img.mode == "L":
            return img.copy()
        if img.mode.startswith("I") or img.mode == "F":
            arr = np.asarray(img, dtype=np.float64)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            lo, peak = arr.min(), arr.max()
            if lo < 0:
                arr = ((arr - lo) / (peak - lo) * 255.0 if peak > lo
                       else np.zeros_like(arr))  # constant negative image -> black
            elif peak > 0:
                arr = arr / peak * 255.0
            arr = np.clip(arr, 0, 255)
            return Image.fromarray(arr.astype(np.uint8), "L")
        if "A" in img.getbands() or "transparency" in img.info:
            black = Image.new("RGBA", img.size, (0, 0, 0, 255))
            return Image.alpha_composite(black, img.convert("RGBA")).convert("L")
        return img.convert("L")


def _to_rgb(im):
    return im.convert("RGB")


RESIZE_MODES = ("stretch", "pad")
AUGMENT_MODES = ("none", "conservative", "current")


class ResizePad:
    """Scale the longer side to `size` keeping the aspect ratio, then pad the
    shorter side with black (MRI background) to a centred size x size square."""

    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new(img.mode, (self.size, self.size), 0)
        canvas.paste(resized, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def _resize_step(resize):
    if resize not in RESIZE_MODES:
        raise ValueError(f"resize must be one of {RESIZE_MODES}, got {resize!r}")
    if resize == "pad":
        return ResizePad(IMAGE_SIZE)
    return transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))


def resize_for_display(img, resize="stretch"):
    """The 224x224 grayscale image the model sees (for overlays)."""
    if resize not in RESIZE_MODES:
        raise ValueError(f"resize must be one of {RESIZE_MODES}, got {resize!r}")
    if resize == "pad":
        return ResizePad(IMAGE_SIZE)(img)
    return img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)


def _augment_steps(augment):
    """Training-only augmentation presets.

    "current":      rotation <=10 deg, shift <=5%, zoom 0.95-1.05, left-right
                    flip, +-10% brightness/contrast.
    "conservative": rotation <=5 deg and left-right flip only.
    "none":         no augmentation.
    Nothing crops, warps or flips vertically, so a lesion is never cut off.
    """
    if augment not in AUGMENT_MODES:
        raise ValueError(f"augment must be one of {AUGMENT_MODES}, got {augment!r}")
    if augment == "current":
        return [
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05),
                                    scale=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    if augment == "conservative":
        return [transforms.RandomRotation(5), transforms.RandomHorizontalFlip()]
    return []


def build_transforms(train, resize="stretch", augment="current"):
    """Preprocessing: grayscale->3 channels, resize to 224x224, normalise.

    resize="stretch" (default, as in earlier versions) stretches every image
    to 224x224; resize="pad" keeps the aspect ratio and pads with black.
    With train=True the `augment` preset is applied (see _augment_steps);
    val/test (train=False) are never augmented.
    """
    steps = [transforms.Lambda(_to_rgb), _resize_step(resize)]
    aug = _augment_steps(augment)
    if train:
        steps += aug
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


NEAR_DUP_HASH_BITS = 16   # max differing bits of the 256-bit dHash
NEAR_DUP_CORR = 0.95      # min pixel correlation of 64x64 standardised images


def _fingerprint(path):
    """(aHash, 256-bit dHash, standardised 64x64 vector), or Nones if flat."""
    img = load_grayscale(path)
    a = average_hash(path)
    if a is None:
        return None, None, None
    d = np.asarray(img.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    dbits = (d[:, 1:] > d[:, :-1]).ravel().astype(np.uint8)
    v = np.asarray(img.resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
    std = v.std()
    vec = (v - v.mean()) / std if std > 0 else None
    return a, dbits, vec


def _near_duplicate_pairs(fps, hash_bits, corr):
    """Index pairs (i, j) that are exact or near duplicates."""
    idx = [i for i, f in enumerate(fps) if f[1] is not None and f[2] is not None]
    pairs = []
    if len(idx) < 2:
        return pairs
    H = np.stack([fps[i][1] for i in idx]).astype(np.int16)
    V = np.stack([fps[i][2] for i in idx]).astype(np.float32)
    n, chunk = len(idx), 256
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        dist = (H[start:stop, None, :] != H[None, :, :]).sum(-1)
        cor = V[start:stop] @ V.T / V.shape[1]
        hit = (dist <= hash_bits) | (cor >= corr)
        for r, c in zip(*np.nonzero(hit)):
            i, j = start + r, c
            if i < j:
                pairs.append((idx[i], idx[j]))
    return pairs


def near_duplicate_groups(items, hash_bits=NEAR_DUP_HASH_BITS, corr=NEAR_DUP_CORR):
    """Group items so exact and near-duplicate images share one group.

    Two images are near duplicates if their 16x16 difference hashes differ in
    at most `hash_bits` of 256 bits, or the Pearson correlation of their
    64x64 grayscale versions is at least `corr`. Exact copies have distance 0.
    (Identical 8x8 average hashes are NOT used: on real MRI data that coarse
    hash matched clearly different images, including across labels.)
    Grouping is transitive (union-find). Flat images are never grouped.
    Returns a list of groups (lists of items) in input order.
    """
    items = list(items)
    fps = [_fingerprint(p) for p, _ in items]
    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in _near_duplicate_pairs(fps, hash_bits, corr):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item)
    return list(groups.values())


def find_cross_split_duplicates(splits, hash_bits=NEAR_DUP_HASH_BITS,
                                corr=NEAR_DUP_CORR):
    """Audit: [(path_a, split_a, path_b, split_b)] for every exact or near
    duplicate pair whose two images sit in different splits."""
    tagged = [(item, name) for name, part in splits.items() for item in part]
    fps = [_fingerprint(item[0]) for item, _ in tagged]
    leaks = []
    for i, j in _near_duplicate_pairs(fps, hash_bits, corr):
        (a, sa), (b, sb) = tagged[i], tagged[j]
        if sa != sb:
            leaks.append((a[0], sa, b[0], sb))
    return leaks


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


def split_dataset(items, val_frac, test_frac, seed, groups=None):
    """Split into (train, val, test), keeping exact and near duplicates together
    (see near_duplicate_groups).

    `groups`, if given, replaces the near-duplicate grouping: a partition of
    `items` (list of lists) whose groups are each kept in one split, e.g.
    groups found on brain-cropped copies of the images.

    Stratified at group level (groups are binned by majority label), so each
    class is split by the given fractions. Deterministic for a given seed.
    """
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1:
        raise ValueError(
            f"Invalid fractions: val_frac={val_frac}, test_frac={test_frac}; "
            "need val_frac >= 0, test_frac >= 0 and val_frac + test_frac < 1"
        )
    if groups is None:
        groups = near_duplicate_groups(items)
    else:
        groups = [[(p, l) for p, l in g] for g in groups]
        flat = [it for g in groups for it in g]
        if sorted(flat) != sorted((p, l) for p, l in items):
            raise ValueError("groups must partition items exactly "
                             f"({len(flat)} grouped vs {len(items)} items)")
    largest = max((len(g) for g in groups), default=0)
    if items and largest > max(10, 0.1 * len(items)):
        warnings.warn(f"largest near-duplicate group holds {largest} of "
                      f"{len(items)} images; check the dataset for heavy duplication")

    by_label = {0: [], 1: []}
    for g in groups:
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
