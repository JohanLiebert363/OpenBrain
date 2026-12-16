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


def build_transforms(train):
    steps = [transforms.Lambda(lambda im: im.convert("RGB"))]
    steps.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))
    if train:
        steps += [
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def scan_dataset(root):
    """Return [(path, label)] for root/{no_tumor,tumor}; skip unreadable files."""
    if not os.path.isdir(root):
        raise ValueError(f"Dataset root does not exist or is not a directory: {root}")
    items = []
    for folder, label in CLASS_FOLDERS.items():
        class_dir = os.path.join(root, folder)
        if not os.path.isdir(class_dir):
            raise ValueError(f"Missing class folder: {class_dir}")
        found = 0
        for name in sorted(os.listdir(class_dir)):
            path = os.path.join(class_dir, name)
            if name.startswith(".") or not os.path.isfile(path):
                continue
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
    """8x8 average hash as a 64-bit tuple of 0/1."""
    img = load_grayscale(path).resize((8, 8), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float64)
    return tuple((arr > arr.mean()).astype(np.uint8).ravel().tolist())


def split_dataset(items, val_frac, test_frac, seed):
    """Split into (train, val, test), keeping equal-hash images together."""
    groups = {}
    for item in items:
        groups.setdefault(average_hash(item[0]), []).append(item)
    group_list = list(groups.values())
    random.Random(seed).shuffle(group_list)

    n = len(items)
    test_target = test_frac * n
    val_target = val_frac * n
    train, val, test = [], [], []
    for g in group_list:
        # fill test first, then val, then train
        if len(test) < test_target and len(test) + len(g) / 2 <= test_target:
            test.extend(g)
        elif len(val) < val_target and len(val) + len(g) / 2 <= val_target:
            val.extend(g)
        else:
            train.extend(g)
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
