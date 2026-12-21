"""Shared inference: load a trained checkpoint and get tumor probabilities.

Every consumer (evaluate, predict, Grad-CAM, export, the web demo, ensembles)
goes through this module, so the arch, resize mode and decision threshold
stored in a checkpoint are always honoured the same way.
"""
import os
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader

from brain_tumor.data import MRIDataset, build_transforms
from brain_tumor.model import build_model, checkpoint_arch, load_checkpoint

DEFAULT_CLASS_NAMES = ["no_tumor", "tumor"]
DEFAULT_THRESHOLD = 0.5
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp", ".dcm", ".dicom"}


@dataclass
class TrainedModel:
    model: torch.nn.Module
    arch: str
    resize: str
    threshold: float
    class_names: list
    device: torch.device
    ckpt: dict = field(repr=False)


def default_device(device=None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def load_trained(checkpoint_path, device=None) -> TrainedModel:
    """Load a checkpoint into an eval-mode model with its stored settings.

    Old checkpoints without arch/resize/threshold fall back to resnet18,
    "stretch" and 0.5.
    """
    device = default_device(device)
    ckpt = load_checkpoint(checkpoint_path, device)
    config = ckpt.get("config", {})
    arch = checkpoint_arch(ckpt)
    model = build_model(pretrained=False, arch=arch)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    threshold = float(config.get("threshold", DEFAULT_THRESHOLD))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"checkpoint threshold {threshold} is outside [0, 1]")
    return TrainedModel(
        model=model, arch=arch, resize=config.get("resize", "stretch"),
        threshold=threshold,
        class_names=list(ckpt.get("class_names", DEFAULT_CLASS_NAMES)),
        device=device, ckpt=ckpt)


@torch.no_grad()
def tumor_probs_batch(model, x, tta=False) -> torch.Tensor:
    """P(tumor) for a batch `x` (N,3,H,W). With `tta`, averages the softmax
    over the image and its left-right flip (the only flip used in training)."""
    model.eval()
    probs = torch.softmax(model(x), dim=1)[:, 1]
    if tta:
        flipped = torch.softmax(model(torch.flip(x, dims=[3])), dim=1)[:, 1]
        probs = (probs + flipped) / 2
    return probs


def predict_items(tm: TrainedModel, items, tta=False, batch_size=32):
    """Tumor probabilities for `items` [(path, label), ...] in order.

    Returns (probs, labels) as plain Python lists of float / int.
    """
    loader = DataLoader(MRIDataset(items, build_transforms(False, resize=tm.resize)),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    probs, labels = [], []
    for x, y in loader:
        probs.extend(tumor_probs_batch(tm.model, x.to(tm.device), tta).cpu().tolist())
        labels.extend(int(v) for v in y.tolist())
    return probs, labels


def apply_threshold(probs, threshold):
    """Class 1 (tumor) when P(tumor) >= threshold, else 0."""
    return [int(p >= threshold) for p in probs]


def needs_standardize(ckpt):
    """True when the checkpoint was trained on brain-cropped images: flagged in
    its config, its training images came from a *_clean dataset folder, or
    they carry the '<orig name>.png' double extension of `clean_relpath`."""
    if ckpt.get("config", {}).get("standardized"):
        return True
    items = ckpt.get("train_items", [])[:50]
    if not items:
        return False
    double_ext = 0
    for path, _ in items:
        parts = str(path).replace("\\", "/").split("/")
        if any(p.endswith("_clean") for p in parts[:-1]):
            return True
        stem, ext = os.path.splitext(parts[-1])
        if ext.lower() == ".png" and os.path.splitext(stem)[1].lower() in IMAGE_EXTS:
            double_ext += 1
    return double_ext == len(items)

