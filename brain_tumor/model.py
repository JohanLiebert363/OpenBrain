"""ResNet-18 classifier: class 0 = no_tumor, class 1 = tumor."""
import os

import torch
from torch import nn
from torchvision import models


def build_model(pretrained: bool = True) -> nn.Module:
    """Build ResNet-18 with a 2-output head.

    With pretrained=False no weights are downloaded (no network access).
    `model.layer4` stays accessible for Grad-CAM.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def load_checkpoint(path, device="cpu") -> dict:
    """Safely load a training checkpoint (tensors/lists/str/int only)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError(f"{path} is not a valid checkpoint file: {exc}") from exc
    missing = [k for k in ("model_state", "test_items")
               if not isinstance(ckpt, dict) or k not in ckpt]
    if missing:
        raise ValueError(f"checkpoint {path} is missing key(s): {', '.join(missing)}")
    return ckpt
