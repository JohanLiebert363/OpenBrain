"""ResNet-18 classifier: class 0 = no_tumor, class 1 = tumor."""
import os

import torch
from torch import nn
from torchvision import models


ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}
DEFAULT_ARCH = "resnet18"


def build_model(pretrained: bool = True, arch: str = DEFAULT_ARCH) -> nn.Module:
    """Build a ResNet (`arch` in ARCHS) with a 2-output head.

    With pretrained=False no weights are downloaded (no network access).
    Every arch keeps `model.layer4` and `model.fc`, so staged training and
    Grad-CAM work unchanged.
    """
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {tuple(ARCHS)}, got {arch!r}")
    ctor, default_weights = ARCHS[arch]
    model = ctor(weights=default_weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def checkpoint_arch(ckpt: dict) -> str:
    """The arch a checkpoint was trained with (old checkpoints: resnet18)."""
    return ckpt.get("config", {}).get("arch", DEFAULT_ARCH)


STAGES = ("full", "head", "layer4")


def set_trainable(model: nn.Module, stage: str) -> None:
    """Choose which parameters train.

    "head":   only the classifier `fc` (backbone frozen, ImageNet features kept)
    "layer4": the last residual block `layer4` plus `fc`
    "full":   every parameter (whole-network fine-tuning)
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    trainable = {"full": None, "head": ("fc",), "layer4": ("layer4", "fc")}[stage]
    for name, p in model.named_parameters():
        p.requires_grad = trainable is None or name.split(".")[0] in trainable


def set_train_mode(model: nn.Module) -> None:
    """model.train(), but BatchNorm layers whose parameters are frozen stay in
    eval mode so their pretrained running statistics are not overwritten."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(
                p.requires_grad for p in m.parameters()):
            m.eval()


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
