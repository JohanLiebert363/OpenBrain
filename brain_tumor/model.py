"""ResNet-18 classifier: class 0 = no_tumor, class 1 = tumor."""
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
