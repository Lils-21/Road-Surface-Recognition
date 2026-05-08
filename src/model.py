"""Model builders for the grid classification baseline."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(num_classes: int = 4, pretrained: bool = True, model_name: str = "resnet18") -> nn.Module:
    """Build a torchvision ResNet18 classifier.

    ``pretrained=True`` uses ImageNet weights through torchvision's new
    weights API. If the weight download/cache lookup fails, rerun the caller
    with ``pretrained=False`` to train from random initialization.
    """
    if model_name != "resnet18":
        raise ValueError(f"Only model_name='resnet18' is implemented for now, got {model_name!r}")

    try:
        from torchvision.models import ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        try:
            model = models.resnet18(weights=weights)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    "Failed to load/download ImageNet pretrained weights for ResNet18. "
                    "Please check network access or rerun with pretrained=False / omit --pretrained."
                ) from exc
            raise
    except ImportError:
        try:
            model = models.resnet18(pretrained=pretrained)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    "Failed to load/download ImageNet pretrained weights for ResNet18. "
                    "Please check network access or rerun with pretrained=False / omit --pretrained."
                ) from exc
            raise

    # torchvision 的 ResNet18 默认用于 ImageNet 1000 类；本项目只需要输出 4 个路面类别。
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
