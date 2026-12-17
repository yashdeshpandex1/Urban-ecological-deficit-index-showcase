### Public model registry and loss exports for the showcase repository.

import torch.nn as nn

from models.losses import SUPPORTED_LOSSES, build_loss
from models.swin_unet import SwinV2UNet
from models.unet import UNet, UNetLight

MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "UNet": UNet,
    "UNetLight": UNetLight,
    "SwinV2UNet": SwinV2UNet,
}


def get_model(
    model_name: str,
    in_channels: int = 35,
    out_channels: int = 4,
    dropout_rate: float = 0.2,
    pretrain: bool = False,
) -> nn.Module:
    """Instantiates a showcased spatial architecture by registry name."""
    if model_name not in MODEL_REGISTRY:
        valid = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unknown model '{model_name}'. Available: {valid}")
    return MODEL_REGISTRY[model_name](
        in_channels=in_channels,
        out_channels=out_channels,
        dropout_rate=dropout_rate,
        pretrain=pretrain,
    )


__all__ = [
    "MODEL_REGISTRY",
    "SUPPORTED_LOSSES",
    "SwinV2UNet",
    "UNet",
    "UNetLight",
    "build_loss",
    "get_model",
]