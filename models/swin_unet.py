### Hybrid Swin Transformer V2 encoder with full-resolution CNN stem and U-Net decoder.

import timm
import torch
import torch.nn as nn

from models.blocks import DoubleConv


class SwinV2UNet(nn.Module):
    """
    Hybrid hierarchical vision transformer + CNN decoder:
      - Shallow 256x256 DoubleConv stem preserving 10m urban edge detail (zeroed during
        MAE pretraining to prevent unmasked patch leakage)
      - SwinV2-Tiny (window8, 256x256) multi-scale backbone via `timm`
      - 4-stage CNN decoder restoring 256x256 predictions for (EBBI, NDVI, NDWI)
    """

    EXPECTED_SPATIAL_SIZE = 256

    def __init__(
        self,
        in_channels: int = 35,
        out_channels: int = 4,
        dropout_rate: float = 0.1,
        pretrain: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_pretrain_head = pretrain or (out_channels == in_channels)

        # 0. Full-resolution shallow stem
        self.stem = DoubleConv(in_channels, 32, dropout_rate=0.0)

        # 1. Swin Transformer V2 Tiny Encoder (stages: 96, 192, 384, 768)
        self.encoder = timm.create_model(
            "swinv2_tiny_window8_256",
            pretrained=False,
            features_only=True,
            in_chans=in_channels,
            proj_drop_rate=dropout_rate,
            drop_path_rate=min(0.3, dropout_rate * 1.5),
        )

        # 2. CNN Decoder
        self.upconv1 = nn.ConvTranspose2d(768, 384, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(384 + 384, 384, dropout_rate=dropout_rate)

        self.upconv2 = nn.ConvTranspose2d(384, 192, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(192 + 192, 192, dropout_rate=dropout_rate)

        self.upconv3 = nn.ConvTranspose2d(192, 96, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(96 + 96, 96, dropout_rate=dropout_rate * 0.5)

        self.upconv4 = nn.ConvTranspose2d(96, 64, kernel_size=4, stride=4)
        self.dec4 = DoubleConv(64 + 32, 64, dropout_rate=0.0)

        # 3. Prediction / Reconstruction Heads
        if self.is_pretrain_head:
            self.mae_head = nn.Conv2d(64, in_channels, kernel_size=1)
        else:
            self.ebbi_head = nn.Conv2d(64, out_channels, kernel_size=1)
            self.ndvi_head = nn.Conv2d(64, out_channels, kernel_size=1)
            self.ndwi_head = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(
        self, x_spatial: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = x_spatial.shape
        if h != self.EXPECTED_SPATIAL_SIZE or w != self.EXPECTED_SPATIAL_SIZE:
            raise ValueError(
                f"SwinV2UNet requires ({self.EXPECTED_SPATIAL_SIZE}, {self.EXPECTED_SPATIAL_SIZE}) "
                f"inputs, got ({h}, {w})."
            )

        s0 = self.stem(x_spatial)
        if self.is_pretrain_head:
            s0 = torch.zeros_like(s0)

        features = self.encoder(x_spatial)
        e1, e2, e3, e4 = features[0], features[1], features[2], features[3]

        # Standardize NHWC -> NCHW if timm returns channel-last feature maps
        if e1.shape[1] != 96 and e1.shape[-1] == 96:
            e1 = e1.permute(0, 3, 1, 2).contiguous()
            e2 = e2.permute(0, 3, 1, 2).contiguous()
            e3 = e3.permute(0, 3, 1, 2).contiguous()
            e4 = e4.permute(0, 3, 1, 2).contiguous()

        d1 = self.dec1(torch.cat([self.upconv1(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upconv2(d1), e2], dim=1))
        d3 = self.dec3(torch.cat([self.upconv3(d2), e1], dim=1))
        d4 = self.dec4(torch.cat([self.upconv4(d3), s0], dim=1))

        if self.is_pretrain_head:
            return self.mae_head(d4)

        return self.ebbi_head(d4), self.ndvi_head(d4), self.ndwi_head(d4)