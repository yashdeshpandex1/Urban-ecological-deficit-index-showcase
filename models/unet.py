"""Reusable neural building blocks for spatial and spatiotemporal U-Net architectures."""

import torch
import torch.nn as nn


def scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """
    Identity in the forward pass; scales gradients flowing backward into shared
    layers by `scale` (e.g., preventing noisy monsoon targets from destabilizing
    shared encoder features).
    """
    if scale <= 0.0:
        return x.detach()
    if scale >= 1.0:
        return x
    return x * scale + x.detach() * (1.0 - scale)


class DoubleConv(nn.Module):
    """Standard double 3x3 Conv-BatchNorm-ReLU block with optional spatial dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}.")

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0.0:
            layers.append(nn.Dropout2d(p=dropout_rate))

        self.double_conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class ConvBlock(nn.Module):
    """Double 3x3 Conv-BatchNorm-GELU block with optional spatial dropout."""

    def __init__(self, in_ch: int, out_ch: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0), got {dropout_rate}.")

        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        ]
        if dropout_rate > 0.0:
            layers.append(nn.Dropout2d(p=dropout_rate))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EBBIRefinementHead(nn.Module):
    """Dedicated 3x3 residual spatial refinement head for high-frequency urban EBBI edges."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
        )
        self.act = nn.GELU()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(x + self.refine(x))
        return self.proj(x)


class GroupedSeasonalDoubleConv(nn.Module):
    """Executes independent seasonal DoubleConv branches in a single grouped convolution."""

    def __init__(
        self,
        in_ch_per_season: int,
        out_ch_per_season: int,
        seasons: int = 4,
    ) -> None:
        super().__init__()
        if seasons <= 0:
            raise ValueError(f"seasons must be positive, got {seasons}.")

        tot_in = in_ch_per_season * seasons
        tot_out = out_ch_per_season * seasons
        self.block = nn.Sequential(
            nn.Conv2d(tot_in, tot_out, kernel_size=3, padding=1, groups=seasons, bias=False),
            nn.BatchNorm2d(tot_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(tot_out, tot_out, kernel_size=3, padding=1, groups=seasons, bias=False),
            nn.BatchNorm2d(tot_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvLSTMCell(nn.Module):
    """2D Convolutional LSTM cell for spatial-temporal bottleneck recurrence."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def init_hidden(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocates zero-initialized (h, c) tensors matching input device and AMP dtype."""
        h = torch.zeros(batch_size, self.hidden_channels, height, width, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_channels, height, width, device=device, dtype=dtype)
        return h, c

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_cur, c_cur = hidden
        combined = torch.cat([x, h_cur], dim=1)
        gates = self.conv(combined)

        cc_i, cc_f, cc_o, cc_g = torch.split(gates, self.hidden_channels, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next


class TemporalAttentionModule(nn.Module):
    """Pixel-wise scaled dot-product self-attention across T annual snapshots."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.key_dim = max(1, channels // 8)
        self.query = nn.Conv2d(channels, self.key_dim, kernel_size=1)
        self.key = nn.Conv2d(channels, self.key_dim, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_time: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x_time.shape
        x_flat = x_time.reshape(b * t, c, h, w)

        q = self.query(x_flat).reshape(b, t, self.key_dim, h * w).permute(0, 3, 1, 2)
        k = self.key(x_flat).reshape(b, t, self.key_dim, h * w).permute(0, 3, 2, 1)

        attn = torch.matmul(q, k) / (self.key_dim ** 0.5)
        attn = self.softmax(attn)

        v = self.value(x_flat).reshape(b, t, c, h * w).permute(0, 3, 1, 2)
        out = torch.matmul(attn, v).permute(0, 2, 3, 1).reshape(b, t, c, h, w)

        return x_time + out