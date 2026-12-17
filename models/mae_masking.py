"""Self-supervised MAE block masking, cross-modal season drop, and target standardization."""

import torch
import torch.nn.functional as F

from preprocessing.raster_schema import NODATA_THRESHOLD, RAW_BAND_COUNT


def sanitize_input(x: torch.Tensor) -> torch.Tensor:
    """Replaces residual NoData sentinels (<= NODATA_THRESHOLD) or non-finite values with 0.0."""
    valid = (x > NODATA_THRESHOLD) & torch.isfinite(x)
    return torch.where(valid, x, torch.zeros_like(x))


def normalize_mae_input(
    original_x: torch.Tensor,
    global_mean: torch.Tensor,
    global_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Cleans NoData for raw model input (matching fine-tuning/inference scale) and
    standardizes MAE reconstruction targets using fixed dataset-wide per-channel stats.
    """
    valid_x = (original_x > NODATA_THRESHOLD) & torch.isfinite(original_x)
    raw_safe_x = torch.where(valid_x, original_x, torch.zeros_like(original_x))
    norm_x = torch.where(
        valid_x,
        ((original_x.float() - global_mean) / global_std).clamp(-10.0, 10.0),
        torch.zeros_like(original_x, dtype=torch.float32),
    )
    return raw_safe_x, norm_x, valid_x


def generate_block_mask(
    b: int,
    c: int,
    h: int,
    w: int,
    device: torch.device | str,
    dtype: torch.dtype,
    block_size: int = 16,
    mask_ratio: float = 0.75,
    season_drop_prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a spatial block mask (1 = visible, 0 = masked) and optionally drops an
    entire 7-band seasonal Optical+Thermal group while keeping SAR (28..32) and
    DEM (32..35) intact to force cross-modal reconstruction.

    When Monsoon (s_idx=1) is dropped, it acts as input-noise augmentation without
    forcing reconstruction of cloud-prone Monsoon pixels in `loss_target_mask`.
    """
    low_h, low_w = max(1, h // block_size), max(1, w // block_size)
    low_res_mask = (
        torch.rand((b, 1, low_h, low_w), device=device, generator=generator) > mask_ratio
    ).to(dtype)
    spatial_mask = F.interpolate(low_res_mask, size=(h, w), mode="nearest")

    input_mask = spatial_mask.expand(b, c, h, w).clone()
    loss_target_mask = input_mask == 0

    if season_drop_prob > 0.0 and c % RAW_BAND_COUNT == 0:
        num_years = c // RAW_BAND_COUNT
        for i in range(b):
            if torch.rand(1, device=device, generator=generator).item() < season_drop_prob:
                s_idx = int(torch.randint(0, 4, (1,), device=device, generator=generator).item())
                for y_idx in range(num_years):
                    ch_start = y_idx * RAW_BAND_COUNT + s_idx * 7
                    ch_end = ch_start + 7
                    input_mask[i, ch_start:ch_end, :, :] = 0.0
                    loss_target_mask[i, ch_start:ch_end, :, :] = s_idx != 1

    return input_mask, loss_target_mask