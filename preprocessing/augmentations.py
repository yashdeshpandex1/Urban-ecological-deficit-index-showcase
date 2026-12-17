### Spatial D4 dihedral symmetry and physically consistent land-cover intervention augmentations.

import torch

from preprocessing.raster_schema import (
    NODATA_THRESHOLD,
    NODATA_VALUE,
    RAW_BAND_COUNT,
    SEASONS,
)

BANDS_PER_SEASON = 7
GREEN_OFFSET = 1
RED_OFFSET = 2
NIR_OFFSET = 4
SWIR_OFFSET = 5
TIR_OFFSET = 6

EBBI_INDEX = 0
NDVI_INDEX = 1


def apply_d4_augmentation(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int | None = None,
    flip_h: bool | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Applies an identical D4 dihedral symmetry transform (90-degree rotations and
    optional horizontal flip) across spatial dimensions (-2, -1) of x and y.
    """
    if k is None:
        k = int(torch.randint(0, 4, (1,), generator=generator).item())
    else:
        k = k % 4

    if flip_h is None:
        flip_h = bool(torch.randint(0, 2, (1,), generator=generator).item())

    x_aug = x
    y_aug = y

    if k:
        x_aug = torch.rot90(x_aug, k=k, dims=(-2, -1))
        y_aug = torch.rot90(y_aug, k=k, dims=(-2, -1))

    if flip_h:
        x_aug = torch.flip(x_aug, dims=(-1,))
        y_aug = torch.flip(y_aug, dims=(-1,))

    return x_aug.contiguous(), y_aug.contiguous()


def apply_synthetic_intervention(
    x: torch.Tensor,
    y: torch.Tensor,
    prob: float = 0.0,
    min_box_frac: float = 0.15,
    max_box_frac: float = 0.40,
    strength_range: tuple[float, float] = (0.15, 0.35),
    mode: str | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Applies a physically consistent localized synthetic land-cover intervention
    (urban greening or urbanization) to a random rectangular sub-region of
    GEE-scale satellite tensor x (T*35, H, W) and target y (3, 4, H, W).

    Valid pixels inside the box receive coupled spectral (S2 reflectance x10,000,
    Landsat Kelvin) and target index shifts to discourage identity-map memorization
    across years; NoData pixels in y (<= NODATA_THRESHOLD) are strictly preserved.
    """
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be in [0.0, 1.0], got {prob}.")
    if x.ndim != 3 or x.shape[0] % RAW_BAND_COUNT != 0:
        raise ValueError(
            f"Expected x shape (T*{RAW_BAND_COUNT}, H, W), got {tuple(x.shape)}."
        )
    if y.ndim != 4 or y.shape[0] < 3 or y.shape[1] != len(SEASONS):
        raise ValueError(
            f"Expected y shape (3, {len(SEASONS)}, H, W), got {tuple(y.shape)}."
        )
    if mode is not None and mode not in ("greening", "urbanization"):
        raise ValueError(f"mode must be 'greening', 'urbanization', or None; got '{mode}'.")

    if prob == 0.0:
        return x, y

    if prob < 1.0:
        roll = float(torch.rand(1, generator=generator).item())
        if roll >= prob:
            return x, y

    _, height, width = x.shape
    min_h = max(1, int(height * min_box_frac))
    max_h = max(min_h, int(height * max_box_frac))
    min_w = max(1, int(width * min_box_frac))
    max_w = max(min_w, int(width * max_box_frac))

    box_h = int(torch.randint(min_h, max_h + 1, (1,), generator=generator).item())
    box_w = int(torch.randint(min_w, max_w + 1, (1,), generator=generator).item())
    top = int(torch.randint(0, max(1, height - box_h + 1), (1,), generator=generator).item())
    left = int(torch.randint(0, max(1, width - box_w + 1), (1,), generator=generator).item())

    if mode is None:
        is_greening = bool(torch.randint(0, 2, (1,), generator=generator).item())
    else:
        is_greening = mode == "greening"

    low, high = strength_range
    strength = low + (high - low) * float(torch.rand(1, generator=generator).item())
    sign = 1.0 if is_greening else -1.0

    x_aug = x.clone()
    y_aug = y.clone()

    r_slice = slice(top, top + box_h)
    c_slice = slice(left, left + box_w)

    # Only mutate pixels that have valid target ground truth
    y_box = y_aug[:, :, r_slice, c_slice]
    valid_ebbi = y_box[EBBI_INDEX] > NODATA_THRESHOLD
    valid_ndvi = y_box[NDVI_INDEX] > NODATA_THRESHOLD
    valid_spatial = (valid_ebbi & valid_ndvi).any(dim=0)

    if not bool(valid_spatial.any()):
        return x_aug, y_aug

    num_years = x_aug.shape[0] // RAW_BAND_COUNT
    for yr in range(num_years):
        yr_base = yr * RAW_BAND_COUNT
        for s_idx in range(len(SEASONS)):
            s_base = yr_base + s_idx * BANDS_PER_SEASON
            # Greening: +Green, -Red, +NIR, -SWIR (S2 reflectance x10000), -Thermal (Kelvin)
            deltas = (
                (GREEN_OFFSET, 2000.0 * sign * strength, 0.0),
                (RED_OFFSET, -3500.0 * sign * strength, 0.0),
                (NIR_OFFSET, 6000.0 * sign * strength, 0.0),
                (SWIR_OFFSET, -4500.0 * sign * strength, 0.0),
                (TIR_OFFSET, -20.0 * sign * strength, 200.0),
            )
            for offset, delta, min_val in deltas:
                band = x_aug[s_base + offset, r_slice, c_slice]
                updated = torch.clamp(band + delta, min=min_val)
                x_aug[s_base + offset, r_slice, c_slice] = torch.where(
                    valid_spatial, updated, band
                )

    # Coupled target updates (NDVI up & EBBI down for greening; preserve NoData)
    ndvi_updated = torch.clamp(y_box[NDVI_INDEX] + 0.80 * sign * strength, -1.0, 1.0)
    ebbi_updated = torch.clamp(y_box[EBBI_INDEX] - 0.60 * sign * strength, -1.0, 1.0)

    y_box[NDVI_INDEX] = torch.where(
        valid_ndvi, ndvi_updated, torch.full_like(ndvi_updated, NODATA_VALUE)
    )
    y_box[EBBI_INDEX] = torch.where(
        valid_ebbi, ebbi_updated, torch.full_like(ebbi_updated, NODATA_VALUE)
    )

    return x_aug, y_aug