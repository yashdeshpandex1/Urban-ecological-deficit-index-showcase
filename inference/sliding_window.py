### Memory-safe sliding-window tile inference with flat overlap averaging.

import torch
import torch.nn as nn

from preprocessing.raster_schema import NODATA_THRESHOLD, RAW_BAND_COUNT, SEASONS


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolves 'auto' to CUDA when available, otherwise CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _sanitize_batch(batch: torch.Tensor) -> torch.Tensor:
    """Replaces residual NoData sentinels (<= NODATA_THRESHOLD) or non-finite values with 0.0."""
    valid = (batch > NODATA_THRESHOLD) & torch.isfinite(batch)
    return torch.where(valid, batch, torch.zeros_like(batch))


def compute_tile_origins(length: int, patch_size: int, stride: int) -> list[int]:
    """
    Returns strictly increasing tile start coordinates covering [0, length) without
    duplicate edge tiles.
    """
    if patch_size <= 0 or stride <= 0:
        raise ValueError(
            f"patch_size and stride must be positive, got patch_size={patch_size}, stride={stride}."
        )
    if length < patch_size:
        raise ValueError(
            f"Spatial dimension ({length}) is smaller than patch_size ({patch_size})."
        )

    origins = list(range(0, length - patch_size + 1, stride))
    last_origin = length - patch_size
    if not origins or origins[-1] != last_origin:
        origins.append(last_origin)
    return origins


def split_stitched_predictions(
    stitched: torch.Tensor,
    num_seasons: int = len(SEASONS),
) -> dict[str, torch.Tensor]:
    """
    Splits a 12-channel stitched prediction tensor [EBBI(4), NDVI(4), NDWI(4)] into
    named (4, H, W) seasonal tensors and computes Ecological Deficit:
        DEF = EBBI - 0.5 * (NDVI + NDWI)
    """
    expected = 3 * num_seasons
    if stitched.ndim != 3 or stitched.shape[0] != expected:
        raise ValueError(
            f"Expected stitched tensor of shape ({expected}, H, W), got {tuple(stitched.shape)}."
        )

    ebbi = stitched[0:num_seasons]
    ndvi = stitched[num_seasons : 2 * num_seasons]
    ndwi = stitched[2 * num_seasons : 3 * num_seasons]
    deficit = ebbi - 0.5 * (ndvi + ndwi)

    return {"EBBI": ebbi, "NDVI": ndvi, "NDWI": ndwi, "DEF": deficit}


def run_sliding_window(
    model: nn.Module,
    spatial_tensor: torch.Tensor,
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 16,
    device: str | torch.device = "auto",
) -> torch.Tensor:
    """
    Runs batched sliding-window inference over a full-city (C, H, W) tensor using
    flat overlap averaging while keeping full canvases on CPU to protect 6GB VRAM.

    Returns:
        torch.Tensor: Stitched float32 CPU prediction tensor of shape (out_channels, H, W).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if spatial_tensor.ndim != 3:
        raise ValueError(
            f"Expected 3D spatial_tensor (C, H, W), got shape {tuple(spatial_tensor.shape)}."
        )

    target_device = _resolve_device(device)
    use_amp = target_device.type == "cuda"

    model.eval()
    cpu_spatial = spatial_tensor.detach().cpu()

    channels, height, width = cpu_spatial.shape
    y_origins = compute_tile_origins(height, patch_size, stride)
    x_origins = compute_tile_origins(width, patch_size, stride)

    # Cap inference batch size for multi-year temporal stacks to stay inside 6GB VRAM
    effective_batch_size = min(batch_size, 8) if channels > RAW_BAND_COUNT else batch_size

    # Probe output channel count on a single tile
    with torch.inference_mode():
        probe_patch = cpu_spatial[:, :patch_size, :patch_size].unsqueeze(0).to(
            target_device, non_blocking=True
        )
        probe_patch = _sanitize_batch(probe_patch)
        with torch.autocast(device_type=target_device.type, dtype=torch.bfloat16, enabled=use_amp):
            probe_out = model(probe_patch)
            if isinstance(probe_out, tuple):
                probe_out = torch.cat(probe_out, dim=1)

        out_channels = int(probe_out.shape[1])
        del probe_patch, probe_out

    prediction_canvas = torch.zeros((out_channels, height, width), dtype=torch.float32, device="cpu")
    count_canvas = torch.zeros((1, height, width), dtype=torch.float32, device="cpu")

    patch_buffer: list[torch.Tensor] = []
    coord_buffer: list[tuple[int, int, int, int]] = []

    def _flush_batch() -> None:
        if not patch_buffer:
            return
        batch_tensor = torch.stack(patch_buffer).to(target_device, non_blocking=True)
        batch_tensor = _sanitize_batch(batch_tensor)

        with torch.inference_mode():
            with torch.autocast(
                device_type=target_device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                preds = model(batch_tensor)
                if isinstance(preds, tuple):
                    preds = torch.cat(preds, dim=1)

        preds_cpu = preds.to(dtype=torch.float32, device="cpu")
        del batch_tensor, preds

        for idx, (ys, ye, xs, xe) in enumerate(coord_buffer):
            prediction_canvas[:, ys:ye, xs:xe] += preds_cpu[idx]
            count_canvas[:, ys:ye, xs:xe] += 1.0

        patch_buffer.clear()
        coord_buffer.clear()

    for ys in y_origins:
        ye = ys + patch_size
        for xs in x_origins:
            xe = xs + patch_size
            patch_buffer.append(cpu_spatial[:, ys:ye, xs:xe])
            coord_buffer.append((ys, ye, xs, xe))

            if len(patch_buffer) == effective_batch_size:
                _flush_batch()

    _flush_batch()
    return prediction_canvas / count_canvas.clamp(min=1.0)