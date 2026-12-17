### Ground-truth target loading and All-Sky / Clear-Sky ecological deficit metrics.

import os
import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
from skimage.metrics import structural_similarity as ssim

from preprocessing.raster_schema import (
    DEFAULT_PROCESSED_DIR,
    NODATA_THRESHOLD,
    SEASONS,
    TARGET_INDICES,
    build_target_tif_path,
)

CLEAR_SKY_SEASON_INDICES = (0, 2, 3)  # Summer, PostMonsoon, Winter (excludes cloud-prone Monsoon=1)


def load_processed_targets(
    city: str,
    year: int,
    split: str = "test",
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Loads the 12 seasonal ground-truth target GeoTIFFs for a city/year and returns
    `(gt_ebbi, gt_ndvi, gt_ndwi)` as `(4, H, W)` float32 CPU tensors with NoData as NaN.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got '{split}'.")

    indices: dict[str, torch.Tensor] = {}
    for target_name in TARGET_INDICES:
        season_slices: list[torch.Tensor] = []
        for season in SEASONS:
            tif_path = build_target_tif_path(
                city=city,
                year=year,
                index_name=target_name,
                season=season,
                split=split,
                processed_dir=str(processed_dir),
            )
            if not os.path.exists(tif_path):
                raise FileNotFoundError(f"Missing processed ground truth target: {tif_path}")

            with rasterio.open(tif_path) as src:
                data = src.read(1).astype(np.float32)
                data = np.where((data <= NODATA_THRESHOLD) | ~np.isfinite(data), np.nan, data)
                season_slices.append(torch.from_numpy(data))

        indices[target_name] = torch.stack(season_slices, dim=0)

    return indices["EBBI"], indices["NDVI"], indices["NDWI"]


def compute_2d_array_metrics(
    pred_2d: np.ndarray,
    gt_2d: np.ndarray,
    valid_mask: np.ndarray,
    prefix: str = "DEF",
    compute_structural: bool = True,
) -> dict[str, float]:
    """Computes pixel-wise, threshold-accuracy, spatial edge-MAE, and masked SSIM metrics."""
    if not np.any(valid_mask):
        out = {
            f"{prefix}_R2": np.nan,
            f"{prefix}_RMSE": np.nan,
            f"{prefix}_MAE": np.nan,
            f"{prefix}_Acc_2Pct": np.nan,
            f"{prefix}_Acc_5Pct": np.nan,
            f"{prefix}_Acc_10Pct": np.nan,
            f"{prefix}_Edge_MAE": np.nan,
            f"{prefix}_P95_Err": np.nan,
            f"{prefix}_Bias": np.nan,
            f"{prefix}_Pearson_R": np.nan,
            f"{prefix}_PSNR": np.nan,
        }
        if compute_structural:
            out[f"{prefix}_SSIM"] = np.nan
        return out

    p_val = pred_2d[valid_mask].astype(np.float64)
    g_val = gt_2d[valid_mask].astype(np.float64)
    diff = p_val - g_val
    abs_err = np.abs(diff)

    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))
    bias = float(np.mean(diff))
    p95_err = float(np.percentile(abs_err, 95))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((g_val - np.mean(g_val)) ** 2))
    r2 = 1.0 - (ss_res / (ss_tot + 1e-8)) if ss_tot > 0.0 else 0.0

    if np.std(p_val) > 1e-8 and np.std(g_val) > 1e-8:
        pearson_r = float(np.corrcoef(p_val, g_val)[0, 1])
    else:
        pearson_r = 0.0

    acc_02 = float(np.mean(abs_err < 0.02) * 100.0)
    acc_05 = float(np.mean(abs_err < 0.05) * 100.0)
    acc_10 = float(np.mean(abs_err < 0.10) * 100.0)
    psnr = float(10.0 * np.log10((2.0 ** 2) / (mse + 1e-10)))

    # Mask-safe 1st-order spatial finite-difference error (dx, dy)
    mask_dx = valid_mask[:, 1:] & valid_mask[:, :-1]
    mask_dy = valid_mask[1:, :] & valid_mask[:-1, :]
    edge_errs: list[float] = []
    if np.any(mask_dx):
        dx_p = pred_2d[:, 1:] - pred_2d[:, :-1]
        dx_g = gt_2d[:, 1:] - gt_2d[:, :-1]
        edge_errs.append(float(np.mean(np.abs(dx_p[mask_dx] - dx_g[mask_dx]))))
    if np.any(mask_dy):
        dy_p = pred_2d[1:, :] - pred_2d[:-1, :]
        dy_g = gt_2d[1:, :] - gt_2d[:-1, :]
        edge_errs.append(float(np.mean(np.abs(dy_p[mask_dy] - dy_g[mask_dy]))))
    edge_mae = float(np.mean(edge_errs)) if edge_errs else 0.0

    out = {
        f"{prefix}_R2": round(r2, 4),
        f"{prefix}_RMSE": round(rmse, 4),
        f"{prefix}_MAE": round(mae, 4),
        f"{prefix}_Acc_2Pct": round(acc_02, 2),
        f"{prefix}_Acc_5Pct": round(acc_05, 2),
        f"{prefix}_Acc_10Pct": round(acc_10, 2),
        f"{prefix}_Edge_MAE": round(edge_mae, 4),
        f"{prefix}_P95_Err": round(p95_err, 4),
        f"{prefix}_Bias": round(bias, 4),
        f"{prefix}_Pearson_R": round(pearson_r, 4),
        f"{prefix}_PSNR": round(psnr, 2),
    }

    if compute_structural:
        # Average SSIM strictly inside valid_mask so 0-padded borders cannot inflate scores
        p_clean = np.where(valid_mask, pred_2d, 0.0).astype(np.float32)
        g_clean = np.where(valid_mask, gt_2d, 0.0).astype(np.float32)
        win_size = min(7, p_clean.shape[0], p_clean.shape[1])
        if win_size % 2 == 0:
            win_size -= 1
        if win_size >= 3:
            _, ssim_map = ssim(g_clean, p_clean, data_range=2.0, win_size=win_size, full=True)
            out[f"{prefix}_SSIM"] = round(float(np.mean(ssim_map[valid_mask])), 4)
        else:
            out[f"{prefix}_SSIM"] = np.nan

    return out


def compute_ecological_deficit_metrics(
    pred_tensor: torch.Tensor,
    gt_ebbi: torch.Tensor,
    gt_ndvi: torch.Tensor,
    gt_ndwi: torch.Tensor,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """
    Computes All-Sky annual, Clear-Sky (Summer/PostMonsoon/Winter), and per-season
    evaluation metrics alongside 2D spatial arrays for downstream visualization.
    """
    p_ebbi_s = pred_tensor[0:4].detach().cpu().numpy()
    p_ndvi_s = pred_tensor[4:8].detach().cpu().numpy()
    p_ndwi_s = pred_tensor[8:12].detach().cpu().numpy()

    g_ebbi_s = gt_ebbi.detach().cpu().numpy()
    g_ndvi_s = gt_ndvi.detach().cpu().numpy()
    g_ndwi_s = gt_ndwi.detach().cpu().numpy()

    # 1. Full 4-Season Annual Means (align NaN seasons before averaging)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        g_ebbi_mean = np.nanmean(g_ebbi_s, axis=0)
        g_ndvi_mean = np.nanmean(g_ndvi_s, axis=0)
        g_ndwi_mean = np.nanmean(g_ndwi_s, axis=0)

        p_ebbi_mean = np.nanmean(np.where(np.isnan(g_ebbi_s), np.nan, p_ebbi_s), axis=0)
        p_ndvi_mean = np.nanmean(np.where(np.isnan(g_ndvi_s), np.nan, p_ndvi_s), axis=0)
        p_ndwi_mean = np.nanmean(np.where(np.isnan(g_ndwi_s), np.nan, p_ndwi_s), axis=0)

    pred_def = np.clip(p_ebbi_mean - 0.5 * (p_ndvi_mean + p_ndwi_mean), -1.0, 1.0)
    gt_def = np.clip(g_ebbi_mean - 0.5 * (g_ndvi_mean + g_ndwi_mean), -1.0, 1.0)

    valid_mask = (
        ~np.isnan(gt_def)
        & ~np.isnan(pred_def)
        & ~np.isnan(g_ebbi_mean)
        & ~np.isnan(g_ndvi_mean)
        & ~np.isnan(g_ndwi_mean)
    )

    metrics: dict[str, float] = {}
    metrics.update(
        compute_2d_array_metrics(pred_def, gt_def, valid_mask, prefix="DEF", compute_structural=True)
    )
    metrics.update(
        compute_2d_array_metrics(
            p_ebbi_mean, g_ebbi_mean, valid_mask, prefix="EBBI", compute_structural=True
        )
    )
    metrics.update(
        compute_2d_array_metrics(
            p_ndvi_mean, g_ndvi_mean, valid_mask, prefix="NDVI", compute_structural=False
        )
    )
    metrics.update(
        compute_2d_array_metrics(
            p_ndwi_mean, g_ndwi_mean, valid_mask, prefix="NDWI", compute_structural=False
        )
    )

    # 2. Clear-Sky Composite Metrics (excludes cloud-prone Monsoon=1)
    cs = list(CLEAR_SKY_SEASON_INDICES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        g_ebbi_cs = np.nanmean(g_ebbi_s[cs], axis=0)
        g_ndvi_cs = np.nanmean(g_ndvi_s[cs], axis=0)
        g_ndwi_cs = np.nanmean(g_ndwi_s[cs], axis=0)

        p_ebbi_cs = np.nanmean(np.where(np.isnan(g_ebbi_s[cs]), np.nan, p_ebbi_s[cs]), axis=0)
        p_ndvi_cs = np.nanmean(np.where(np.isnan(g_ndvi_s[cs]), np.nan, p_ndvi_s[cs]), axis=0)
        p_ndwi_cs = np.nanmean(np.where(np.isnan(g_ndwi_s[cs]), np.nan, p_ndwi_s[cs]), axis=0)

    pred_def_cs = np.clip(p_ebbi_cs - 0.5 * (p_ndvi_cs + p_ndwi_cs), -1.0, 1.0)
    gt_def_cs = np.clip(g_ebbi_cs - 0.5 * (g_ndvi_cs + g_ndwi_cs), -1.0, 1.0)
    cs_mask = (
        ~np.isnan(gt_def_cs)
        & ~np.isnan(pred_def_cs)
        & ~np.isnan(g_ebbi_cs)
        & ~np.isnan(g_ndvi_cs)
        & ~np.isnan(g_ndwi_cs)
    )

    metrics.update(
        compute_2d_array_metrics(
            pred_def_cs, gt_def_cs, cs_mask, prefix="DEF_ClearSky", compute_structural=False
        )
    )
    metrics.update(
        compute_2d_array_metrics(
            p_ebbi_cs, g_ebbi_cs, cs_mask, prefix="EBBI_ClearSky", compute_structural=False
        )
    )

    # 3. Per-Season Deficit R^2
    for s_idx, s_name in enumerate(SEASONS):
        p_def_s = np.clip(p_ebbi_s[s_idx] - 0.5 * (p_ndvi_s[s_idx] + p_ndwi_s[s_idx]), -1.0, 1.0)
        g_def_s = np.clip(g_ebbi_s[s_idx] - 0.5 * (g_ndvi_s[s_idx] + g_ndwi_s[s_idx]), -1.0, 1.0)
        s_mask = ~np.isnan(g_def_s) & ~np.isnan(p_def_s)
        if np.any(s_mask):
            diff_s = p_def_s[s_mask].astype(np.float64) - g_def_s[s_mask].astype(np.float64)
            ss_res_s = float(np.sum(diff_s ** 2))
            g_valid_s = g_def_s[s_mask].astype(np.float64)
            ss_tot_s = float(np.sum((g_valid_s - np.mean(g_valid_s)) ** 2))
            metrics[f"DEF_{s_name}_R2"] = round(1.0 - (ss_res_s / (ss_tot_s + 1e-8)), 4)
        else:
            metrics[f"DEF_{s_name}_R2"] = np.nan

    arrays = {
        "gt_def": gt_def,
        "pred_def": pred_def,
        "error_def": np.abs(pred_def - gt_def),
        "valid_mask": valid_mask,
        "gt_ebbi_mean": g_ebbi_mean,
        "pred_ebbi_mean": p_ebbi_mean,
        "gt_ndvi_mean": g_ndvi_mean,
        "pred_ndvi_mean": p_ndvi_mean,
        "gt_ndwi_mean": g_ndwi_mean,
        "pred_ndwi_mean": p_ndwi_mean,
    }
    return metrics, arrays