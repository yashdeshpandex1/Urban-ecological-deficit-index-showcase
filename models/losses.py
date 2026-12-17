### Multi-task ecological deficit loss functions (MSE, Huber, SSIM, Spatial Gradient, Seasonal).

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    """Creates a 2D Gaussian kernel replicated across channels."""
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd integer, got {window_size}.")
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}.")

    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    gauss = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    gauss = gauss / gauss.sum()
    _1d_window = gauss.unsqueeze(1)
    _2d_window = _1d_window.mm(_1d_window.t()).float().unsqueeze(0).unsqueeze(0)
    return _2d_window.expand(channels, 1, window_size, window_size).contiguous()


def _combine_multitask_terms(
    loss_ebbi: torch.Tensor,
    loss_ndvi: torch.Tensor,
    loss_ndwi: torch.Tensor,
    loss_def: torch.Tensor,
) -> torch.Tensor:
    """Variance-balanced weighting: 4x EBBI, 1x NDVI, 1x NDWI, 2x direct DEF."""
    return (4.0 * loss_ebbi + loss_ndvi + loss_ndwi + 2.0 * loss_def) / 8.0


class EcologicalMultiTaskLoss(nn.Module):
    """
    Wraps a standard scalar pixel loss (e.g., MSELoss or HuberLoss) with unified
    mask-safe multi-task supervision over EBBI, NDVI, NDWI, and Ecological Deficit.
    """

    def __init__(self, base_loss: nn.Module) -> None:
        super().__init__()
        self.base_loss = base_loss

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.base_loss(pred, target)

    def compute_multitask(
        self,
        pred_ebbi: torch.Tensor,
        target_ebbi: torch.Tensor,
        pred_ndvi: torch.Tensor,
        target_ndvi: torch.Tensor,
        pred_ndwi: torch.Tensor,
        target_ndwi: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not valid_mask.any():
            return (pred_ebbi.sum() + pred_ndvi.sum() + pred_ndwi.sum()) * 0.0

        pe_v, te_v = pred_ebbi[valid_mask], target_ebbi[valid_mask]
        pv_v, tv_v = pred_ndvi[valid_mask], target_ndvi[valid_mask]
        pw_v, tw_v = pred_ndwi[valid_mask], target_ndwi[valid_mask]

        loss_ebbi = self.base_loss(pe_v, te_v)
        loss_ndvi = self.base_loss(pv_v, tv_v)
        loss_ndwi = self.base_loss(pw_v, tw_v)

        pred_def = pe_v - 0.5 * (pv_v + pw_v)
        targ_def = te_v - 0.5 * (tv_v + tw_v)
        loss_def = self.base_loss(pred_def, targ_def)

        return _combine_multitask_terms(loss_ebbi, loss_ndvi, loss_ndwi, loss_def)


class MSESSIMLoss(nn.Module):
    """
    Combined MSE and Structural Similarity Index (SSIM) Loss returning a 4D spatial map:
        loss_map = alpha * MSE_map + (1 - alpha) * (1 - SSIM_map)
    """

    def __init__(
        self,
        alpha: float = 0.84,
        window_size: int = 11,
        in_channels: int = 4,
        data_range: float = 2.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")

        self.alpha = alpha
        self.data_range = data_range
        self.window_size = window_size
        self.channels = in_channels

        # Stability constants calibrated for ecological index range [-1.0, 1.0] (L = 2.0)
        self.C1 = (0.01 * data_range) ** 2
        self.C2 = (0.03 * data_range) ** 2

        window = create_gaussian_window(window_size, sigma=1.5, channels=in_channels)
        self.register_buffer("window", window)

    def _get_window(self, channel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if channel == self.window.shape[0]:
            return self.window.to(device=device, dtype=dtype)
        return create_gaussian_window(self.window_size, sigma=1.5, channels=channel).to(
            device=device, dtype=dtype
        )

    def ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channel = pred.size(1)
        window = self._get_window(channel, pred.device, pred.dtype)
        pad = self.window_size // 2

        mu1 = F.conv2d(pred, window, padding=pad, groups=channel)
        mu2 = F.conv2d(target, window, padding=pad, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.relu(F.conv2d(pred * pred, window, padding=pad, groups=channel) - mu1_sq)
        sigma2_sq = F.relu(F.conv2d(target * target, window, padding=pad, groups=channel) - mu2_sq)
        sigma12 = F.conv2d(pred * target, window, padding=pad, groups=channel) - mu1_mu2

        return ((2.0 * mu1_mu2 + self.C1) * (2.0 * sigma12 + self.C2)) / (
            (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse_map = F.mse_loss(pred, target, reduction="none")
        ssim_loss_map = 1.0 - self.ssim(pred, target)
        return self.alpha * mse_map + (1.0 - self.alpha) * ssim_loss_map

    def compute_multitask(
        self,
        pred_ebbi: torch.Tensor,
        target_ebbi: torch.Tensor,
        pred_ndvi: torch.Tensor,
        target_ndvi: torch.Tensor,
        pred_ndwi: torch.Tensor,
        target_ndwi: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not valid_mask.any():
            return (pred_ebbi.sum() + pred_ndvi.sum() + pred_ndwi.sum()) * 0.0

        te_safe = torch.where(valid_mask, target_ebbi, pred_ebbi.detach())
        tv_safe = torch.where(valid_mask, target_ndvi, pred_ndvi.detach())
        tw_safe = torch.where(valid_mask, target_ndwi, pred_ndwi.detach())

        loss_ebbi = self.forward(pred_ebbi, te_safe)[valid_mask].mean()
        loss_ndvi = self.forward(pred_ndvi, tv_safe)[valid_mask].mean()
        loss_ndwi = self.forward(pred_ndwi, tw_safe)[valid_mask].mean()

        pred_def = pred_ebbi - 0.5 * (pred_ndvi + pred_ndwi)
        targ_def = te_safe - 0.5 * (tv_safe + tw_safe)
        loss_def = self.forward(pred_def, targ_def)[valid_mask].mean()

        return _combine_multitask_terms(loss_ebbi, loss_ndvi, loss_ndwi, loss_def)


class MSESpatialGradientLoss(nn.Module):
    """
    Combines pixel-wise MSE with a mask-safe 1st-order spatial finite-difference
    gradient loss (dx, dy) to sharpen 10m urban boundaries in EBBI and DEF.
    """

    def __init__(self, grad_weight: float = 0.10) -> None:
        super().__init__()
        if grad_weight < 0.0:
            raise ValueError(f"grad_weight must be non-negative, got {grad_weight}.")
        self.grad_weight = grad_weight
        self.mse = nn.MSELoss()

    @staticmethod
    def masked_gradient_l1(
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_dx = valid_mask[:, :, :, 1:] & valid_mask[:, :, :, :-1]
        if mask_dx.any():
            dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
            dx_targ = target[:, :, :, 1:] - target[:, :, :, :-1]
            loss_dx = torch.abs(dx_pred[mask_dx] - dx_targ[mask_dx]).mean()
        else:
            loss_dx = pred.sum() * 0.0

        mask_dy = valid_mask[:, :, 1:, :] & valid_mask[:, :, :-1, :]
        if mask_dy.any():
            dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            dy_targ = target[:, :, 1:, :] - target[:, :, :-1, :]
            loss_dy = torch.abs(dy_pred[mask_dy] - dy_targ[mask_dy]).mean()
        else:
            loss_dy = pred.sum() * 0.0

        return 0.5 * (loss_dx + loss_dy)

    def compute_multitask(
        self,
        pred_ebbi: torch.Tensor,
        target_ebbi: torch.Tensor,
        pred_ndvi: torch.Tensor,
        target_ndvi: torch.Tensor,
        pred_ndwi: torch.Tensor,
        target_ndwi: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not valid_mask.any():
            return (pred_ebbi.sum() + pred_ndvi.sum() + pred_ndwi.sum()) * 0.0

        loss_ebbi = self.mse(pred_ebbi[valid_mask], target_ebbi[valid_mask])
        loss_ndvi = self.mse(pred_ndvi[valid_mask], target_ndvi[valid_mask])
        loss_ndwi = self.mse(pred_ndwi[valid_mask], target_ndwi[valid_mask])

        pred_def = pred_ebbi - 0.5 * (pred_ndvi + pred_ndwi)
        targ_def = target_ebbi - 0.5 * (target_ndvi + target_ndwi)
        loss_def = self.mse(pred_def[valid_mask], targ_def[valid_mask])

        if self.grad_weight > 0.0:
            grad_ebbi = self.masked_gradient_l1(pred_ebbi, target_ebbi, valid_mask)
            grad_def = self.masked_gradient_l1(pred_def, targ_def, valid_mask)
            loss_ebbi = loss_ebbi + self.grad_weight * grad_ebbi
            loss_def = loss_def + (0.5 * self.grad_weight) * grad_def

        return _combine_multitask_terms(loss_ebbi, loss_ndvi, loss_ndwi, loss_def)


class SeasonallyWeightedLoss(nn.Module):
    """
    Down-weights cloud-prone Monsoon (channel 1) while up-weighting Clear-Sky seasons
    (Summer=0, PostMonsoon=2, Winter=3). Supports pure MSE (grad_weight=0.0) and
    Spatial Gradient MSE (grad_weight > 0.0).
    """

    def __init__(
        self,
        season_weights: tuple[float, float, float, float] = (1.15, 0.55, 1.15, 1.15),
        grad_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if len(season_weights) != 4:
            raise ValueError(f"Expected 4 seasonal weights, got {len(season_weights)}.")
        if grad_weight < 0.0:
            raise ValueError(f"grad_weight must be non-negative, got {grad_weight}.")

        self.register_buffer(
            "season_weights",
            torch.tensor(season_weights, dtype=torch.float32).view(1, 4, 1, 1),
        )
        self.grad_weight = grad_weight

    def _weighted_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        w = self.season_weights.to(dtype=pred.dtype, device=pred.device)
        sq_err = ((pred - target) ** 2) * w
        return sq_err[valid_mask].mean()

    def _weighted_spatial_grad(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        w = self.season_weights.to(dtype=pred.dtype, device=pred.device)

        mask_dx = valid_mask[:, :, :, 1:] & valid_mask[:, :, :, :-1]
        mask_dy = valid_mask[:, :, 1:, :] & valid_mask[:, :, :-1, :]

        dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_targ = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_targ = target[:, :, 1:, :] - target[:, :, :-1, :]

        loss_dx = (
            (torch.abs(dx_pred - dx_targ) * w)[mask_dx].mean()
            if mask_dx.any()
            else pred.sum() * 0.0
        )
        loss_dy = (
            (torch.abs(dy_pred - dy_targ) * w)[mask_dy].mean()
            if mask_dy.any()
            else pred.sum() * 0.0
        )
        return 0.5 * (loss_dx + loss_dy)

    def compute_multitask(
        self,
        pred_ebbi: torch.Tensor,
        target_ebbi: torch.Tensor,
        pred_ndvi: torch.Tensor,
        target_ndvi: torch.Tensor,
        pred_ndwi: torch.Tensor,
        target_ndwi: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not valid_mask.any():
            return (pred_ebbi.sum() + pred_ndvi.sum() + pred_ndwi.sum()) * 0.0

        loss_ebbi = self._weighted_mse(pred_ebbi, target_ebbi, valid_mask)
        loss_ndvi = self._weighted_mse(pred_ndvi, target_ndvi, valid_mask)
        loss_ndwi = self._weighted_mse(pred_ndwi, target_ndwi, valid_mask)

        pred_def = pred_ebbi - 0.5 * (pred_ndvi + pred_ndwi)
        targ_def = target_ebbi - 0.5 * (target_ndvi + target_ndwi)
        loss_def = self._weighted_mse(pred_def, targ_def, valid_mask)

        if self.grad_weight > 0.0:
            grad_ebbi = self._weighted_spatial_grad(pred_ebbi, target_ebbi, valid_mask)
            grad_def = self._weighted_spatial_grad(pred_def, targ_def, valid_mask)
            loss_ebbi = loss_ebbi + self.grad_weight * grad_ebbi
            loss_def = loss_def + (0.5 * self.grad_weight) * grad_def

        return _combine_multitask_terms(loss_ebbi, loss_ndvi, loss_ndwi, loss_def)


SUPPORTED_LOSSES = (
    "mse",
    "huber",
    "mse_grad",
    "structural_mse",
    "seasonal_mse",
    "seasonal_mse_grad",
)


def build_loss(
    loss_type: str = "mse",
    huber_delta: float = 0.12,
    pretrain: bool = False,
) -> nn.Module:
    """Factory returning the configured supervised multi-task or MAE reconstruction loss."""
    if pretrain:
        return nn.MSELoss()

    normalized = loss_type.lower()
    if normalized == "mse":
        return EcologicalMultiTaskLoss(nn.MSELoss())
    if normalized == "huber":
        return EcologicalMultiTaskLoss(nn.HuberLoss(delta=huber_delta))
    if normalized == "mse_grad":
        return MSESpatialGradientLoss(grad_weight=0.10)
    if normalized == "structural_mse":
        return MSESSIMLoss(alpha=0.84, in_channels=4, data_range=2.0)
    if normalized == "seasonal_mse":
        return SeasonallyWeightedLoss(season_weights=(1.15, 0.55, 1.15, 1.15), grad_weight=0.0)
    if normalized == "seasonal_mse_grad":
        return SeasonallyWeightedLoss(season_weights=(1.15, 0.55, 1.15, 1.15), grad_weight=0.10)

    raise ValueError(
        f"Unsupported loss_type '{loss_type}'. Choose from: {', '.join(SUPPORTED_LOSSES)}."
    )