### Memory-safe sliding-window inference and ecological deficit evaluation metrics.

from inference.metrics import (
    CLEAR_SKY_SEASON_INDICES,
    compute_2d_array_metrics,
    compute_ecological_deficit_metrics,
    load_processed_targets,
)
from inference.sliding_window import (
    compute_tile_origins,
    run_sliding_window,
    split_stitched_predictions,
)

__all__ = [
    "CLEAR_SKY_SEASON_INDICES",
    "compute_2d_array_metrics",
    "compute_ecological_deficit_metrics",
    "compute_tile_origins",
    "load_processed_targets",
    "run_sliding_window",
    "split_stitched_predictions",
]