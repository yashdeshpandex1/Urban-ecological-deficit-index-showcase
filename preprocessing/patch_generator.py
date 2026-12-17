### RAM-safe windowed HDF5 float16 patch generator for single-year and temporal stacks.

import argparse
import os
import random
from contextlib import ExitStack

import h5py
import numpy as np
import rasterio
from rasterio.windows import Window

from preprocessing.raster_schema import (
    DEFAULT_PATCH_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    RAW_BAND_COUNT,
    SEASONS,
    TARGET_INDICES,
    build_raw_tif_path,
    build_target_tif_path,
)

DEFAULT_PATCH_SIZE = 256
DEFAULT_OVERLAP = 256
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42


def build_folder_tag(baseline_years: list[int], target_year: int) -> str:
    """
    Builds the canonical patch directory tag expected by downstream training:
      - 1 baseline year  -> '{baseline}_to_{target}' (e.g., '2021_to_2022')
      - >1 baseline year -> 'temporal_{target}'      (e.g., 'temporal_2024')
    """
    if not baseline_years:
        raise ValueError("baseline_years must contain at least one year.")
    if len(baseline_years) == 1:
        return f"{baseline_years[0]}_to_{target_year}"
    return f"temporal_{target_year}"


def compute_val_indices(total_patches: int, val_ratio: float, seed: int) -> set[int]:
    """
    Deterministically selects validation patch indices using an isolated RNG so
    each city's spatial split is independent of processing order.
    """
    if total_patches < 0:
        raise ValueError(f"total_patches must be non-negative, got {total_patches}.")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}.")

    val_count = int(total_patches * val_ratio)
    if val_count == 0:
        return set()

    rng = random.Random(seed)
    return set(rng.sample(range(total_patches), val_count))


def create_h5_datasets(
    h5_file: h5py.File,
    num_patches: int,
    patch_size: int,
    channels: int,
    num_seasons: int = len(SEASONS),
    num_indices: int = len(TARGET_INDICES),
    use_lzf: bool = False,
) -> dict[str, h5py.Dataset]:
    """
    Creates contiguous float16 HDF5 datasets with single-patch chunking to eliminate
    read amplification during random DataLoader access:
      - X: (N, channels, patch_size, patch_size)
      - Y: (N, 3, 4, patch_size, patch_size) -> [EBBI, NDVI, NDWI] x [Summer..Winter]
    """
    x_chunks = (1, channels, patch_size, patch_size) if num_patches > 0 else None
    y_chunks = (1, num_indices, num_seasons, patch_size, patch_size) if num_patches > 0 else None
    compression_alg = "lzf" if (use_lzf and num_patches > 0) else None

    return {
        "X": h5_file.create_dataset(
            "X",
            shape=(num_patches, channels, patch_size, patch_size),
            dtype="float16",
            chunks=x_chunks,
            compression=compression_alg,
        ),
        "Y": h5_file.create_dataset(
            "Y",
            shape=(num_patches, num_indices, num_seasons, patch_size, patch_size),
            dtype="float16",
            chunks=y_chunks,
            compression=compression_alg,
        ),
    }


def _validate_raster_alignment(
    src_x_list: list[rasterio.DatasetReader],
    src_y_dict: dict[str, dict[str, rasterio.DatasetReader]],
    patch_size: int,
) -> tuple[int, int]:
    """Verifies band counts, shared (height, width), and minimum spatial dimensions."""
    ref_height, ref_width = src_x_list[0].height, src_x_list[0].width

    for src_x in src_x_list:
        if src_x.count != RAW_BAND_COUNT:
            raise ValueError(
                f"Expected {RAW_BAND_COUNT} bands in {src_x.name}, found {src_x.count}."
            )
        if (src_x.height, src_x.width) != (ref_height, ref_width):
            raise ValueError(
                f"Spatial dimension mismatch in {src_x.name}: "
                f"expected {(ref_height, ref_width)}, got {(src_x.height, src_x.width)}."
            )

    for index_name, season_map in src_y_dict.items():
        for season_name, src_y in season_map.items():
            if src_y.count != 1:
                raise ValueError(
                    f"Expected 1 band in target {index_name}/{season_name} ({src_y.name}), "
                    f"found {src_y.count}."
                )
            if (src_y.height, src_y.width) != (ref_height, ref_width):
                raise ValueError(
                    f"Spatial dimension mismatch in target {src_y.name}: "
                    f"expected {(ref_height, ref_width)}, got {(src_y.height, src_y.width)}."
                )

    if ref_height < patch_size or ref_width < patch_size:
        raise ValueError(
            f"Raster dimensions {(ref_height, ref_width)} are smaller than "
            f"patch_size={patch_size}."
        )

    return ref_height, ref_width


def process_city_patches(
    city: str,
    baseline_years: list[int],
    target_year: int,
    split: str = "train",
    raw_dir: str = DEFAULT_RAW_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    output_dir: str = DEFAULT_PATCH_DIR,
    patch_size: int = DEFAULT_PATCH_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    use_lzf: bool = False,
) -> dict:
    """
    Streams windowed patches for a single city from multi-year 35-band raw rasters
    and 12 seasonal target rasters into atomic float16 HDF5 files.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got '{split}'.")
    if patch_size <= 0 or overlap <= 0:
        raise ValueError(
            f"patch_size and overlap (stride) must be positive, got {patch_size}, {overlap}."
        )

    folder_tag = build_folder_tag(baseline_years, target_year)
    total_channels = len(baseline_years) * RAW_BAND_COUNT

    x_paths = [
        build_raw_tif_path(city=city, year=year, split=split, raw_dir=raw_dir)
        for year in baseline_years
    ]
    for path in x_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing baseline file: {path}")

    y_paths: dict[str, dict[str, str]] = {idx: {} for idx in TARGET_INDICES}
    for index_name in TARGET_INDICES:
        for season in SEASONS:
            path = build_target_tif_path(
                city=city,
                year=target_year,
                index_name=index_name,
                season=season,
                split=split,
                processed_dir=processed_dir,
            )
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing target file: {path}")
            y_paths[index_name][season] = path

    print(f"\nProcessing {folder_tag} for {city} ({split.upper()})")

    tmp_to_final: list[tuple[str, str]] = []
    outputs: dict[str, str] = {}

    try:
        with ExitStack() as stack:
            src_x_list = [stack.enter_context(rasterio.open(p)) for p in x_paths]
            src_y_dict: dict[str, dict[str, rasterio.DatasetReader]] = {
                idx: {
                    season: stack.enter_context(rasterio.open(y_paths[idx][season]))
                    for season in SEASONS
                }
                for idx in TARGET_INDICES
            }

            height, width = _validate_raster_alignment(src_x_list, src_y_dict, patch_size)
            row_steps = (height - patch_size) // overlap + 1
            col_steps = (width - patch_size) // overlap + 1
            total_patches = row_steps * col_steps

            if split == "train":
                val_indices = compute_val_indices(total_patches, val_ratio, seed)
                val_count = len(val_indices)
                train_count = total_patches - val_count
                test_count = 0

                dir_train = os.path.join(output_dir, f"train_{folder_tag}")
                dir_val = os.path.join(output_dir, f"val_{folder_tag}")
                os.makedirs(dir_train, exist_ok=True)
                os.makedirs(dir_val, exist_ok=True)

                train_final = os.path.join(dir_train, f"{city}.h5")
                val_final = os.path.join(dir_val, f"{city}.h5")
                train_tmp = f"{train_final}.tmp"
                val_tmp = f"{val_final}.tmp"
                tmp_to_final = [(train_tmp, train_final), (val_tmp, val_final)]
                outputs = {"train": train_final, "val": val_final}

                h5_train = stack.enter_context(h5py.File(train_tmp, "w"))
                h5_val = stack.enter_context(h5py.File(val_tmp, "w"))
                dsets_train = create_h5_datasets(
                    h5_train, train_count, patch_size, total_channels, use_lzf=use_lzf
                )
                dsets_val = create_h5_datasets(
                    h5_val, val_count, patch_size, total_channels, use_lzf=use_lzf
                )
            else:
                val_indices = set()
                train_count = 0
                val_count = 0
                test_count = total_patches

                dir_test = os.path.join(output_dir, f"test_{folder_tag}")
                os.makedirs(dir_test, exist_ok=True)

                test_final = os.path.join(dir_test, f"{city}.h5")
                test_tmp = f"{test_final}.tmp"
                tmp_to_final = [(test_tmp, test_final)]
                outputs = {"test": test_final}

                h5_test = stack.enter_context(h5py.File(test_tmp, "w"))
                dsets_test = create_h5_datasets(
                    h5_test, test_count, patch_size, total_channels, use_lzf=use_lzf
                )

            print(
                f"Streaming {total_patches} patches ({total_channels} channels) "
                "as float16 (pre-stacked X & Y) to HDF5..."
            )

            t_idx = 0
            v_idx = 0
            test_idx = 0
            patch_count = 0

            for r in range(row_steps):
                for c in range(col_steps):
                    window = Window(c * overlap, r * overlap, patch_size, patch_size)

                    # Note: -9999.0 NoData rounds to -10000.0 in float16 and is restored
                    # via (<= -9000.0 -> -9999.0) inside the PyTorch Dataset loader.
                    x_stacked = np.concatenate(
                        [src.read(window=window) for src in src_x_list],
                        axis=0,
                    ).astype(np.float16)

                    y_by_index = [
                        np.concatenate(
                            [src_y_dict[idx][season].read(window=window) for season in SEASONS],
                            axis=0,
                        )
                        for idx in TARGET_INDICES
                    ]
                    y_stacked = np.stack(y_by_index, axis=0).astype(np.float16)

                    if split == "train":
                        if patch_count in val_indices:
                            dsets_val["X"][v_idx] = x_stacked
                            dsets_val["Y"][v_idx] = y_stacked
                            v_idx += 1
                        else:
                            dsets_train["X"][t_idx] = x_stacked
                            dsets_train["Y"][t_idx] = y_stacked
                            t_idx += 1
                    else:
                        dsets_test["X"][test_idx] = x_stacked
                        dsets_test["Y"][test_idx] = y_stacked
                        test_idx += 1

                    patch_count += 1

        for tmp_path, final_path in tmp_to_final:
            os.replace(tmp_path, final_path)

    except Exception:
        for tmp_path, _ in tmp_to_final:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        raise

    if split == "train":
        print(f"Closed {city}.h5: {train_count} Train patches | {val_count} Val patches.")
    else:
        print(f"Closed {city}.h5: {test_count} Test patches.")

    return {
        "city": city,
        "split": split,
        "folder_tag": folder_tag,
        "channels": total_channels,
        "total_patches": total_patches,
        "train_patches": train_count,
        "val_patches": val_count,
        "test_patches": test_count,
        "outputs": outputs,
    }


def generate_temporal_patches(
    cities: list[str],
    baseline_years: list[int],
    target_year: int,
    split: str = "train",
    raw_dir: str = DEFAULT_RAW_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    output_dir: str = DEFAULT_PATCH_DIR,
    patch_size: int = DEFAULT_PATCH_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    use_lzf: bool = False,
) -> list[dict]:
    """Generates RAM-safe float16 HDF5 patch databases for a list of cities."""
    return [
        process_city_patches(
            city=city,
            baseline_years=baseline_years,
            target_year=target_year,
            split=split,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            output_dir=output_dir,
            patch_size=patch_size,
            overlap=overlap,
            val_ratio=val_ratio,
            seed=seed,
            use_lzf=use_lzf,
        )
        for city in cities
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for HDF5 temporal patch generation."""
    parser = argparse.ArgumentParser(
        description="Generate RAM-safe float16 pre-stacked PyTorch HDF5 patch databases."
    )
    parser.add_argument("-c", "--cities", nargs="+", default=["Nagpur"])
    parser.add_argument("--baseline_years", nargs="+", type=int, default=[2021, 2022, 2023])
    parser.add_argument("--target_year", type=int, default=2024)
    parser.add_argument("--patch_size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--val_ratio", type=float, default=DEFAULT_VAL_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--raw_dir", type=str, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed_dir", type=str, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_PATCH_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    """CLI entrypoint for HDF5 patch generation."""
    args = parse_args(argv)
    return generate_temporal_patches(
        cities=args.cities,
        baseline_years=args.baseline_years,
        target_year=args.target_year,
        split=args.split,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        overlap=args.overlap,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_lzf=args.compress,
    )


if __name__ == "__main__":
    main()