### Computes seasonal EBBI, NDVI, NDWI, and Urban Ecological Deficit rasters from 35-band composites.

import argparse
import os

import numpy as np
import rasterio

from preprocessing.raster_schema import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    NODATA_THRESHOLD,
    NODATA_VALUE,
    RAW_BAND_COUNT,
    SEASONAL_BAND_MAPPINGS,
    build_raw_tif_path,
    build_target_tif_path,
)

WATER_THRESHOLD = 0.1
VALID_OPTICAL_MIN = -1000.0
VALID_TIR_MIN_KELVIN = 150.0
S2_REFLECTANCE_SCALE = 10000.0
KELVIN_ZERO_C = 273.15
THERMAL_RANGE_C = 70.0
EPS = 1e-8


def calculate_matrices(
    green: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    tir: np.ndarray,
    water_threshold: float = WATER_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculates normalized difference indices (NDVI, NDWI) and physically scaled
    Enhanced Built-Up and Bareness Index (EBBI) from GEE Int16 bands.

    Invalid/missing optical pixels (<= -1000) are flagged with NODATA_VALUE (-9999.0).
    When Landsat thermal (TIR) is missing (<= 150 K), SWIR reflectance is used as a
    fallback so valid optical pixels are retained. Water pixels (NDWI > water_threshold)
    are zeroed in NDVI and EBBI while NDWI is preserved intact.
    """
    green_f = np.asarray(green, dtype=np.float32)
    red_f = np.asarray(red, dtype=np.float32)
    nir_f = np.asarray(nir, dtype=np.float32)
    swir_f = np.asarray(swir, dtype=np.float32)
    tir_f = np.asarray(tir, dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        valid_optical = (
            (green_f > VALID_OPTICAL_MIN)
            & (red_f > VALID_OPTICAL_MIN)
            & (nir_f > VALID_OPTICAL_MIN)
            & (swir_f > VALID_OPTICAL_MIN)
        )
        valid_tir = tir_f > VALID_TIR_MIN_KELVIN

        # 1. NDVI and NDWI (10,000 reflectance scale cancels in linear ratio)
        ndvi = np.where(valid_optical, (nir_f - red_f) / (nir_f + red_f + EPS), NODATA_VALUE)
        ndwi = np.where(valid_optical, (green_f - nir_f) / (green_f + nir_f + EPS), NODATA_VALUE)

        # 2. Scale S2 optical bands to Surface Reflectance [0, 1]
        swir_sr = np.clip(swir_f / S2_REFLECTANCE_SCALE, 0.0, 1.0)
        nir_sr = np.clip(nir_f / S2_REFLECTANCE_SCALE, 0.0, 1.0)

        # Normalize Landsat thermal Kelvin (~273K..343K -> [0.01, 1.0]); fallback to SWIR if missing
        tir_norm = np.where(
            valid_tir,
            np.clip((tir_f - KELVIN_ZERO_C) / THERMAL_RANGE_C, 0.01, 1.0),
            swir_sr,
        )

        # 3. Physically balanced EBBI in [-1.0, 1.0]
        ebbi_raw = (swir_sr - nir_sr) / np.sqrt(swir_sr + tir_norm + EPS)
        ebbi = np.where(valid_optical, np.clip(ebbi_raw, -1.0, 1.0), NODATA_VALUE)

        # Clean residual NaNs/Infs
        np.nan_to_num(ndvi, nan=NODATA_VALUE, posinf=NODATA_VALUE, neginf=NODATA_VALUE, copy=False)
        np.nan_to_num(ndwi, nan=NODATA_VALUE, posinf=NODATA_VALUE, neginf=NODATA_VALUE, copy=False)
        np.nan_to_num(ebbi, nan=NODATA_VALUE, posinf=NODATA_VALUE, neginf=NODATA_VALUE, copy=False)

        valid_ndvi = ndvi != NODATA_VALUE
        np.clip(ndvi, -1.0, 1.0, out=ndvi, where=valid_ndvi)

        valid_ndwi = ndwi != NODATA_VALUE
        np.clip(ndwi, -1.0, 1.0, out=ndwi, where=valid_ndwi)

        # 4. Mask water pixels in NDVI and EBBI while keeping NDWI intact
        valid_ebbi = ebbi != NODATA_VALUE
        water_mask = (ndwi > water_threshold) & valid_ndvi & valid_ebbi
        ndvi[water_mask] = 0.0
        ebbi[water_mask] = 0.0

    return ebbi.astype(np.float32), ndvi.astype(np.float32), ndwi.astype(np.float32)


def calculate_ecological_deficit(
    ebbi: np.ndarray,
    ndvi: np.ndarray,
    ndwi: np.ndarray,
) -> np.ndarray:
    """
    Computes Urban Ecological Deficit: DEF = clip(EBBI - 0.5 * (NDVI + NDWI), -1, 1),
    propagating NODATA_VALUE wherever any component is missing.
    """
    ebbi_f = np.asarray(ebbi, dtype=np.float32)
    ndvi_f = np.asarray(ndvi, dtype=np.float32)
    ndwi_f = np.asarray(ndwi, dtype=np.float32)

    valid = (
        (ebbi_f > NODATA_THRESHOLD)
        & (ndvi_f > NODATA_THRESHOLD)
        & (ndwi_f > NODATA_THRESHOLD)
        & ~np.isnan(ebbi_f)
        & ~np.isnan(ndvi_f)
        & ~np.isnan(ndwi_f)
    )
    deficit = np.clip(ebbi_f - 0.5 * (ndvi_f + ndwi_f), -1.0, 1.0)
    return np.where(valid, deficit, NODATA_VALUE).astype(np.float32)


def summarize_index_matrix(matrix: np.ndarray) -> dict[str, float | int | None]:
    """Computes valid-pixel summary statistics for a single target index raster."""
    total_pixels = int(matrix.size)
    valid = matrix[(matrix > NODATA_THRESHOLD) & ~np.isnan(matrix)]
    valid_pixels = int(valid.size)

    if valid_pixels == 0:
        return {
            "valid_pixels": 0,
            "total_pixels": total_pixels,
            "valid_ratio": 0.0,
            "min": None,
            "max": None,
            "mean": None,
        }

    return {
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
        "valid_ratio": valid_pixels / total_pixels,
        "min": float(valid.min()),
        "max": float(valid.max()),
        "mean": float(valid.mean()),
    }


def _write_single_band_geotiff(
    matrix: np.ndarray,
    output_path: str,
    profile: dict,
) -> None:
    """Atomically writes a 2D float32 array as a single-band GeoTIFF."""
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    write_profile = profile.copy()
    write_profile.update(
        driver="GTiff",
        count=1,
        dtype=rasterio.float32,
        nodata=NODATA_VALUE,
    )

    temp_path = f"{output_path}.tmp"
    try:
        with rasterio.open(temp_path, "w", **write_profile) as dst:
            dst.write(matrix.astype(np.float32), 1)
        os.replace(temp_path, output_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def process_city_targets(
    city: str,
    year: int,
    split: str = "train",
    raw_dir: str = DEFAULT_RAW_DIR,
    processed_dir: str = DEFAULT_PROCESSED_DIR,
    water_threshold: float = WATER_THRESHOLD,
) -> dict[str, dict[str, str]]:
    """
    Opens a city's raw 35-band composite GeoTIFF once, computes EBBI, NDVI, and NDWI
    for all four seasons, and atomically writes all 12 single-band target GeoTIFFs.
    """
    input_tif = build_raw_tif_path(city=city, year=year, split=split, raw_dir=raw_dir)
    if not os.path.exists(input_tif):
        raise FileNotFoundError(f"Could not find raw 35-band GeoTIFF at: {input_tif}")

    print(f"Opening {city} ({year}, {split}) 35-band file once for all seasons: {input_tif}")
    saved_paths: dict[str, dict[str, str]] = {}

    with rasterio.open(input_tif) as src:
        if src.count < RAW_BAND_COUNT:
            raise ValueError(
                f"Expected at least {RAW_BAND_COUNT} bands in {input_tif}, found {src.count}."
            )

        base_profile = src.profile.copy()

        for season_name, band_indices in SEASONAL_BAND_MAPPINGS.items():
            print(f"\n -- Processing Target Layer for {city} ({year}) | {season_name} --")

            green = src.read(band_indices["green"]).astype(np.float32)
            red = src.read(band_indices["red"]).astype(np.float32)
            nir = src.read(band_indices["nir"]).astype(np.float32)
            swir = src.read(band_indices["swir"]).astype(np.float32)
            tir = src.read(band_indices["tir"]).astype(np.float32)

            ebbi_matrix, ndvi_matrix, ndwi_matrix = calculate_matrices(
                green=green,
                red=red,
                nir=nir,
                swir=swir,
                tir=tir,
                water_threshold=water_threshold,
            )

            season_outputs = {
                "EBBI": build_target_tif_path(city, year, "EBBI", season_name, split, processed_dir),
                "NDVI": build_target_tif_path(city, year, "NDVI", season_name, split, processed_dir),
                "NDWI": build_target_tif_path(city, year, "NDWI", season_name, split, processed_dir),
            }

            matrices = {"EBBI": ebbi_matrix, "NDVI": ndvi_matrix, "NDWI": ndwi_matrix}
            for index_name, matrix in matrices.items():
                _write_single_band_geotiff(matrix, season_outputs[index_name], base_profile)
                stats = summarize_index_matrix(matrix)
                if stats["valid_pixels"] > 0:
                    print(
                        f" {index_name} | Min: {stats['min']:.2f} | Max: {stats['max']:.2f} "
                        f"| Valid: {stats['valid_ratio'] * 100:.1f}%"
                    )
                else:
                    print(f" {index_name} | ALL PIXELS MISSING ({NODATA_VALUE})")

            saved_paths[season_name] = season_outputs

    return saved_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for generating seasonal ecological target GeoTIFFs."""
    parser = argparse.ArgumentParser(
        description="Generate seasonal EBBI, NDVI, and NDWI target GeoTIFFs from 35-band rasters."
    )
    parser.add_argument("-c", "--cities", nargs="+", default=["Nagpur"])
    parser.add_argument("-y", "--years", nargs="+", type=int, required=True)
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--raw_dir", type=str, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed_dir", type=str, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--water_threshold", type=float, default=WATER_THRESHOLD)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    """CLI entrypoint for batch seasonal target generation."""
    args = parse_args(argv)
    results = []

    for city in args.cities:
        for year in args.years:
            outputs = process_city_targets(
                city=city,
                year=year,
                split=args.split,
                raw_dir=args.raw_dir,
                processed_dir=args.processed_dir,
                water_threshold=args.water_threshold,
            )
            results.append({"city": city, "year": year, "split": args.split, "outputs": outputs})

    return results


if __name__ == "__main__":
    main()