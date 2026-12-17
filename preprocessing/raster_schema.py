### Shared geospatial raster schema, 35-band seasonal mappings, and canonical path builders.

import os

DEFAULT_RAW_DIR = os.path.join("data", "raw")
DEFAULT_PROCESSED_DIR = os.path.join("data", "processed")
DEFAULT_PATCH_DIR = os.path.join("data", "patches")

# Canonical ordering across rasters, HDF5 patches, and model outputs
SEASONS = ("Summer", "Monsoon", "PostMonsoon", "Winter")
TARGET_INDICES = ("EBBI", "NDVI", "NDWI")

RAW_BAND_COUNT = 35
NODATA_VALUE = -9999.0
NODATA_THRESHOLD = -9000.0

# 1-based GDAL/rasterio band indices per season (7 bands/season):
# [B2, B3(green), B4(red), B5, B8(nir), B11(swir), ST_B10(tir)]
# Remaining bands: 29-32 Sentinel-1 SAR (VV/VH Summer & Monsoon), 33-35 SRTM (Elev/Slope/Aspect)
SEASONAL_BAND_MAPPINGS: dict[str, dict[str, int]] = {
    "Summer": {"green": 2, "red": 3, "nir": 5, "swir": 6, "tir": 7},
    "Monsoon": {"green": 9, "red": 10, "nir": 12, "swir": 13, "tir": 14},
    "PostMonsoon": {"green": 16, "red": 17, "nir": 19, "swir": 20, "tir": 21},
    "Winter": {"green": 23, "red": 24, "nir": 26, "swir": 27, "tir": 28},
}


def build_raw_tif_path(
    city: str,
    year: int,
    split: str = "train",
    raw_dir: str = DEFAULT_RAW_DIR,
) -> str:
    """Returns canonical path to a raw 35-band seasonal composite GeoTIFF."""
    return os.path.join(
        raw_dir,
        split,
        str(year),
        f"{city}_S2_Seasonal_{year}_{RAW_BAND_COUNT}Bands.tif",
    )


def build_target_tif_path(
    city: str,
    year: int,
    index_name: str,
    season: str,
    split: str = "train",
    processed_dir: str = DEFAULT_PROCESSED_DIR,
) -> str:
    """Returns canonical path to a processed single-band target index GeoTIFF."""
    normalized_index = index_name.upper()
    if normalized_index not in TARGET_INDICES:
        raise ValueError(
            f"Unsupported target index '{index_name}'. Expected one of {TARGET_INDICES}."
        )
    if season not in SEASONS:
        raise ValueError(
            f"Unsupported season '{season}'. Expected one of {SEASONS}."
        )

    return os.path.join(
        processed_dir,
        split,
        str(year),
        f"{city}_{year}_Target_{normalized_index}_{season}.tif",
    )