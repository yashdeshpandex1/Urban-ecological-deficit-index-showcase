### Multi-sensor 35-band seasonal satellite composite builder and GEE exporter.

import ee

from data_collection.cloud_masking import apply_cloud_mask, get_s2_cloud_collection
from data_collection.gee_setup import get_utm_epsg

EXPECTED_S2_BANDS = ["B2", "B3", "B4", "B5", "B8", "B11"]
LANDSAT_COLLECTION = "LANDSAT/LC08/C02/T1_L2"
S1_COLLECTION = "COPERNICUS/S1_GRD"
SRTM_IMAGE = "USGS/SRTMGL1_003"

LANDSAT_CLOUD_COVER_MAX = 30
LANDSAT_THERMAL_SCALE = 0.00341802
LANDSAT_THERMAL_OFFSET = 149.0

NODATA_VALUE = -9999.0
TOTAL_BANDS = 35
EXPORT_FOLDER = "GEE_Data_Seasonal"
EXPORT_SCALE = 10
EXPORT_MAX_PIXELS = 1e10


def get_season_date_ranges(year: int) -> dict[str, tuple[str, str]]:
    """
    Returns ordered (start_date, end_date) ISO bounds for the 4 seasonal composites.
    Band stacking order must remain Summer -> Monsoon -> PostMonsoon -> Winter.
    """
    return {
        "Summer": (f"{year}-03-01", f"{year}-06-01"),
        "Monsoon": (f"{year}-06-01", f"{year}-10-01"),
        "PostMonsoon": (f"{year}-10-01", f"{year}-12-01"),
        "Winter": (f"{year - 1}-12-01", f"{year}-03-01"),
    }


def build_season_image(
    geom_bbox: ee.Geometry,
    season_name: str,
    start_date: str,
    end_date: str,
) -> tuple[ee.Image, int]:
    """
    Builds a 7-band seasonal image combining Sentinel-2 optical composites (6 bands)
    and Landsat 8 Thermal Infrared (1 band, Kelvin) for urban heat tracking.
    """
    # 1. Optical Bands (Sentinel-2)
    s2_joined = get_s2_cloud_collection(geom_bbox, start_date, end_date)
    img_count = s2_joined.size().getInfo()
    print(f"{season_name}: {img_count} images in composite.")

    s2_new_names = [f"{b}_{season_name}" for b in EXPECTED_S2_BANDS]

    if img_count == 0:
        print(f"Warning: no optical images found for {season_name}. Padding S2 with nodata.")
        s2_img = (
            ee.Image.constant([NODATA_VALUE] * len(EXPECTED_S2_BANDS))
            .rename(s2_new_names)
            .clip(geom_bbox)
        )
    else:
        s2_img = (
            s2_joined.map(apply_cloud_mask)
            .select(EXPECTED_S2_BANDS)
            .median()
            .unmask(NODATA_VALUE)
            .rename(s2_new_names)
        )

    # 2. Thermal Band (Landsat 8 Collection 2 Level-2)
    landsat_col = (
        ee.ImageCollection(LANDSAT_COLLECTION)
        .filterBounds(geom_bbox)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUD_COVER", LANDSAT_CLOUD_COVER_MAX))
    )

    thermal_band_name = f"ST_B10_Thermal_{season_name}"
    lst_count = landsat_col.size().getInfo()

    if lst_count > 0:
        def scale_landsat_thermal(img: ee.Image) -> ee.Image:
            return (
                img.select(["ST_B10"])
                .multiply(LANDSAT_THERMAL_SCALE)
                .add(LANDSAT_THERMAL_OFFSET)
                .rename([thermal_band_name])
            )

        thermal_img = (
            landsat_col.map(scale_landsat_thermal)
            .median()
            .clip(geom_bbox)
            .unmask(NODATA_VALUE)
        )
    else:
        print(f"Warning: no thermal images found for {season_name}. Padding LST with nodata.")
        thermal_img = ee.Image.constant(NODATA_VALUE).rename([thermal_band_name]).clip(geom_bbox)

    return ee.Image.cat([s2_img, thermal_img]), img_count


def _build_sar_window(
    s1_filtered: ee.ImageCollection,
    start_date: str,
    end_date: str,
    band_names: list[str],
    geom_bbox: ee.Geometry,
    season_label: str,
) -> ee.Image:
    """Builds a 2-band VV/VH median composite for one SAR window, falling back to nodata if empty."""
    window_col = s1_filtered.filterDate(start_date, end_date)
    count = window_col.size().getInfo()

    if count == 0:
        print(f"Warning: no Sentinel-1 SAR images found for {season_label}. Padding SAR with nodata.")
        return ee.Image.constant([NODATA_VALUE, NODATA_VALUE]).rename(band_names).clip(geom_bbox)

    return (
        window_col.select(["VV", "VH"])
        .median()
        .multiply(100)
        .rename(band_names)
        .clip(geom_bbox)
        .unmask(NODATA_VALUE)
    )


def build_sar_bands(
    geom_bbox: ee.Geometry,
    seasons: dict[str, tuple[str, str]],
) -> ee.Image:
    """
    Builds a 4-band Sentinel-1 SAR stack (Summer + Monsoon VV/VH) using a single
    consistent orbit pass selected across the combined Summer-Monsoon window.
    """
    s1_base_col = (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(geom_bbox)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    s1_orbit_col = s1_base_col.filterDate(seasons["Summer"][0], seasons["Monsoon"][1])
    asc_count = s1_orbit_col.filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")).size().getInfo()
    desc_count = s1_orbit_col.filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING")).size().getInfo()
    chosen_pass = "ASCENDING" if asc_count >= desc_count else "DESCENDING"
    print(f"Sentinel-1: Using {chosen_pass} ({max(asc_count, desc_count)} summer+monsoon images).")

    s1_filtered = s1_base_col.filter(ee.Filter.eq("orbitProperties_pass", chosen_pass))

    s1_summer = _build_sar_window(
        s1_filtered,
        seasons["Summer"][0],
        seasons["Summer"][1],
        ["VV_Summer_SAR", "VH_Summer_SAR"],
        geom_bbox,
        "Summer",
    )
    s1_monsoon = _build_sar_window(
        s1_filtered,
        seasons["Monsoon"][0],
        seasons["Monsoon"][1],
        ["VV_Monsoon_SAR", "VH_Monsoon_SAR"],
        geom_bbox,
        "Monsoon",
    )

    return ee.Image.cat([s1_summer, s1_monsoon])


def build_terrain_bands(geom_bbox: ee.Geometry) -> ee.Image:
    """Extracts 3-band SRTM topography (Elevation, Slope, Aspect)."""
    print("Fetching SRTM Terrain data...")
    dem = ee.Image(SRTM_IMAGE).select("elevation")
    return (
        ee.Terrain.products(dem)
        .select(["elevation", "slope", "aspect"])
        .clip(geom_bbox)
        .unmask(NODATA_VALUE)
        .rename(["Elevation", "Slope", "Aspect"])
    )


def get_yearly_seasonal_data(
    config: dict,
    year: int,
    dry_run: bool = False,
) -> dict:
    """
    Generates a 35-band multi-sensor composite (28 Optical/Thermal + 4 SAR + 3 Terrain)
    and optionally starts a Google Drive export task.
    """
    geom_bbox = ee.Geometry.BBox(*config["bbox"])
    seasons = get_season_date_ranges(year)

    seasonal_images = []
    season_counts = {}

    for season_name, (start_date, end_date) in seasons.items():
        img, count = build_season_image(geom_bbox, season_name, start_date, end_date)
        seasonal_images.append(img)
        season_counts[season_name] = count

    seasonal_images.append(build_sar_bands(geom_bbox, seasons))
    seasonal_images.append(build_terrain_bands(geom_bbox))

    time_stacked_image = ee.Image.cat(seasonal_images).clip(geom_bbox).toInt16()
    export_crs = get_utm_epsg(config["bbox"])

    if dry_run:
        print(f"Would export {TOTAL_BANDS} bands in {export_crs}.")
        return {
            "year": year,
            "bands": TOTAL_BANDS,
            "crs": export_crs,
            "task_id": None,
            "season_counts": season_counts,
        }

    filename = f"{config['city_name']}_S2_Seasonal_{year}_{TOTAL_BANDS}Bands"
    task = ee.batch.Export.image.toDrive(
        image=time_stacked_image,
        description=filename,
        folder=EXPORT_FOLDER,
        region=geom_bbox,
        scale=EXPORT_SCALE,
        crs=export_crs,
        maxPixels=EXPORT_MAX_PIXELS,
    )
    task.start()

    print(f"Task started: Exporting {filename}.tif to Google Drive (Task ID: {task.id})")
    return {
        "year": year,
        "bands": TOTAL_BANDS,
        "crs": export_crs,
        "task_id": task.id,
        "season_counts": season_counts,
    }