### Sentinel-2 s2cloudless probability and solar-azimuth shadow masking.

import ee


def get_s2_cloud_collection(
    geom_bbox: ee.Geometry,
    start_date: str,
    end_date: str,
) -> ee.ImageCollection:
    """
    Fetches Sentinel-2 SR imagery joined with the s2cloudless probability dataset.

    Args:
        geom_bbox (ee.Geometry): Target bounding box geometry.
        start_date (str): Inclusive ISO start date (e.g., '2026-01-01').
        end_date (str): Exclusive ISO end date (e.g., '2027-01-01').

    Returns:
        ee.ImageCollection: Sentinel-2 SR collection with joined 's2cloudless' property.
    """
    s2_sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geom_bbox)
        .filterDate(start_date, end_date)
    )

    s2_clouds = (
        ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
        .filterBounds(geom_bbox)
        .filterDate(start_date, end_date)
    )

    return ee.ImageCollection(
        ee.Join.saveFirst("s2cloudless").apply(
            primary=s2_sr, secondary=s2_clouds, condition=ee.Filter.equals(
                    leftField="system:index", rightField="system:index"
                )
        )
    )


def apply_cloud_mask(img: ee.Image) -> ee.Image:
    """
    Applies s2cloudless probability masking (>40%) and dark-pixel cloud-shadow projection.

    Args:
        img (ee.Image): Sentinel-2 image with joined 's2cloudless' property.

    Returns:
        ee.Image: Cloud- and shadow-masked Sentinel-2 image.
    """
    # Cloud mask (probability > 40%)
    cld_prb = ee.Image(img.get("s2cloudless")).select("probability")
    is_cloud = cld_prb.gt(40)

    # Exclude water pixels (SCL == 6) before flagging dark NIR pixels (< 15% reflectance)
    not_water = img.select("SCL").neq(6)
    dark_pixels = img.select("B8").lt(0.15 * 10000).multiply(not_water)

    # Project a 1.5 km search zone (15 pixels at 100m scale) along the solar azimuth
    shadow_azimuth = ee.Number(90).subtract(ee.Number(img.get("MEAN_SOLAR_AZIMUTH_ANGLE")))
    cld_proj = (
        is_cloud.directionalDistanceTransform(shadow_azimuth, 15)
        .reproject(crs=img.select(0).projection(), scale=100)
        .select("distance")
        .mask()
    )

    shadows = cld_proj.multiply(dark_pixels)
    is_cld_shdw = is_cloud.add(shadows).gt(0)
    is_clear = is_cld_shdw.Not()

    return img.updateMask(is_clear)