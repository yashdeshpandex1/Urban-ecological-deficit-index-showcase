### Google Earth Engine authentication, deterministic city BBox locking, and UTM resolution.

import copy
import json
import math
import os
import re

import ee
from dotenv import load_dotenv
from geopy.geocoders import Nominatim

DEFAULT_BBOX_REGISTRY_PATH = os.path.join("configs", "bbox_registry.json")
NOMINATIM_USER_AGENT = "ecological_deficit_pipeline"
CITY_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9\-_]+$")


def normalize_city_name(city_name: str) -> tuple[str, str]:
    """
    Normalizes a user-supplied city name into:
      - query_name: space-separated string for Nominatim geocoding (e.g., 'Buenos Aires')
      - city_slug: filename-safe slug for raster exports (e.g., 'Buenos_Aires')
    """
    cleaned = city_name.strip()
    if not cleaned:
        raise ValueError("City name cannot be empty.")

    query_name = re.sub(r"[\s_]+", " ", cleaned)
    city_slug = query_name.replace(" ", "_")

    if not CITY_SLUG_PATTERN.match(city_slug):
        raise ValueError(
            f"City name '{city_name}' produces invalid filename slug '{city_slug}'. "
            "Use only letters, digits, spaces, hyphens, or underscores."
        )

    return query_name, city_slug


def _load_bbox_registry(registry_path: str) -> dict:
    """Loads the persisted city bounding-box registry if it exists."""
    if not os.path.exists(registry_path):
        return {}
    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_bbox_registry(registry_path: str, registry: dict) -> None:
    """Atomically writes the city bounding-box registry to JSON."""
    parent_dir = os.path.dirname(registry_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    temp_path = f"{registry_path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, sort_keys=True)
    os.replace(temp_path, registry_path)


def authenticate_gee() -> None:
    """Initializes Google Earth Engine using GEE_PROJECT_ID from the local .env file."""
    load_dotenv()
    project_id = os.getenv("GEE_PROJECT_ID")

    if not project_id:
        raise ValueError("GEE_PROJECT_ID is missing from the .env file.")
    try:
        ee.Initialize(project=project_id)
        print("GEE successfully initialized.")
    except Exception as e:
        print(f"GEE Initialization failed: {e}")
        print("Run `earthengine authenticate` in your terminal.")
        raise


def get_location_config(
    city_name: str,
    min_span_km: float = 30.0,
    max_span_km: float = 60.0,
    periphery_factor: float = 1.5,
    registry_path: str | None = None,
) -> dict:
    """
    Fetches center coordinates and a square BBox for a city, optionally locking and
    reusing coordinates via a persistent JSON registry to prevent OSM boundary drift
    across multi-year exports.

    Returns:
        dict: {'city_name', 'center_lat', 'center_lon', 'bbox': [min_lon, min_lat, max_lon, max_lat]}
    """
    query_name, city_slug = normalize_city_name(city_name)

    registry = None
    if registry_path is not None:
        registry = _load_bbox_registry(registry_path)
        if city_slug in registry:
            print(f"Loaded locked BBox for {city_slug} from {registry_path}.")
            return copy.deepcopy(registry[city_slug])

    geolocator = Nominatim(user_agent=NOMINATIM_USER_AGENT)
    location = geolocator.geocode(query_name)

    if not location:
        raise ValueError(f"Geocoding failed. Could not find '{city_name}'.")

    osm_bbox = location.raw["boundingbox"]
    min_lat, max_lat, min_lon, max_lon = map(float, osm_bbox)

    center_lat = (max_lat + min_lat) / 2.0
    center_lon = (max_lon + min_lon) / 2.0

    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * math.cos(math.radians(center_lat))

    span_lat_km = (max_lat - min_lat) * km_per_deg_lat
    span_lon_km = (max_lon - min_lon) * km_per_deg_lon

    raw_span_km = max(span_lat_km, span_lon_km)
    target_span_km = raw_span_km * periphery_factor
    span_km = max(min_span_km, min(target_span_km, max_span_km))

    half_span_lat_deg = (span_km / 2.0) / km_per_deg_lat
    half_span_lon_deg = (span_km / 2.0) / km_per_deg_lon

    ee_bbox = [
        center_lon - half_span_lon_deg,
        center_lat - half_span_lat_deg,
        center_lon + half_span_lon_deg,
        center_lat + half_span_lat_deg,
    ]

    print(
        f"Found {city_slug}. BBox covers ~{span_km:.1f}km x {span_km:.1f}km "
        "on the ground, centered on the city."
    )

    config = {
        "city_name": city_slug,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "bbox": ee_bbox,
    }

    if registry_path is not None and registry is not None:
        registry[city_slug] = config
        _save_bbox_registry(registry_path, registry)
        print(f"Locked BBox for {city_slug} in {registry_path}.")

    return copy.deepcopy(config)


def get_utm_epsg(bbox: list[float]) -> str:
    """Computes the native UTM EPSG code (e.g., 'EPSG:32643') for a bounding box."""
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0

    zone = math.floor((center_lon + 180.0) / 6.0) + 1
    hemisphere_code = 32600 if center_lat >= 0 else 32700
    return f"EPSG:{hemisphere_code + zone}"