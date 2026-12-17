### High-level CLI orchestrator for multi-sensor GEE seasonal composite exports.

import argparse

from data_collection.gee_setup import (
    DEFAULT_BBOX_REGISTRY_PATH,
    authenticate_gee,
    get_location_config,
)
from data_collection.satellite import get_yearly_seasonal_data


def run_pipeline(
    city_name: str,
    year: int,
    dry_run: bool = False,
    location_config: dict | None = None,
    registry_path: str | None = DEFAULT_BBOX_REGISTRY_PATH,
) -> dict:
    """
    Resolves (or reuses) a locked city bounding box and exports its 35-band
    Sentinel-2, Landsat-8, Sentinel-1 SAR, and SRTM seasonal composite via GEE.
    """
    print(f"\nStarting Pipeline: {city_name} | YEAR: {year}")

    try:
        config = (
            location_config
            if location_config is not None
            else get_location_config(city_name, registry_path=registry_path)
        )
        resolved_city = config["city_name"]

        satellite_info = get_yearly_seasonal_data(
            config=config,
            year=year,
            dry_run=dry_run,
        )

        return {
            "city": resolved_city,
            "year": year,
            "status": "ok",
            "satellite": satellite_info,
        }
    except Exception as e:
        print(f"Failed for {city_name} ({year}): {e}")
        return {
            "city": city_name,
            "year": year,
            "status": "error",
            "error": str(e),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for the satellite data collection pipeline."""
    parser = argparse.ArgumentParser(description="Urban Ecological Deficit Satellite Pipeline")
    parser.add_argument(
        "-c",
        "--cities",
        nargs="+",
        default=["Nagpur"],
        help="List of cities to process (e.g., Nagpur Delhi 'Buenos Aires')",
    )
    parser.add_argument(
        "-y",
        "--years",
        nargs="+",
        type=int,
        default=[2024],
        help="List of years to process (e.g., 2024 2025)",
    )
    parser.add_argument(
        "--execute",
        dest="dry_run",
        action="store_false",
        help="Disable dry-run mode and launch GEE export tasks",
    )
    parser.set_defaults(dry_run=True)
    parser.add_argument(
        "--bbox_registry",
        type=str,
        default=DEFAULT_BBOX_REGISTRY_PATH,
        help="Path to persistent JSON bounding-box registry (locks coordinates across years)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    """CLI entrypoint: authenticates GEE, locks bboxes once per city, and runs all city/year pairs."""
    args = parse_args(argv)
    authenticate_gee()

    results = []
    for city in args.cities:
        try:
            location_config = get_location_config(city, registry_path=args.bbox_registry)
        except Exception as e:
            print(f"Failed to resolve location for {city}: {e}")
            for year in args.years:
                results.append({"city": city, "year": year, "status": "error", "error": str(e)})
            continue

        resolved_city = location_config["city_name"]
        for year in args.years:
            results.append(
                run_pipeline(
                    city_name=resolved_city,
                    year=year,
                    dry_run=args.dry_run,
                    location_config=location_config,
                    registry_path=args.bbox_registry,
                )
            )

    print("\n=== Summary ===")
    for r in results:
        print(r)

    return results


if __name__ == "__main__":
    main()