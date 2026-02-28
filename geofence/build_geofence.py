# ====================== CONFIG ======================
GEE_PROJECT_ID = "my-first-project-482818"

START_YEAR = 2018
END_YEAR = 2022

OUTPUT_FOLDER = "naip_index"
GEOJSON_PATH = "naip_index/naip_urban_zones.geojson"
CSV_PATH = "naip_index/naip_urban_centroids.csv"

# CONUS bounds
MIN_LON, MAX_LON = -125, -67
MIN_LAT, MAX_LAT = 25, 49

TILE_SIZE_DEG = 2
MAX_WORKERS = 6
SLEEP_SEC = 0.7

MAX_LOCATIONS_PER_YEAR = 30

# Night-light threshold (tune this)
URBAN_LIGHT_THRESHOLD = 20
# ====================================================

import os
import time
import ee
import geopandas as gpd
import pandas as pd
import multiprocessing as mp


# ---------------------------------------------------
def notify(msg):
    print(f"[INFO] {msg}")


# ---------------------------------------------------
# WORKER INIT
# ---------------------------------------------------
def worker_initialize_gee():
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
    except:
        ee.Initialize()


# ---------------------------------------------------
# LAND MASK
# ---------------------------------------------------
def get_land_mask():
    water = ee.Image("MODIS/006/MOD44W/2015_01_01").select("water_mask")
    land = water.eq(0)
    return land.selfMask().geometry()


# ---------------------------------------------------
# NIGHT LIGHT DATASET (URBAN FILTER)
# ---------------------------------------------------
def get_urban_mask(year):

    viirs = (
        ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG")
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .select("avg_rad")
        .median()
    )

    # Keep bright areas only
    urban = viirs.gt(URBAN_LIGHT_THRESHOLD)

    return urban.selfMask().geometry()


# ---------------------------------------------------
# CREATE CONUS TILES
# ---------------------------------------------------
def make_naip_tiles():

    tiles = []

    for lon in range(MIN_LON, MAX_LON, TILE_SIZE_DEG):
        for lat in range(MIN_LAT, MAX_LAT, TILE_SIZE_DEG):
            tiles.append(
                ee.Geometry.Rectangle([
                    lon, lat,
                    lon + TILE_SIZE_DEG,
                    lat + TILE_SIZE_DEG
                ])
            )

    notify(f"Created {len(tiles)} tiles.")
    return tiles


# ---------------------------------------------------
# QUERY ONE TILE (URBAN ONLY)
# ---------------------------------------------------
def get_naip_urban_for_tile(args):

    year, tile = args

    worker_initialize_gee()
    time.sleep(SLEEP_SEC)

    land_geom = get_land_mask()
    urban_geom = get_urban_mask(year)

    # Intersection: tile ∩ land ∩ urban
    region = tile.intersection(land_geom, 1).intersection(urban_geom, 1)

    col = (
        ee.ImageCollection("USDA/NAIP/DOQQ")
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filterBounds(region)
        .select(["R"])
    )

    try:
        count = col.size().getInfo()
    except Exception:
        return []

    if count == 0:
        return []

    fc = col.map(lambda img: ee.Feature(img.geometry()).set({
        "date": img.date().format(),
        "system_id": img.get("system:index"),
        "year": year
    }))

    try:
        geojson = fc.getInfo()
        return geojson["features"]
    except:
        return []


# ---------------------------------------------------
# MAIN COLLECTION
# ---------------------------------------------------
def collect_available_zones_parallel():

    notify("Initializing GEE...")
    worker_initialize_gee()

    tiles = make_naip_tiles()
    all_features = []

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for year in range(START_YEAR, END_YEAR + 1):

        notify(f"\n===== YEAR {year} =====")

        tasks = [(year, t) for t in tiles]

        with mp.Pool(processes=MAX_WORKERS) as pool:
            results = pool.map(get_naip_urban_for_tile, tasks)

        year_features = []

        for res in results:
            if res:
                year_features.extend(res)

        # Limit per year
        year_features = year_features[:MAX_LOCATIONS_PER_YEAR]
        all_features.extend(year_features)

        notify(f"Collected {len(year_features)} URBAN locations for {year}")

    if len(all_features) == 0:
        raise ValueError("No urban NAIP zones found.")

    gdf = gpd.GeoDataFrame.from_features({
        "type": "FeatureCollection",
        "features": all_features
    })

    gdf.to_file(GEOJSON_PATH, driver="GeoJSON")
    notify(f"Saved: {GEOJSON_PATH}")

    gdf["centroid_lon"] = gdf.geometry.centroid.x
    gdf["centroid_lat"] = gdf.geometry.centroid.y

    df = gdf[["system_id", "year", "date", "centroid_lat", "centroid_lon"]]
    df.to_csv(CSV_PATH, index=False)

    notify(f"Saved: {CSV_PATH}")
    notify("URBAN NAIP zones indexed successfully.")


# ---------------------------------------------------
if __name__ == "__main__":
    collect_available_zones_parallel()
