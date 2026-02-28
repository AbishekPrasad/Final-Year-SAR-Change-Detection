# ====================== CONFIG ======================
GEE_PROJECT_ID = "my-first-project-482818"
CSV_PATH = "nyc_area_points.csv"
OUTPUT_ROOT = "raw_data"

EXPORT_SIZE = 256
SCALE = 1
CRS = "EPSG:4326"

YEAR_1 = 2019
YEAR_2 = 2022
# ===================================================

import os
import time
import ee
import requests
import pandas as pd


# ---------------------------------------------------
def initialize_gee():
    ee.Initialize(project=GEE_PROJECT_ID)
    print("GEE Initialized")


# ---------------------------------------------------
# ROI
# ---------------------------------------------------
def make_roi(lat, lon):

    half_deg = (EXPORT_SIZE * SCALE) / 2 / 111320.0

    return ee.Geometry.Rectangle([
        lon - half_deg,
        lat - half_deg,
        lon + half_deg,
        lat + half_deg
    ])


# ---------------------------------------------------
# NAIP RGB IMAGE
# ---------------------------------------------------
def get_naip(region, year):

    start = f"{year}-01-01"
    end   = f"{year}-12-31"

    col = (ee.ImageCollection("USDA/NAIP/DOQQ")
           .filterBounds(region)
           .filterDate(start, end))

    if col.size().getInfo() == 0:
        return None

    return col.mosaic().clip(region).divide(255)


# ---------------------------------------------------
# ⭐ EXACT FILTERED MASK (FROM YOUR SCRIPT)
# ---------------------------------------------------
def compute_filtered_mask(img1, img2):

    # ---- Bright ----
    def brightMask(img):
        return img.select(['R','G','B']).reduce(ee.Reducer.mean()).gt(0.25)

    bright = brightMask(img1).And(brightMask(img2))

    # ---- Vegetation ----
    def vegetationMask(img):
        green = img.select('G')
        rb = img.select(['R','B']).reduce(ee.Reducer.mean())
        return green.divide(rb).gt(1.25)

    nonVeg = vegetationMask(img1).Not().And(vegetationMask(img2).Not())

    # ---- Shadow ----
    def detectShadows(img):
        brightness = img.select(['R','G','B']).reduce(ee.Reducer.mean())
        hasN = img.bandNames().contains('N')

        return ee.Image(
            ee.Algorithms.If(
                hasN,
                brightness.multiply(img.select('N')).lt(0.04),
                brightness.lt(0.15)
            )
        )

    sh1 = detectShadows(img1)
    sh2 = detectShadows(img2)

    shadowChange = sh1.neq(sh2)
    currentShadow = sh1.Or(sh2)

    builtMask = bright.And(nonVeg).And(currentShadow.Not())

    # ---- Edges ----
    def edges(img):

        r = img.select('R')
        g = img.select('G')

        edgeR = ee.Algorithms.CannyEdgeDetector(r, 0.5, 1)
        edgeG = ee.Algorithms.CannyEdgeDetector(g, 0.5, 1)

        gradR = r.focal_max(1).subtract(r.focal_min(1)).gt(0.1)
        gradG = g.focal_max(1).subtract(g.focal_min(1)).gt(0.1)

        return edgeR.Or(edgeG).Or(gradR).Or(gradG)

    e1 = edges(img1)
    e2 = edges(img2)

    construction = e2.And(e1.Not())
    demolition   = e1.And(e2.Not())

    # ---- Final masks ----
    constructionMask = construction \
        .updateMask(builtMask) \
        .updateMask(shadowChange.Not())

    demolitionMask = demolition \
        .updateMask(builtMask) \
        .updateMask(shadowChange.Not())

    # Remove small objects
    constructionMask = constructionMask.updateMask(
        constructionMask.connectedPixelCount(100, True).gte(100)
    )

    demolitionMask = demolitionMask.updateMask(
        demolitionMask.connectedPixelCount(100, True).gte(100)
    )

    # 🎨 COLOR MASK
    red   = demolitionMask.multiply(255)
    green = constructionMask.multiply(255)
    blue  = ee.Image.constant(0)

    return ee.Image.cat([red, green, blue]).toByte()


# ---------------------------------------------------
# DOWNLOAD
# ---------------------------------------------------
def download(img, region, path):

    url = img.getDownloadURL({
        "scale": SCALE,
        "crs": CRS,
        "region": region,
        "filePerBand": False,
        "format": "GEO_TIFF"
    })

    r = requests.get(url, stream=True)

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
def main():

    initialize_gee()

    df = pd.read_csv(CSV_PATH)

    for _, row in df.iterrows():

        lat = row["latitude"]
        lon = row["longitude"]

        loc_id = f"{lat:.4f}_{lon:.4f}"
        loc_dir = os.path.join(OUTPUT_ROOT, loc_id)

        region = make_roi(lat, lon)

        print("Processing:", loc_id)

        img1 = get_naip(region, YEAR_1)
        img2 = get_naip(region, YEAR_2)

        if img1 is None or img2 is None:
            print("Missing data — skipped")
            continue

        mask = compute_filtered_mask(img1, img2)

        os.makedirs(loc_dir, exist_ok=True)

        download(img1.select(['R','G','B']), region,
                 f"{loc_dir}/t1_RGB.tif")

        download(img2.select(['R','G','B']), region,
                 f"{loc_dir}/t2_RGB.tif")

        download(mask, region,
                 f"{loc_dir}/mask_color_RGB.tif")

        print("Saved")

        time.sleep(1)


if __name__ == "__main__":
    main()