import ee
import math
import pandas as pd
import time

# ================= CONFIG =================
GEE_PROJECT_ID = "my-first-project-482818"
NUM_POINTS = 100
MIN_DISTANCE_KM = 0.3
OUTPUT_FILE = "nyc_area_points.csv"
MAX_BATCH_SIZE = 500
# ==========================================


def init_gee():
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
    except:
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT_ID)


# ---------------------------------------------------
# TARGET REGION AROUND COORDINATE
# ---------------------------------------------------
def get_target_area():
    lon = -73.9958
    lat = 40.7278

    point = ee.Geometry.Point([lon, lat])

    radius_meters = 5000   # 5 km radius

    return point.buffer(radius_meters)


# ---------------------------------------------------
# CHECK NAIP AVAILABILITY
# ---------------------------------------------------
def has_naip(lat, lon):

    point = ee.Geometry.Point([lon, lat])

    col = (
        ee.ImageCollection("USDA/NAIP/DOQQ")
        .filterBounds(point)
        .limit(1)
    )

    return col.size().getInfo() > 0


# ---------------------------------------------------
# DISTANCE
# ---------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )

    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------
# FETCH BATCH
# ---------------------------------------------------
def fetch_batch(region, batch_size, seed):
    fc = ee.FeatureCollection.randomPoints(
        region=region,
        points=batch_size,
        seed=seed,
        maxError=100
    )
    return fc.getInfo()["features"]


# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
def main():
    start = time.time()

    init_gee()

    print("[INFO] Preparing target area...")
    region = get_target_area()

    selected = []
    seed = 1
    batch_counter = 0

    print("[INFO] Collecting NAIP-valid points...\n")

    while len(selected) < NUM_POINTS:

        batch_counter += 1
        batch_size = min(MAX_BATCH_SIZE, NUM_POINTS * 2)

        print(f"[BATCH {batch_counter}] Fetching {batch_size} candidates...")

        features = fetch_batch(region, batch_size, seed)
        seed += 1

        for f in features:
            lon, lat = f["geometry"]["coordinates"]

            # --- NAIP availability check ---
            if not has_naip(lat, lon):
                continue

            # --- Distance check ---
            valid = True
            for slat, slon in selected:
                if haversine(lat, lon, slat, slon) < MIN_DISTANCE_KM:
                    valid = False
                    break

            if valid:
                selected.append((lat, lon))

                # ⭐ Progress print
                progress = (len(selected) / NUM_POINTS) * 100
                elapsed = time.time() - start

                print(
                    f"[PROGRESS] {len(selected)}/{NUM_POINTS} "
                    f"({progress:.1f}%)  |  "
                    f"Lat: {lat:.5f}, Lon: {lon:.5f}  |  "
                    f"Time: {elapsed:.1f}s"
                )

            if len(selected) >= NUM_POINTS:
                break

        # Optional safety stop
        if batch_counter > 50:
            print("[WARNING] Too many batches — stopping early.")
            break

    print("\n[INFO] Saving CSV...")

    df = pd.DataFrame(selected, columns=["latitude", "longitude"])
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"[SUCCESS] Saved → {OUTPUT_FILE}")
    print(f"[DONE] Total time: {round(time.time() - start, 2)} sec")


if __name__ == "__main__":
    main()