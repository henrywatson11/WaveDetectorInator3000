"""Download cloud-free Sentinel-2 RGB images of surf spots from Google Earth Engine.

Replaces the Code Editor + Export-to-Drive workflow in GEE_DataExtraction_Example:
images are downloaded straight to disk, one PNG per date, and cloud cover is
measured only in a box around the spot instead of over the whole 100 km scene.

Usage:
    ~/.venvs/gee/bin/python gee_download.py                 # all spots in spots.json
    ~/.venvs/gee/bin/python gee_download.py --spot biarritz # just one
    ~/.venvs/gee/bin/python gee_download.py --list-only     # count matches, no download

Output (per spot):
    data/<spot>/<spot>_<YYYY-MM-DD>.png
    data/<spot>/index.csv   date, UTC time, local cloud %, file, wave_height_ft (blank, for labeling)
"""

import argparse
import csv
import json
import os
import sys
import io
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import requests

PROJECT = "ee-henryuwatson"
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
# Scene Classification (SCL) classes treated as "not usable":
# 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium prob,
# 9 cloud high prob, 10 thin cirrus.
BAD_SCL = [0, 1, 3, 8, 9, 10]
VIS = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000}  # same stretch as the old JS


def box(lon, lat, half_m):
    return ee.Geometry.Point(lon, lat).buffer(half_m).bounds()


def find_images(spot, start, end, max_cloud_pct):
    """Return [{id, date, time, cloud_pct}] best image per date, sorted by date."""
    img_region = box(spot["lon"], spot["lat"], spot.get("half_size_m", 1500))
    # Measure clouds over a slightly bigger area than the crop, so a cloud
    # just outside the frame still counts, and the white strip of breaking
    # waves (which SCL sometimes calls "cloud") is a small share of the area.
    cloud_region = box(spot["lon"], spot["lat"], spot.get("cloud_check_m", 3000))

    def add_cloud(img):
        bad = img.select("SCL").remap(BAD_SCL, [1] * len(BAD_SCL), 0)
        # unmask(1): pixels missing entirely (edge of swath) count as bad too
        frac = bad.unmask(1).reduceRegion(
            ee.Reducer.mean(), cloud_region, scale=20, maxPixels=1e7
        ).get("remapped")
        return img.set("local_cloud", ee.Number(frac).multiply(100))

    col = (
        ee.ImageCollection(COLLECTION)
        .filterBounds(img_region)
        .filterDate(start, end)
        # cheap pre-filter on whole-scene cloud so we don't analyse hopeless scenes
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 80))
        .map(add_cloud)
        .filter(ee.Filter.lte("local_cloud", max_cloud_pct))
    )
    info = col.reduceColumns(
        ee.Reducer.toList(3), ["system:index", "system:time_start", "local_cloud"]
    ).get("list").getInfo()

    best = {}
    for idx, t, cloud in info:
        ts = time.gmtime(t / 1000)
        date = time.strftime("%Y-%m-%d", ts)
        # the same pass can appear in two overlapping tiles: keep the clearest
        if date not in best or cloud < best[date]["cloud_pct"]:
            best[date] = {
                "id": f"{COLLECTION}/{idx}",
                "date": date,
                "time": time.strftime("%H:%M", ts),
                "cloud_pct": round(cloud, 2),
            }
    return [best[d] for d in sorted(best)], img_region


class BlankImage(Exception):
    pass


def download(img_id, region, path, scale=10):
    img = ee.Image(img_id).visualize(**VIS)
    url = img.getThumbURL({"region": region, "scale": scale, "format": "png"})
    for attempt in range(3):
        r = requests.get(url, timeout=120)
        if r.ok and r.headers.get("content-type", "").startswith("image/"):
            # A near-uniform frame (e.g. all white from a bad scene that SCL
            # called clear) compresses to ~1 KB; a real coastline is 100+ KB.
            if len(r.content) < 10_000:
                raise BlankImage(f"blank image ({len(r.content)} bytes)")
            with open(path, "wb") as f:
                f.write(r.content)
            return
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed ({r.status_code}): {r.text[:200]}")


def download_nir(img_id, region, path, scale=10):
    """Raw near-infrared band (B8, 10 m) as 16-bit surface reflectance x 10000.

    Water is near-black in NIR and land/foam bright, so swell lines and sun
    glint show far more contrast than in the 8-bit RGB PNGs.
    """
    url = ee.Image(img_id).select("B8").getDownloadURL(
        {"region": region, "scale": scale, "format": "NPY"})
    for attempt in range(3):
        r = requests.get(url, timeout=180)
        if r.ok:
            a = np.load(io.BytesIO(r.content))["B8"]
            np.savez_compressed(path, nir=np.clip(a, 0, 65535).astype(np.uint16))
            return
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"NIR download failed ({r.status_code}): {r.text[:200]}")


def download_nir_for_index(spot, out_dir, workers):
    """Fetch NIR over the larger cloud-checked box for every image already in index.csv."""
    index_path = os.path.join(out_dir, spot["name"], "index.csv")
    if not os.path.exists(index_path):
        print(f"{spot['name']}: no index.csv, run without --nir first")
        return
    with open(index_path) as f:
        rows = list(csv.DictReader(f))
    region = box(spot["lon"], spot["lat"], spot.get("cloud_check_m", 3000))

    def one(r):
        path = os.path.join(out_dir, spot["name"], r["file"].replace(".png", "_nir.npz"))
        if os.path.exists(path):
            return True
        try:
            download_nir(r["image_id"], region, path)
            return True
        except Exception as e:
            print(f"  {r['date']} NIR FAILED: {e}", flush=True)
            return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(pool.map(one, rows))
    print(f"{spot['name']}: NIR {sum(ok)}/{len(rows)} images", flush=True)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spots", default=os.path.join(here, "spots.json"))
    ap.add_argument("--spot", help="only this spot name from spots.json")
    ap.add_argument("--start", default="2017-04-01", help="S2 surface reflectance starts ~2017")
    ap.add_argument("--end", default=time.strftime("%Y-%m-%d"))
    ap.add_argument("--max-cloud", type=float, default=5.0, help="max %% bad pixels around the spot")
    ap.add_argument("--out", default=os.path.join(here, "data"))
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads")
    ap.add_argument("--nir", action="store_true",
                    help="download raw near-infrared (6 km box) for images already in each index.csv")
    args = ap.parse_args()

    ee.Initialize(project=PROJECT)
    with open(args.spots) as f:
        spots = json.load(f)
    if args.spot:
        spots = [s for s in spots if s["name"] == args.spot]
        if not spots:
            sys.exit(f"no spot named {args.spot!r} in {args.spots}")

    if args.nir:
        for spot in spots:
            download_nir_for_index(spot, args.out, args.workers)
        return

    for spot in spots:
        name = spot["name"]
        images, region = find_images(spot, args.start, args.end, args.max_cloud)
        print(f"{name}: {len(images)} clear dates ({args.start} to {args.end}, <= {args.max_cloud}% cloud)")
        if args.list_only:
            continue

        out_dir = os.path.join(args.out, name)
        os.makedirs(out_dir, exist_ok=True)
        index_path = os.path.join(out_dir, "index.csv")
        # keep labels and any extra columns (e.g. from label_waves.py) already in the index
        old = {}
        if os.path.exists(index_path):
            with open(index_path) as f:
                old = {r["date"]: r for r in csv.DictReader(f)}

        def fetch_one(i, im):
            """Download if missing; return True if the image is on disk afterwards."""
            path = os.path.join(out_dir, f"{name}_{im['date']}.png")
            if os.path.exists(path):
                return True
            try:
                download(im["id"], region, path)
            except BlankImage as e:
                print(f"  [{i}/{len(images)}] {im['date']} skipped: {e}", flush=True)
                return False
            except Exception as e:
                print(f"  [{i}/{len(images)}] {im['date']} FAILED: {e}", flush=True)
                return False
            print(f"  [{i}/{len(images)}] {name}_{im['date']}.png  cloud {im['cloud_pct']}%", flush=True)
            return True

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            ok = list(pool.map(fetch_one, range(1, len(images) + 1), images))

        rows = []
        for im, present in zip(images, ok):
            if not present:
                continue
            fname = f"{name}_{im['date']}.png"
            row = {"wave_height_ft": ""}
            row.update(old.get(im["date"], {}))
            row.update({
                "date": im["date"], "time_utc": im["time"], "cloud_pct": im["cloud_pct"],
                "file": fname, "image_id": im["id"],
            })
            rows.append(row)

        base = ["date", "time_utc", "cloud_pct", "file", "image_id", "wave_height_ft"]
        extra = [k for r in rows for k in r if k not in base]
        fields = base + list(dict.fromkeys(extra))
        with open(index_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
