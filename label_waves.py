"""Auto-label downloaded images with modelled wave height at the satellite pass time.

Uses the free Open-Meteo marine API (no key needed):
  * Météo-France wave model (~5 km grid)  - from Oct 2021, preferred
  * ERA5-Ocean reanalysis (0.5° grid)     - all years, used before Oct 2021
Values are taken at the hour nearest each image's UTC pass time (~11:00).

Writes these columns into data/<spot>/index.csv:
  hs_m, period_s, direction_deg, wave_source, wave_height_ft, size_class
wave_height_ft is filled only where empty unless --overwrite, so hand labels survive.

Note: hs_m is significant wave height offshore, not breaking face height.
Surfline-style surf size is usually similar for mid-period swell and larger
for long-period (12 s+) swell, so keep period_s as a second feature.

Usage:
    ~/.venvs/gee/bin/python label_waves.py               # all spots in spots.json
    ~/.venvs/gee/bin/python label_waves.py --spot biarritz
"""

import argparse
import csv
import json
import os
import sys
import time

import requests

API = "https://marine-api.open-meteo.com/v1/marine"
MF_START = "2021-10-01"
M_TO_FT = 3.28084
# Same bins as the original notebook (0-2, 2-4, 4-6, 8-10), plus 6-8 which was missing.
BINS = [(2, "0-2"), (4, "2-4"), (6, "4-6"), (8, "6-8"), (float("inf"), "8+")]


def fetch(lat, lon, model, start, end):
    params = {
        "latitude": lat, "longitude": lon, "timezone": "GMT", "models": model,
        "start_date": start, "end_date": end,
        "hourly": "wave_height,wave_period,wave_direction",
    }
    # The free API rate-limits long multi-year requests; back off and retry.
    for wait in (0, 30, 60, 120, 240):
        if wait:
            print(f"  rate limited, waiting {wait}s ...", flush=True)
            time.sleep(wait)
        r = requests.get(API, params=params, timeout=120)
        if r.status_code != 429:
            break
    r.raise_for_status()
    j = r.json()
    h = j["hourly"]
    series = {t: (hs, per, d) for t, hs, per, d in
              zip(h["time"], h["wave_height"], h["wave_period"], h["wave_direction"])}
    return series, (j["latitude"], j["longitude"])


def nearest_hour(date, hhmm):
    hh, mm = map(int, hhmm.split(":"))
    hh = min(hh + (mm >= 30), 23)
    return f"{date}T{hh:02d}:00"


def size_class(ft):
    for upper, name in BINS:
        if ft < upper:
            return name


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spots", default=os.path.join(here, "spots.json"))
    ap.add_argument("--spot")
    ap.add_argument("--data", default=os.path.join(here, "data"))
    ap.add_argument("--overwrite", action="store_true", help="replace existing wave_height_ft values")
    args = ap.parse_args()

    with open(args.spots) as f:
        spots = json.load(f)
    if args.spot:
        spots = [s for s in spots if s["name"] == args.spot]
        if not spots:
            sys.exit(f"no spot named {args.spot!r}")

    for spot in spots:
        index_path = os.path.join(args.data, spot["name"], "index.csv")
        if not os.path.exists(index_path):
            print(f"{spot['name']}: no index.csv, run gee_download.py first")
            continue
        with open(index_path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        # Wave models need an ocean grid cell: use the spot's offshore point
        # if given, else the spot itself (the API snaps to the nearest sea cell
        # for the 5 km model; the 0.5° ERA5 grid needs to be further out).
        w = spot.get("wave_point", {})
        mf_lat, mf_lon = w.get("lat", spot["lat"]), w.get("lon", spot["lon"])
        era_lat, era_lon = w.get("era5_lat", mf_lat), w.get("era5_lon", mf_lon)

        first, last = rows[0]["date"], rows[-1]["date"]
        era, era_cell = fetch(era_lat, era_lon, "era5_ocean", first, last)
        mf, mf_cell = ({}, None)
        if last >= MF_START:
            mf, mf_cell = fetch(mf_lat, mf_lon, "meteofrance_wave", max(first, MF_START), last)

        # ERA5's 0.5° cell is often well offshore of the break (or more exposed
        # than it), so it can read 20-30% high or low. Where both models exist,
        # scale ERA5 to match Météo-France on average so labels from the two
        # periods are consistent within a spot.
        overlap = []
        for r in rows:
            key = nearest_hour(r["date"], r["time_utc"])
            mf_v, era_v = mf.get(key), era.get(key)
            if mf_v and era_v and mf_v[0] is not None and era_v[0] is not None:
                overlap.append((era_v[0], mf_v[0]))
        era_scale = 1.0
        if len(overlap) >= 30:
            era_scale = sum(m for _, m in overlap) / sum(e for e, _ in overlap)

        counts = {}
        for r in rows:
            key = nearest_hour(r["date"], r["time_utc"])
            mf_v, era_v = mf.get(key), era.get(key)
            if mf_v and mf_v[0] is not None:
                (hs, per, d), src = mf_v, "meteofrance"
            elif era_v and era_v[0] is not None:
                (hs, per, d), src = era_v, "era5"
                hs = round(hs * era_scale, 2)
            else:
                hs = per = d = None
                src = "none"

            r["hs_m"] = "" if hs is None else hs
            r["period_s"] = "" if per is None else per
            r["direction_deg"] = "" if d is None else d
            r["wave_source"] = src
            if hs is not None and (args.overwrite or not r.get("wave_height_ft")):
                r["wave_height_ft"] = round(hs * M_TO_FT, 1)
            ft = r.get("wave_height_ft")
            r["size_class"] = size_class(float(ft)) if ft not in ("", None) else ""
            counts[r["size_class"] or "unlabelled"] = counts.get(r["size_class"] or "unlabelled", 0) + 1

        fields = list(rows[0].keys())
        with open(index_path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)

        print(f"{spot['name']}: labelled {len(rows)} images")
        print(f"  ERA5 cell {era_cell}, Météo-France cell {mf_cell}")
        print(f"  sources: " + ", ".join(f"{s}={sum(r['wave_source'] == s for r in rows)}"
                                         for s in ("meteofrance", "era5", "none")))
        print(f"  classes: " + ", ".join(f"{n}ft={counts.get(n, 0)}" for _, n in BINS)
              + (f", unlabelled={counts['unlabelled']}" if "unlabelled" in counts else ""))
        if overlap:
            mean_e = sum(e for e, _ in overlap) / len(overlap)
            mean_m = sum(m for _, m in overlap) / len(overlap)
            print(f"  overlap check ({len(overlap)} dates): ERA5 mean {mean_e:.2f} m vs Météo-France {mean_m:.2f} m"
                  f" -> ERA5 scaled x{era_scale:.2f}")


if __name__ == "__main__":
    main()
