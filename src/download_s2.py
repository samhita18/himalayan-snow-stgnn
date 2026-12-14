"""Download Sentinel-2 L2A observations of the Gangotri glacier area (MGRS tile 44RLV), 2019-2026.

For every scene we read only what is needed, windowed to the study area at 20 m:
  B03 (green), B11 (short-wave infrared), SCL (ESA scene classification: clouds, shadows, snow ...)
and save a compact per-pixel class map:
  0 = no data / cloud / cloud shadow / saturated   (unusable)
  1 = valid, not snow/ice
  2 = valid, snow/ice   (NDSI = (B03 - B11) / (B03 + B11) > 0.4, the standard Sentinel-2 snow threshold)
Source: Microsoft Planetary Computer STAC (free, no account). Safe to re-run (skips finished scenes).
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "scenes"
AOI = (79.03, 30.72, 79.25, 30.97)          # lon/lat bounding box around Gangotri glacier
TILE = "44RLV"
NDSI_SNOW = 0.4
BAD_SCL = {0, 1, 3, 8, 9, 10}                 # no data, saturated, cloud shadow, cloud med/high prob, cirrus


def search():
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = cat.search(collections=["sentinel-2-l2a"], bbox=AOI, datetime="2019-01-01/2026-11-30",
                       query={"eo:cloud_cover": {"lt": 70}, "s2:mgrs_tile": {"eq": TILE}}).item_collection()
    return sorted(items, key=lambda i: i.datetime)


def read(href, bounds_utm, shape=None):
    with rasterio.open(href) as r:
        w = from_bounds(*bounds_utm, transform=r.transform).round_offsets().round_lengths()
        if shape is None:
            return r.read(1, window=w), r
        return r.read(1, window=w, out_shape=shape, resampling=Resampling.average), r


def process(item):
    out = OUT / f"{item.id}.npz"
    if out.exists():
        return "skip"
    item = pc.sign(item)
    for attempt in range(4):
        try:
            with rasterio.open(item.assets["SCL"].href) as r:
                b = transform_bounds("EPSG:4326", r.crs, *AOI)
            scl, _ = read(item.assets["SCL"].href, b)
            b11, _ = read(item.assets["B11"].href, b, scl.shape)
            b03, _ = read(item.assets["B03"].href, b, scl.shape)       # 10 m averaged onto the 20 m grid
            break
        except Exception as e:                                          # transient network errors
            if attempt == 3:
                return f"fail {type(e).__name__}"
            time.sleep(5 * (attempt + 1))
    g, s = b03.astype(np.float32), b11.astype(np.float32)
    ndsi = np.where(g + s > 0, (g - s) / np.maximum(g + s, 1), 0)
    cls = np.where(np.isin(scl, list(BAD_SCL)) | (g == 0), 0, np.where(ndsi > NDSI_SNOW, 2, 1)).astype(np.uint8)
    np.savez_compressed(out, cls=cls)
    return {"id": item.id, "datetime": item.datetime.isoformat(), "cloud_cover": item.properties["eo:cloud_cover"],
            "valid_frac": float((cls > 0).mean()), "snow_frac_of_valid": float((cls == 2).sum() / max(1, (cls > 0).sum())),
            "shape": list(cls.shape)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = search()
    print(f"{len(items)} scenes on tile {TILE}", flush=True)
    meta_path = ROOT / "data" / "scenes_meta.jsonl"
    with ThreadPoolExecutor(max_workers=6) as ex, open(meta_path, "a") as f:
        for n, res in enumerate(ex.map(process, items), 1):
            if isinstance(res, dict):
                f.write(json.dumps(res) + "\n"); f.flush()
            elif res != "skip":
                print(res, flush=True)
            if n % 50 == 0:
                print(f"{n}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
