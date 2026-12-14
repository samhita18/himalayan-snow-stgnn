"""Climate (NASA POWER monthly, 2019-2026) and elevation (Copernicus GLO-30 DEM) for the study area."""
import json
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.warp import Resampling as WR, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
AOI = (79.03, 30.72, 79.25, 30.97)
PARAMS = "T2M,T2M_MAX,PRECTOTCORR,ALLSKY_SFC_SW_DWN,RH2M"


def climate():
    url = ("https://power.larc.nasa.gov/api/temporal/monthly/point?"
           f"parameters={PARAMS}&community=RE&longitude=79.14&latitude=30.85&start=2019&end=2026&format=JSON")
    j = requests.get(url, timeout=120).json()
    (ROOT / "data" / "climate_monthly.json").write_text(json.dumps(j["properties"]["parameter"], indent=1))
    print("climate:", {k: len(v) for k, v in j["properties"]["parameter"].items()})


def dem(ref_scene):
    """Copernicus DEM reprojected onto the exact 20 m Sentinel-2 grid of the class maps."""
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    items = list(cat.search(collections=["cop-dem-glo-30"], bbox=AOI).items())
    srcs = [rasterio.open(i.assets["data"].href) for i in items]
    mosaic, tr = merge(srcs, bounds=AOI)
    # target grid = the Sentinel-2 window used in download_s2.py
    with rasterio.open(ref_scene) as r:
        b = transform_bounds("EPSG:4326", r.crs, *AOI)
        w = rasterio.windows.from_bounds(*b, transform=r.transform).round_offsets().round_lengths()
        dst_tr, dst_crs = r.window_transform(w), r.crs
        shape = (int(w.height), int(w.width))
    out = np.zeros(shape, np.float32)
    reproject(mosaic[0], out, src_transform=tr, src_crs=srcs[0].crs, dst_transform=dst_tr, dst_crs=dst_crs,
              resampling=WR.bilinear)
    np.save(ROOT / "data" / "dem_20m.npy", out)
    print("dem:", out.shape, "elevation range", out.min(), out.max())


if __name__ == "__main__":
    climate()
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    it = next(cat.search(collections=["sentinel-2-l2a"], bbox=AOI, query={"s2:mgrs_tile": {"eq": "44RLV"}},
                         datetime="2024-10-30/2024-10-31").items())
    dem(it.assets["SCL"].href)
