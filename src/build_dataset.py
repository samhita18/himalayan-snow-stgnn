"""Turn per-scene snow/ice maps into a monthly spatio-temporal dataset on a 1 km patch grid.

Graph : nodes = 1 km x 1 km patches (50 x 50 pixels at 20 m) covering the Gangotri study area;
        edges = 8-neighbour spatial adjacency.
Signal: for each patch and month, snow/ice cover fraction = snow pixels / cloud-free pixels, pooled
        over all cloud-free Sentinel-2 observations in that month. A patch-month is "observed" only
        if it had at least MIN_VALID_FRAC of a patch's worth of cloud-free pixels that month.
Output: data/dataset.npz with
        Y[t, p]    snow fraction (nan where unobserved), t = month index
        months     'YYYY-MM' labels
        elev[p, 2] patch mean / std elevation (m)
        clim[t, k] NASA POWER monthly climate (T2M, T2M_MAX, PRECTOTCORR, ALLSKY_SFC_SW_DWN, RH2M)
        edges[2,E] spatial adjacency, coords[p, 2] patch row/col
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH = 50                      # pixels per side at 20 m -> 1 km
MIN_VALID_FRAC = 0.25           # >= a quarter of a patch's pixels must be cloud-free in the month
MIN_SCENE_VALID = 0.02          # skip scenes that are essentially all cloud / outside the swath
CLIM_KEYS = ["T2M", "T2M_MAX", "PRECTOTCORR", "ALLSKY_SFC_SW_DWN", "RH2M"]


def main():
    meta = [json.loads(l) for l in open(ROOT / "data" / "scenes_meta.jsonl")]
    meta = {m["id"]: m for m in meta}                       # de-duplicate re-runs
    dem = np.load(ROOT / "data" / "dem_20m.npy")
    H, W = dem.shape
    nr, nc = H // PATCH, W // PATCH
    # keep patches with full DEM coverage (drops the thin strip outside the DEM mosaic)
    dem_p = dem[:nr * PATCH, :nc * PATCH].reshape(nr, PATCH, nc, PATCH)
    ok = (dem_p > 100).mean(axis=(1, 3)) > 0.99
    rows, cols = np.where(ok)
    P = len(rows)
    pid = -np.ones((nr, nc), int)
    pid[rows, cols] = np.arange(P)

    months = sorted({m["datetime"][:7] for m in meta.values()})
    t_of = {m: i for i, m in enumerate(months)}
    valid = np.zeros((len(months), P))
    snow = np.zeros((len(months), P))
    n_scenes = defaultdict(int)
    for sid, m in meta.items():
        if m["valid_frac"] < MIN_SCENE_VALID:
            continue
        cls = np.load(ROOT / "data" / "scenes" / f"{sid}.npz")["cls"][:nr * PATCH, :nc * PATCH]
        c = cls.reshape(nr, PATCH, nc, PATCH)
        v = (c > 0).sum(axis=(1, 3))[rows, cols]
        s = (c == 2).sum(axis=(1, 3))[rows, cols]
        t = t_of[m["datetime"][:7]]
        valid[t] += v
        snow[t] += s
        n_scenes[m["datetime"][:7]] += 1
    Y = np.where(valid >= MIN_VALID_FRAC * PATCH * PATCH, snow / np.maximum(valid, 1), np.nan)

    # full monthly calendar (months with no usable scene stay all-nan)
    cal = [f"{y}-{mo:02d}" for y in range(2019, 2027) for mo in range(1, 13) if f"{y}-{mo:02d}" <= months[-1]]
    Yc = np.full((len(cal), P), np.nan)
    for i, mth in enumerate(cal):
        if mth in t_of:
            Yc[i] = Y[t_of[mth]]

    clim_raw = json.loads((ROOT / "data" / "climate_monthly.json").read_text())
    clim = np.array([[clim_raw[k].get(m.replace("-", ""), np.nan) for k in CLIM_KEYS] for m in cal], float)
    clim[clim <= -999] = np.nan

    edges = []
    for p in range(P):
        r, c = rows[p], cols[p]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and 0 <= r + dr < nr and 0 <= c + dc < nc and pid[r + dr, c + dc] >= 0:
                    edges.append((p, pid[r + dr, c + dc]))
    elev = np.stack([dem_p[rows, :, cols, :].reshape(P, -1).mean(1), dem_p[rows, :, cols, :].reshape(P, -1).std(1)], 1)

    np.savez(ROOT / "data" / "dataset.npz", Y=Yc, months=np.array(cal), elev=elev, clim=clim,
             clim_keys=np.array(CLIM_KEYS), edges=np.array(edges).T, coords=np.stack([rows, cols], 1),
             n_scenes=np.array([n_scenes.get(m, 0) for m in cal]))
    obs = ~np.isnan(Yc)
    print(f"patches {P} ({nr}x{nc} grid), months {len(cal)} ({cal[0]}..{cal[-1]}), edges {len(edges)}")
    print(f"observed patch-months: {obs.mean():.1%}; months with any observation: {(obs.any(1)).sum()}")
    print("observed share by calendar month:",
          {mo: round(float(obs[[i for i, m in enumerate(cal) if m[5:] == f'{mo:02d}']].mean()), 2) for mo in range(1, 13)})


if __name__ == "__main__":
    main()
