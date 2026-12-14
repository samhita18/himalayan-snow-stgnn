"""Significance and breakdowns for the test period: bootstrap over test months (block = one month,
since patches within a month are correlated), per-season and per-elevation errors, figures."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import models as M  # noqa: E402

RES = M.RES
ts = M.t_test
Yt = M.Y[ts]
mask = ~np.isnan(Yt)
preds = {
    "Persistence": M.persistence(ts),
    "Climatology": M.climatology(ts),
    "GBM": M.gbm(M.t_train + M.t_val, ts, False),
    "GBM + neighbours": M.gbm(M.t_train + M.t_val, ts, True),
    "LSTM (5-seed ensemble)": np.load(RES / "pred_lstm.npy"),
    "ST-GNN (5-seed ensemble)": np.load(RES / "pred_stgnn.npy"),
}


def r2(p, rows):
    m = mask[rows]
    y, q = Yt[rows][m], p[rows][m]
    return 1 - np.mean((q - y) ** 2) / np.var(y)


rng = np.random.default_rng(0)
B = 2000
boot_rows = [rng.integers(0, len(ts), len(ts)) for _ in range(B)]
out = {"test_months": len(ts), "ensemble_R2": {k: float(r2(v, np.arange(len(ts)))) for k, v in preds.items()},
       "paired_bootstrap_R2_difference": {}}
for a, b in [("ST-GNN (5-seed ensemble)", "LSTM (5-seed ensemble)"), ("ST-GNN (5-seed ensemble)", "GBM + neighbours"),
             ("GBM + neighbours", "GBM")]:
    diffs = np.array([r2(preds[a], rows) - r2(preds[b], rows) for rows in boot_rows])
    out["paired_bootstrap_R2_difference"][f"{a} minus {b}"] = {
        "mean": float(diffs.mean()), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "share_positive": float((diffs > 0).mean())}

season = {"winter (DJF)": [12, 1, 2], "pre-monsoon (MAM)": [3, 4, 5], "monsoon (JJAS)": [6, 7, 8, 9], "post-monsoon (ON)": [10, 11]}
mon_t = M.mon[ts]
out["MAE_by_season"] = {s: {k: float(np.mean(np.abs(v - Yt)[mask & np.isin(mon_t, mm)[:, None]])) for k, v in preds.items()}
                        for s, mm in season.items()}
el = M.elev[:, 0]
bands = [(3800, 4500), (4500, 5200), (5200, 5900), (5900, 7100)]
out["MAE_by_elevation"] = {f"{lo}-{hi} m": {k: float(np.mean(np.abs(v - Yt)[:, (el >= lo) & (el < hi)][mask[:, (el >= lo) & (el < hi)]]))
                                            for k, v in preds.items()} for lo, hi in bands}
(RES / "analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
lab = M.months[ts]
for k, c in [("Climatology", "#999"), ("GBM + neighbours", "#d98c1f"), ("ST-GNN (5-seed ensemble)", "#1f5fd9")]:
    ax[0].plot(range(len(ts)), [np.mean(preds[k][i][mask[i]]) for i in range(len(ts))], label=k, color=c, lw=1.6)
ax[0].plot(range(len(ts)), [np.mean(Yt[i][mask[i]]) for i in range(len(ts))], "k.-", label="Observed (Sentinel-2)", lw=1)
ax[0].set_xticks(range(0, len(ts), 3)); ax[0].set_xticklabels(lab[::3], rotation=45, fontsize=8)
ax[0].set_ylabel("Area-mean snow/ice fraction"); ax[0].set_title("Test period: next-month forecasts"); ax[0].legend(fontsize=8)
names = list(preds)
ax[1].barh(names, [out["ensemble_R2"][n] for n in names], color=["#bbb", "#bbb", "#e8b26b", "#d98c1f", "#8fb3f0", "#1f5fd9"])
for i, n in enumerate(names):
    ax[1].text(out["ensemble_R2"][n] + 0.005, i, f"{out['ensemble_R2'][n]:.3f}", va="center", fontsize=9)
ax[1].set_xlim(0.4, 0.78); ax[1].set_xlabel("R² on 2025-01 .. 2026-11 (patch-months)"); ax[1].set_title("Model comparison")
plt.tight_layout(); plt.savefig(RES / "test_results.png", dpi=130)
