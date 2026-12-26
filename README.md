# Himalayan snow & ice forecasting with a spatio-temporal GNN

[![tests](https://github.com/samhita18/himalayan-snow-stgnn/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/himalayan-snow-stgnn/actions/workflows/tests.yml)

Forecasts **next month's snow/ice cover** for every 1 km patch around the **Gangotri glacier** (Uttarakhand,
India) from real Sentinel-2 satellite observations, and checks honestly whether a graph neural network
beats simpler models.

![results](results/test_results.png)

## Results (unseen test period 2025-01 to 2026-11, 12,014 cloud-free patch-months)

| Model | R² | MAE |
|---|---|---|
| Climatology (patch × calendar-month mean) | 0.477 | 0.176 |
| Persistence (same as last month) | 0.557 | 0.153 |
| Gradient boosting | 0.686 | 0.135 |
| LSTM per patch (5 seeds) | 0.680 ± 0.028 | 0.134 |
| Gradient boosting + neighbour features | 0.697 | 0.132 |
| **ST-GNN: LSTM + GraphSAGE (5 seeds)** | **0.706 ± 0.017** | **0.127** |
| ST-GNN, 5-seed ensemble | 0.718 | |

**What this does and doesn't show** (paired bootstrap over test months, `results/analysis.json`):
- **Spatial context helps.** The ST-GNN beats the same LSTM without message passing by +0.033 R²
  (95% CI −0.005 to +0.083; positive in 96% of resamples), and neighbour features also improve gradient boosting.
- **The GNN is on par with a strong tabular model, not clearly better.** Against gradient boosting with
  neighbour features it is +0.021 R² ahead, but the interval includes zero (−0.055 to +0.104).
- **Strengths and weaknesses.** The GNN is strongest in winter (MAE 0.107 vs 0.140) and on low-elevation
  patches near the glacier tongue. It is weakest in Oct–Nov, when first-snowfall timing depends on weather
  the model is not given.

## Data
| Source | Use |
|---|---|
| Sentinel-2 L2A, tile 44RLV, 997 scenes, 2019-01 to 2026-11 (Microsoft Planetary Computer) | green (B03) + SWIR (B11) for NDSI, scene classification (SCL) for cloud masking |
| NASA POWER monthly | temperature, max temperature, precipitation, shortwave radiation, humidity |
| Copernicus GLO-30 DEM | patch elevation (mean, std) |

A pixel counts as snow/ice when **NDSI = (B03 − B11)/(B03 + B11) > 0.4** and it is not cloud, cloud
shadow or no-data in the SCL band. Each patch-month pools all clear observations; patch-months with
under 25% clear pixels are treated as unobserved and never used as targets.

## Method
- **Graph:** 526 nodes (1 km × 1 km patches), 8-neighbour spatial edges.
- **Task:** predict snow fraction at month *t* for every patch using only data up to month *t−1*.
- **Split:** by date and never shuffled: train 2019–2023, validate 2024, test 2025–2026. Climatology and
  normalisation statistics come from training months only (enforced in `tests/`).
- **Neural models:** a shared LSTM encoder over the last 12 months (snow fraction, anomaly, observation mask,
  climate, season) plus target-month context. The **ST-GNN** adds two GraphSAGE (mean-aggregation) layers
  over the spatial graph, so the LSTM vs ST-GNN comparison isolates the value of message passing.
  Both predict the deviation from climatology.
- **Protocol:** early stopping on 2024, then a refit on 2019–2024 for the chosen number of epochs, the same
  data the gradient-boosting model is refit on. 5 seeds each.

## Limitations
- Measures **visible** snow/ice. Debris-covered glacier ice (Gangotri's lower tongue) reads as bare ground.
- Optical imagery: monsoon months rely on fewer clear views.
- One climate grid point (~50 km) is shared by all patches; no future-weather inputs.
- One region and two test years; transfer to other glaciers is untested.

## Reproduce
```bash
pip install -r requirements.txt
python src/download_s2.py        # ~10 min, writes data/scenes/ (not in git)
python src/download_static.py    # climate + DEM
python src/build_dataset.py      # -> data/dataset.npz (included in the repo)
python src/models.py             # all models, 5 seeds (~10 min on CPU)
python src/analysis.py           # bootstrap, breakdowns, figures
pytest -q
```
With only `data/dataset.npz` (included), you can skip the downloads and run the last three steps.
`notebooks/results_walkthrough.ipynb` shows every result without re-running anything.

## Attribution
Contains modified Copernicus Sentinel data (2019–2026) and Copernicus DEM GLO-30 data, processed via the
Microsoft Planetary Computer. Climate data from the NASA POWER project.
