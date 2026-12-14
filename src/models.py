"""Forecast next month's snow/ice cover fraction for every 1 km patch, and compare models fairly.

Task   : given everything observed up to month t-1, predict Y[t, p] for all patches p.
Split  : by TARGET month (never shuffled):
         train 2019-04 .. 2023-12 | validation 2024-01 .. 2024-12 | test 2025-01 .. 2026-11
         Climatology / normalisation statistics use training months only.
Models : persistence, patch-month climatology, gradient boosting (without and with neighbour features),
         LSTM (per-patch sequence model), ST-GNN (same sequence encoder + GraphSAGE over the spatial graph).
         The LSTM and ST-GNN share the encoder, so the only difference is spatial message passing.
Metrics: MAE, RMSE, R2 over observed (cloud-free) patch-months of the test period, plus skill vs
         climatology (1 - MSE_model / MSE_climatology). Neural models: mean +- std over 5 seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEQ = 12
SEEDS = [0, 1, 2, 3, 4]
torch.set_num_threads(2)

d = np.load(ROOT / "data" / "dataset.npz")
Y, months, elev, clim, edges = d["Y"], d["months"], d["elev"], d["clim"], d["edges"]
T, P = Y.shape
mon = np.array([int(m[5:]) for m in months])
t_train = [t for t in range(3, T) if months[t] <= "2023-12"]
t_val = [t for t in range(T) if "2024-01" <= months[t] <= "2024-12"]
t_test = [t for t in range(T) if months[t] >= "2025-01"]

# ---- climatology from training months only (patch x calendar month), fallback: calendar-month mean
train_mask = np.zeros(T, bool)
train_mask[[t for t in range(T) if months[t] <= "2023-12"]] = True
climat = np.full((13, P), np.nan)
for mo in range(1, 13):
    sel = train_mask & (mon == mo)
    climat[mo] = np.nanmean(Y[sel], 0)
    climat[mo] = np.where(np.isnan(climat[mo]), np.nanmean(Y[sel]), climat[mo])
C = climat[mon]                                   # [T, P] expected value for each month
Yf = np.where(np.isnan(Y), C, Y)                  # gap-filled history (inputs only, never targets)
ANOM = Yf - C

# neighbours
nbrs = [[] for _ in range(P)]
for a, b in edges.T:
    nbrs[a].append(b)


def nbr_mean(v):
    return np.array([np.nanmean(v[n]) if len(n) and not np.all(np.isnan(v[n])) else np.nan for n in nbrs])


# climate: fill missing with training-period monthly mean, standardise with training stats
clim_f = clim.copy()
for k in range(clim.shape[1]):
    for mo in range(1, 13):
        m = (mon == mo) & np.isnan(clim_f[:, k])
        clim_f[m, k] = np.nanmean(clim[train_mask & (mon == mo), k])
cm, cs = clim_f[train_mask].mean(0), clim_f[train_mask].std(0) + 1e-6
clim_z = (clim_f - cm) / cs
elev_z = (elev - elev.mean(0)) / elev.std(0)


def metrics(pred, ts):
    yt = Y[ts]
    m = ~np.isnan(yt)
    e = pred[m] - yt[m]
    mse = float(np.mean(e ** 2))
    mse_clim = float(np.mean((C[ts][m] - yt[m]) ** 2))
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": mse ** 0.5,
            "R2": 1 - mse / float(np.var(yt[m])), "skill_vs_climatology": 1 - mse / mse_clim, "n": int(m.sum())}


# ------------------------------------------------------------------ simple baselines
def persistence(ts):
    return np.stack([Yf[t - 1] for t in ts])


def climatology(ts):
    return C[ts]


# ------------------------------------------------------------------ gradient boosting
def tab_features(t, with_nbr):
    f = [Y[t - 1], Y[t - 2], Y[t - 3], Y[t - 12] if t >= 12 else np.full(P, np.nan),
         C[t], C[t - 1], Y[t - 1] - C[t - 1],
         np.full(P, np.sin(2 * np.pi * mon[t] / 12)), np.full(P, np.cos(2 * np.pi * mon[t] / 12)),
         elev[:, 0], elev[:, 1]]
    f += [np.full(P, clim_z[t - 1, k]) for k in range(clim.shape[1])]
    f += [np.full(P, clim_z[max(0, t - 3):t, 2].mean())]                 # 3-month precipitation
    if with_nbr:
        f += [nbr_mean(Y[t - 1]), nbr_mean(Y[t - 1] - C[t - 1])]
    return np.stack(f, 1)


def gbm(ts_fit, ts_pred, with_nbr, seed=0):
    X = np.concatenate([tab_features(t, with_nbr) for t in ts_fit])
    y = np.concatenate([Y[t] for t in ts_fit])
    keep = ~np.isnan(y)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    model.fit(X[keep], y[keep])
    return np.clip(np.stack([model.predict(tab_features(t, with_nbr)) for t in ts_pred]), 0, 1)


# ------------------------------------------------------------------ neural models
def seq_inputs(t):
    """[P, SEQ, F] history ending at month t-1."""
    steps = []
    for s in range(t - SEQ, t):
        ss = max(s, 0)
        obs = (~np.isnan(Y[ss])).astype(float)
        steps.append(np.column_stack([Yf[ss], ANOM[ss], obs,
                                      np.repeat(clim_z[ss][None], P, 0),
                                      np.full(P, np.sin(2 * np.pi * mon[ss] / 12)),
                                      np.full(P, np.cos(2 * np.pi * mon[ss] / 12))]))
    target_info = np.column_stack([C[t], np.full(P, np.sin(2 * np.pi * mon[t] / 12)),
                                   np.full(P, np.cos(2 * np.pi * mon[t] / 12)), elev_z])
    return np.stack(steps, 1).astype(np.float32), target_info.astype(np.float32)


class SAGE(nn.Module):
    """GraphSAGE layer, mean aggregation: h' = ReLU(W_self h + W_nbr mean_{j in N(i)} h_j)."""

    def __init__(self, d_in, d_out, A):
        super().__init__()
        self.self_lin, self.nbr_lin, self.A = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False), A

    def forward(self, h):
        return torch.relu(self.self_lin(h) + self.nbr_lin(torch.sparse.mm(self.A, h)))


class Net(nn.Module):
    def __init__(self, f_seq, f_tgt, hidden=64, graph=None):
        super().__init__()
        self.enc = nn.LSTM(f_seq, hidden, batch_first=True)
        d = hidden + f_tgt
        self.gnn = nn.ModuleList([SAGE(d, hidden, graph), SAGE(hidden, hidden, graph)]) if graph is not None else None
        self.head = nn.Sequential(nn.Linear(hidden if graph is not None else d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, xs, xt):
        _, (h, _) = self.enc(xs)
        h = torch.cat([h[-1], xt], 1)
        if self.gnn is not None:
            for layer in self.gnn:
                h = layer(h)
        # predict the deviation from climatology (column 0 of xt), squashed to a valid fraction
        return torch.clamp(xt[:, 0] + self.head(h).squeeze(1), 0, 1)


def norm_adj():
    idx = torch.tensor(edges, dtype=torch.long)
    deg = np.bincount(edges[0], minlength=P).astype(np.float32)
    val = torch.tensor(1.0 / deg[edges[0]], dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, (P, P), check_invariants=False).coalesce()


CACHE = {}


def batch(t):
    if t not in CACHE:
        xs, xt = seq_inputs(t)
        CACHE[t] = (torch.tensor(xs), torch.tensor(xt), torch.tensor(np.nan_to_num(Y[t]), dtype=torch.float32),
                    torch.tensor(~np.isnan(Y[t])))
    return CACHE[t]


def train_neural(use_graph, seed, ts_fit, ts_val, epochs=120, patience=15):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs0, xt0, _, _ = batch(ts_fit[0])
    model = Net(xs0.shape[2], xt0.shape[1], graph=norm_adj() if use_graph else None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        for t in np.random.permutation(ts_fit):
            xs, xt, y, m = batch(t)
            loss = ((model(xs, xt) - y)[m] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([((model(*batch(t)[:2]) - batch(t)[2])[batch(t)[3]] ** 2).mean().item() for t in ts_val])
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1 - bad          # epoch count of the best validation score


def refit_neural(use_graph, seed, ts_fit, n_epochs):
    """Retrain from scratch on train+val for the epoch count chosen by early stopping (same protocol as GBM)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs0, xt0, _, _ = batch(ts_fit[0])
    model = Net(xs0.shape[2], xt0.shape[1], graph=norm_adj() if use_graph else None)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(n_epochs):
        model.train()
        for t in np.random.permutation(ts_fit):
            xs, xt, y, m = batch(t)
            loss = ((model(xs, xt) - y)[m] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def predict(model, ts):
    model.eval()
    with torch.no_grad():
        return np.stack([model(*batch(t)[:2]).numpy() for t in ts])


# ------------------------------------------------------------------ run
def main():
    out = {"split": {"train": [months[t_train[0]], months[t_train[-1]], len(t_train)],
                     "val": [months[t_val[0]], months[t_val[-1]], len(t_val)],
                     "test": [months[t_test[0]], months[t_test[-1]], len(t_test)]},
           "patches": P, "results": {}}
    R = out["results"]
    R["Persistence (last month)"] = {"test": metrics(persistence(t_test), t_test)}
    R["Climatology (patch x month mean)"] = {"test": metrics(climatology(t_test), t_test)}
    for nb in (False, True):
        name = "Gradient boosting" + (" + neighbour features" if nb else "")
        R[name] = {"val": metrics(gbm(t_train, t_val, nb), t_val),
                   "test": metrics(gbm(t_train + t_val, t_test, nb), t_test)}   # refit on train+val for test
        print(name, {k: round(v, 4) for k, v in R[name]["test"].items()}, flush=True)
    for use_graph, name in ((False, "LSTM (per patch)"), (True, "ST-GNN (LSTM + GraphSAGE)")):
        runs, preds = [], []
        for s in SEEDS:
            model, vl, ep = train_neural(use_graph, s, t_train, t_val)
            val_m = metrics(predict(model, t_val), t_val)
            model = refit_neural(use_graph, s, t_train + t_val, ep)
            p = predict(model, t_test)
            preds.append(p)
            runs.append({"seed": s, "val_mse": vl, "val_R2": val_m["R2"], "epochs": ep, **metrics(p, t_test)})
            print(name, s, {k: round(v, 4) for k, v in runs[-1].items() if isinstance(v, float)}, flush=True)
        R[name] = {"seeds": runs,
                   "test": {k: float(np.mean([r[k] for r in runs])) for k in ("MAE", "RMSE", "R2", "skill_vs_climatology")},
                   "test_std": {k: float(np.std([r[k] for r in runs])) for k in ("MAE", "RMSE", "R2", "skill_vs_climatology")}}
        np.save(RES / f"pred_{'stgnn' if use_graph else 'lstm'}.npy", np.mean(preds, 0))
    (RES / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {m: round(v, 4) for m, v in r["test"].items()} for k, r in R.items()}, indent=1))


if __name__ == "__main__":
    main()
