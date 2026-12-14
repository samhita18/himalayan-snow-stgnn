import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import models as M  # noqa: E402


def test_split_is_chronological_and_disjoint():
    tr, va, te = (set(M.months[t] for t in s) for s in (M.t_train, M.t_val, M.t_test))
    assert max(tr) < min(va) and max(va) < min(te)
    assert min(te) == "2025-01"


def test_climatology_uses_training_months_only():
    # changing a test-period value must not change the climatology
    t = M.t_test[0]
    before = M.climat.copy()
    Y2 = M.Y.copy()
    Y2[t] = 0.0
    mo = M.mon[t]
    sel = M.train_mask & (M.mon == mo)
    assert np.allclose(np.nanmean(Y2[sel], 0)[~np.isnan(before[mo])], before[mo][~np.isnan(before[mo])], equal_nan=True)


def test_inputs_never_include_the_target_month():
    t = M.t_test[3]
    xs, xt = M.seq_inputs(t)
    # last step of the sequence is month t-1: its value column equals the gap-filled history at t-1
    assert np.allclose(xs[:, -1, 0], M.Yf[t - 1])
    feats = M.tab_features(t, with_nbr=True)
    assert not np.any(np.isclose(feats, M.Y[t][:, None]).all(0))


def test_graph_is_symmetric_8_neighbourhood():
    e = set(map(tuple, M.edges.T))
    assert all((b, a) in e for a, b in e)
    assert max(np.bincount(M.edges[0])) <= 8


def test_metrics_perfect_prediction():
    ts = M.t_test[:2]
    m = M.metrics(np.nan_to_num(M.Y[ts]), ts)
    assert m["MAE"] == 0 and abs(m["R2"] - 1) < 1e-9
