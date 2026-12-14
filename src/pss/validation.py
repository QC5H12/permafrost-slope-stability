"""Validation against the Alaska landslide inventory (Nicolazzo & Larsen, 2025)."""
from __future__ import annotations

import numpy as np
from rasterio.transform import rowcol
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def sample(array, profile, xs, ys):
    r, c = rowcol(profile["transform"], xs, ys)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < array.shape[0]) & (c >= 0) & (c < array.shape[1])
    out = np.full(len(r), np.nan)
    out[ok] = array[r[ok], c[ok]]
    return out


def random_absences(array, profile, n, exclude_mask=None, seed=0):
    """Random valid cells (not landslides) as map coordinates."""
    rng = np.random.default_rng(seed)
    valid = ~np.isnan(array)
    if exclude_mask is not None:
        valid &= ~exclude_mask
    idx = rng.choice(np.flatnonzero(valid), size=n, replace=False)
    r, c = np.unravel_index(idx, array.shape)
    t = profile["transform"]
    return t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e


def evaluate(values_slide, values_none):
    """Logistic regression of presence on |phi_crit| (the instability magnitude
    index used in the dissertation), returning AUC and the ROC curve."""
    x = np.abs(np.concatenate([values_slide, values_none]))
    y = np.concatenate([np.ones(len(values_slide)), np.zeros(len(values_none))])
    keep = ~np.isnan(x)
    x, y = x[keep].reshape(-1, 1), y[keep]
    model = LogisticRegression().fit(x, y)
    p = model.predict_proba(x)[:, 1]
    fpr, tpr, _ = roc_curve(y, p)
    return {"auc": roc_auc_score(y, p), "fpr": fpr, "tpr": tpr,
            "coef": float(model.coef_[0, 0]), "n_slide": int(y.sum()), "n_none": int((1 - y).sum())}
