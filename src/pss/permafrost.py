"""Permafrost probability from mean annual air temperature (Jorgenson et al., 2008).

Each surficial deposit type has MAAT thresholds T90..T0: the temperature at or
below which the permafrost probability reaches 90%, 80%, ..., 0%. Between
thresholds the probability is linearly interpolated. Freshwater and Glacier
are masked out (NaN), as in the dissertation.
"""
from __future__ import annotations

import numpy as np

PROBS = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])

# Table 1 of the dissertation: T90 ... T0 (degrees C)
THRESHOLDS = {
    "Alluvial-marine":          [-6, -5.25, -4.5, -3.75, -3, -2.5, -2, -1.5, -1, 0],
    "Bedrock":                  [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, 0],
    "Coastal: beach":           [-6, -5.5, -5, -4.5, -4, -3.75, -3.5, -3.25, -3, -2],
    "Coastal: delta":           [-6, -5.5, -5, -4.5, -4, -3.75, -3.5, -3.25, -3, -1],
    "Colluvial: hillside":      [-6, -5.25, -4.5, -3.75, -3, -2.75, -2.5, -2.25, -2, 0],
    "Colluvium: re-transported": [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, 1],
    "Eolian: loess":            [-5, -4.25, -3.5, -2.75, -2, -1.5, -1, -0.5, 0, 1],
    "Eolian: sand":             [-6, -5.75, -5.5, -5.25, -5, -4.5, -4, -3.5, -3, -2],
    "Fluvial: abandoned/terrace": [-6, -5.25, -4.5, -3.75, -3, -2.5, -2, -1.5, -1, 1],
    "Fluvial: active-inactive": [-6, -5.75, -5.5, -5.25, -5, -4.75, -4.5, -4.25, -4, -2],
    "Glacial: old":             [-6, -5.25, -4.5, -3.75, -3, -2.5, -2, -1.5, -1, -1],
    "Glacial: young":           [-4, -3.75, -3.5, -3.25, -3, -2.75, -2.5, -2.25, -2, 7],
    "Glaciofluvial: old":       [-6, -5.5, -5, -4.5, -4, -3.75, -3.5, -3.25, -3, -1],
    "Glaciofluvial: young":     [-6, -5.75, -5.5, -5.25, -5, -4.75, -4.5, -4.25, -4, -3],
    "Glaciolacustrine":         [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, 2],
    "Glaciomarine":             [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, 1],
}
MASKED = {"Freshwater", "Glacier"}

# Integer codes for rasterised deposit maps
CODES = {name: i for i, name in enumerate(list(THRESHOLDS) + sorted(MASKED), start=1)}


def probability(maat, deposit):
    """Permafrost probability (0-0.9) for a MAAT value or array and one deposit type."""
    if deposit in MASKED:
        return np.full(np.shape(maat), np.nan)
    t = np.asarray(THRESHOLDS[deposit], dtype=float)
    # np.interp needs increasing x; thresholds rise from T90 to T0.
    # Glacial: old repeats -1 for T10 and T0; interp handles the step.
    return np.interp(np.asarray(maat, dtype=float), t, PROBS, left=0.9, right=0.0)


def probability_raster(maat, deposit_codes):
    """Vectorised over a deposit-code raster (codes from CODES; 0 = nodata)."""
    maat = np.asarray(maat, dtype=float)
    codes = np.asarray(deposit_codes)
    out = np.full(maat.shape, np.nan)
    for name, code in CODES.items():
        sel = codes == code
        if sel.any():
            out[sel] = probability(maat[sel], name)
    return out
