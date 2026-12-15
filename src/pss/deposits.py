"""Assign Jorgenson et al. (2008) surficial deposit types to each grid cell.

Primary source: the parent material (copm.pmkind) of the SSURGO components in
each map unit. For each component the deepest mineral parent material is used
(e.g. till under a loess cap counts as glacial), and the deposit covering the
largest share of the map unit wins. Organic parent materials are skipped. Where no mineral parent material is recorded,
a terrain rule is used instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pss import permafrost

PM_TO_DEPOSIT = {
    "alluvium": "Fluvial: active-inactive",
    "slope alluvium": "Colluvial: hillside",
    "colluvium": "Colluvial: hillside",
    "talus": "Colluvial: hillside",
    "scree": "Colluvial: hillside",
    "debris fall deposits": "Colluvial: hillside",
    "cryoturbate": "Colluvial: hillside",
    "solifluction deposits": "Colluvium: re-transported",
    "mass movement deposits": "Colluvium: re-transported",
    "loess": "Eolian: loess",
    "noncalcareous loess": "Eolian: loess",
    "calcareous loess": "Eolian: loess",
    "eolian deposits": "Eolian: loess",
    "volcanic ash": "Eolian: loess",
    "tephra": "Eolian: loess",
    "eolian sands": "Eolian: sand",
    "till": "Glacial: old",
    "ablation till": "Glacial: young",
    "lodgment till": "Glacial: old",
    "drift": "Glacial: old",
    "moraine": "Glacial: old",
    "outwash": "Glaciofluvial: old",
    "glaciofluvial deposits": "Glaciofluvial: old",
    "lacustrine deposits": "Glaciolacustrine",
    "glaciolacustrine deposits": "Glaciolacustrine",
    "glaciomarine deposits": "Glaciomarine",
    "marine deposits": "Alluvial-marine",
    "residuum": "Bedrock",
    "saprolite": "Bedrock",
}


def mukey_deposits(pm: pd.DataFrame) -> pd.Series:
    """Deposit name per mukey from a component/parent-material table with columns
    mukey, cokey, comppct_r, pmkind, pmorder."""
    pm = pm.copy()
    pm["deposit"] = pm["pmkind"].str.lower().map(PM_TO_DEPOSIT)
    pm = pm.dropna(subset=["deposit"])
    pm["pmorder"] = pd.to_numeric(pm["pmorder"], errors="coerce").fillna(1)
    pm["comppct_r"] = pd.to_numeric(pm["comppct_r"], errors="coerce").fillna(0)
    # deepest mineral parent material of each component, then the deposit with most area
    first = pm.sort_values("pmorder").groupby(["mukey", "cokey"]).last().reset_index()
    weight = first.groupby(["mukey", "deposit"])["comppct_r"].sum().reset_index()
    best = weight.sort_values("comppct_r", ascending=False).groupby("mukey").first()
    return best["deposit"]


def terrain_fallback(slope_deg, area_m2):
    """Deposit codes where no SSURGO parent material exists: steep ground is
    colluvial, low-gradient channels are fluvial, other ground is old glacial drift."""
    code = np.full(np.shape(slope_deg), permafrost.CODES["Glacial: old"], dtype=np.int16)
    code = np.where(slope_deg > 15, permafrost.CODES["Colluvial: hillside"], code)
    code = np.where((area_m2 > 5e6) & (slope_deg < 3), permafrost.CODES["Fluvial: active-inactive"], code)
    return code
