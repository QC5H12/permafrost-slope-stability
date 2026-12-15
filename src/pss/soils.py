"""SSURGO soil properties via the USDA Soil Data Access (SDA) web service.

Horizon values are averaged over depth, weighted by the thickness of each horizon,
then over the components of each map unit, weighted by component percentage.
This mirrors the aggregation in the Methods chapter.
"""
from __future__ import annotations

import json
import urllib.request

import geopandas as gpd
import pandas as pd
from shapely import wkt

SDA_URL = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
UM_PER_S_TO_M_PER_YR = 1e-6 * 3600 * 24 * 365.25


def _sda(query):
    body = json.dumps({"query": query, "format": "JSON+COLUMNNAME"}).encode()
    req = urllib.request.Request(SDA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        rows = json.load(r).get("Table", [])
    return pd.DataFrame(rows[1:], columns=rows[0]) if rows else pd.DataFrame()


def map_units(bbox):
    """SSURGO map-unit polygons intersecting a lon/lat bbox (W, S, E, N)."""
    w, s, e, n = bbox
    poly = f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"
    df = _sda(f"""
        SELECT mukey, mupolygongeo.STAsText() AS wkt FROM mupolygon
        WHERE mupolygonkey IN (SELECT * FROM SDA_Get_Mupolygonkey_from_intersection_with_WktWgs84('{poly}'))""")
    gdf = gpd.GeoDataFrame(df, geometry=df.pop("wkt").map(wkt.loads), crs="EPSG:4326")
    gdf["mukey"] = gdf["mukey"].astype(int)
    return gdf


def properties(mukeys, max_depth_cm=100):
    """Depth- and component-weighted dry bulk density (g/cm3), volumetric water
    content at field capacity (fraction) and Ksat (m/yr) per map unit."""
    keys = ",".join(str(int(k)) for k in set(mukeys))
    hz = _sda(f"""
        SELECT c.mukey, c.cokey, c.comppct_r, h.hzdept_r, h.hzdepb_r,
               h.dbthirdbar_r, h.wthirdbar_r, h.ksat_r,
               h.sandtotal_r, h.silttotal_r, h.claytotal_r
        FROM component c JOIN chorizon h ON h.cokey = c.cokey
        WHERE c.mukey IN ({keys})""")
    if hz.empty:
        return pd.DataFrame(columns=["mukey", "rho_dry", "theta_v", "ks"])
    hz = hz.apply(pd.to_numeric, errors="coerce")
    top = hz["hzdept_r"].clip(upper=max_depth_cm)
    hz["thick"] = (hz["hzdepb_r"].clip(upper=max_depth_cm) - top).clip(lower=0)
    # Where Ksat is missing but texture is known, estimate it from texture class.
    gap = hz["ksat_r"].isna() & hz[["sandtotal_r", "silttotal_r", "claytotal_r"]].notna().all(axis=1)
    hz.loc[gap, "ksat_r"] = [
        ks_from_texture(a, b, c) / UM_PER_S_TO_M_PER_YR
        for a, b, c in hz.loc[gap, ["sandtotal_r", "silttotal_r", "claytotal_r"]].itertuples(index=False)]

    def wavg(g, col, w):
        g = g.dropna(subset=[col])
        return (g[col] * g[w]).sum() / g[w].sum() if g[w].sum() > 0 else float("nan")

    comp = hz.groupby(["mukey", "cokey"]).apply(lambda g: pd.Series({
        "comppct_r": g["comppct_r"].iloc[0],
        "rho_dry": wavg(g, "dbthirdbar_r", "thick"),
        "theta_v": wavg(g, "wthirdbar_r", "thick") / 100.0,
        "ks": wavg(g, "ksat_r", "thick") * UM_PER_S_TO_M_PER_YR,
    })).reset_index()
    return comp.groupby("mukey").apply(lambda g: pd.Series({
        c: wavg(g, c, "comppct_r") for c in ("rho_dry", "theta_v", "ks")})).reset_index()


# Fallback where SSURGO has texture but no Ksat: typical saturated conductivity by
# USDA texture class, Rawls, Brakensiek & Saxton (1982), converted from cm/h to m/yr.
RAWLS_KS_CM_H = {
    "sand": 21.0, "loamy sand": 6.11, "sandy loam": 2.59, "loam": 1.32,
    "silt loam": 0.68, "silt": 0.68, "sandy clay loam": 0.43, "clay loam": 0.23,
    "silty clay loam": 0.15, "sandy clay": 0.12, "silty clay": 0.09, "clay": 0.06,
}
CM_H_TO_M_YR = 0.01 * 24 * 365.25


def texture_class(sand, silt, clay):
    """USDA soil texture class from percentages (soil texture triangle)."""
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 2 * clay < 30:
        return "loamy sand"
    if (7 <= clay < 20 and sand > 52) or (clay < 7 and silt < 50):
        return "sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "loam"
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12):
        return "silt loam"
    if silt >= 80 and clay < 12:
        return "silt"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "sandy clay loam"
    if 27 <= clay < 40 and 20 < sand <= 45:
        return "clay loam"
    if 27 <= clay < 40 and sand <= 20:
        return "silty clay loam"
    if clay >= 35 and sand > 45:
        return "sandy clay"
    if clay >= 40 and silt >= 40:
        return "silty clay"
    return "clay"


def ks_from_texture(sand, silt, clay):
    """Ksat (m/yr) estimated from texture, for map units without ksat_r."""
    return RAWLS_KS_CM_H[texture_class(sand, silt, clay)] * CM_H_TO_M_YR


def parent_material(mukeys):
    """Parent material kinds (copm) for the representative group of each component."""
    keys = ",".join(str(int(k)) for k in set(mukeys))
    return _sda(f"""
        SELECT c.mukey, c.cokey, c.comppct_r, pm.pmkind, pm.pmorder
        FROM component c
        LEFT JOIN copmgrp g ON g.cokey = c.cokey AND g.rvindicator = 'Yes'
        LEFT JOIN copm pm ON pm.copmgrpkey = g.copmgrpkey
        WHERE c.mukey IN ({keys})""")
