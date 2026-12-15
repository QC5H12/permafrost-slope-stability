"""End-to-end workflow, from the files in data/raw (see `python -m pss.fetch`)
to the rasters in data/interim and the summary tables in results/.

    python -m pss.pipeline
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import yaml
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from pss import deposits, grids, model, permafrost, terrain, validation

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"


def grid_profile(cfg):
    x0, y0, x1, y1 = cfg["study_area"]["bounds_3338"]
    res = cfg["study_area"]["resolution_m"]
    w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    return dict(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:3338",
                transform=from_origin(x0, y1, res, res), nodata=np.nan, compress="deflate", tiled=True)


def cached(name, build, prof):
    path = INTERIM / f"{name}.tif"
    if path.exists():
        return grids.load(path)[0]
    arr = build()
    grids.save(path, arr, prof)
    return arr


def warp(src, src_transform, src_crs, prof, resampling=Resampling.bilinear):
    out = np.full((prof["height"], prof["width"]), np.nan, dtype="float32")
    reproject(src, out, src_transform=src_transform, src_crs=src_crs, dst_transform=prof["transform"],
              dst_crs=prof["crs"], resampling=resampling, src_nodata=np.nan, dst_nodata=np.nan)
    return out


# ---------------------------------------------------------------- inputs
def build_dem(prof):
    srcs = [rasterio.open(p) for p in sorted(glob.glob(str(RAW / "dem" / "*.tif")))]
    mosaic, tr = merge(srcs, nodata=np.nan, dtype="float32")
    return warp(mosaic[0], tr, srcs[0].crs, prof)


def build_geology_mask(prof):
    """1 for glaciers and water in the Geologic Map of Alaska, else 0."""
    gdb = next(RAW.joinpath("sim3340_gdb").rglob("AKStategeol.gdb"))
    x0, y1 = prof["transform"].c, prof["transform"].f
    bbox = (x0, y1 - prof["height"] * prof["transform"].a, x0 + prof["width"] * prof["transform"].a, y1)
    g = gpd.read_file(gdb, layer="AKStategeol_poly", bbox=bbox)
    g["masked"] = g["STATE_UNITNAME"].isin(["Glaciers", "Water"]).astype(float)
    g = g[g["masked"] > 0]
    return grids.rasterize(g, "masked", prof, fill=0).astype("float32")


def build_ssurgo(prof):
    polys = gpd.read_file(RAW / "ssurgo_polys.gpkg")
    props = pd.read_csv(RAW / "ssurgo_props.csv")
    pm = pd.read_csv(RAW / "ssurgo_parent_material.csv")
    dep = deposits.mukey_deposits(pm).map(permafrost.CODES).rename("deposit_code")
    table = props.set_index("mukey").join(dep, how="outer")
    mukey = grids.rasterize(polys, "mukey", prof)
    out = {}
    valid = ~np.isnan(mukey)
    idx = pd.Index(table.index)
    pos = idx.get_indexer(mukey[valid].astype(np.int64))
    for col in ["rho_dry", "theta_v", "ks", "deposit_code"]:
        arr = np.full(mukey.shape, np.nan, dtype="float32")
        vals = table[col].to_numpy(dtype="float64")
        arr[valid] = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
        out[col] = arr
    return out


def build_alt(cfg, prof):
    x0 = prof["transform"].c
    stack = []
    for y in cfg["alt_years"]:
        ds = xr.open_dataset(RAW / "alt" / f"alt_{y}.nc")
        sub = ds["ALT"].isel(time=0).sel(lat=slice(60, 67.5), lon=slice(-157, -140))
        stack.append(sub.values.astype("float32"))
        lat, lon = sub["lat"].values, sub["lon"].values
    mean = np.nanmean(np.stack(stack), axis=0)
    if lat[0] < lat[-1]:
        mean, lat = mean[::-1], lat[::-1]
    dlon, dlat = float(lon[1] - lon[0]), float(lat[0] - lat[1])
    tr = from_origin(float(lon[0]) - dlon / 2, float(lat[0]) + dlat / 2, dlon, dlat)
    return warp(mean, tr, "EPSG:4326", prof)


def build_climate(path, prof):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float32")
        a[a < -1e30] = np.nan
        return warp(a, src.transform, src.crs, prof)


# ---------------------------------------------------------------- model
def class_table(arr, prof):
    cls = model.classify(arr)
    cell_km2 = (prof["transform"].a ** 2) / 1e6
    total = (cls >= 0).sum()
    return pd.DataFrame([{"class": label, "km2": float((cls == i).sum() * cell_km2),
                          "pct": float(100 * (cls == i).sum() / total)}
                         for i, (_, label) in enumerate(model.STABILITY_CLASSES)])


def run_validation(cfg, prof, phi):
    v = cfg["validation"]
    gdb = next(RAW.joinpath("landslides").rglob("*.gdb"))
    pts = gpd.read_file(gdb, layer="landslide_point").to_crs(prof["crs"])
    keep = (pts["mvmt_categ"].isin(v["movement_categories"])
            & ~pts["material"].isin(v["exclude_material"])
            & ~pts["depth_type"].isin(v["exclude_depth"]))
    pts = pts[keep]
    xs, ys = pts.geometry.x.values, pts.geometry.y.values
    v_slide = validation.sample(phi, prof, xs, ys)
    v_slide = v_slide[~np.isnan(v_slide)]
    xa, ya = validation.random_absences(phi, prof, len(v_slide), seed=v["seed"])
    v_none = validation.sample(phi, prof, xa, ya)
    res = validation.evaluate(v_slide, v_none)
    np.savez(RESULTS / "validation.npz", slide=v_slide, none=v_none, fpr=res["fpr"], tpr=res["tpr"])
    return {k: res[k] for k in ("auc", "coef", "n_slide", "n_none")} | {
        "mean_slide": float(np.mean(v_slide)), "mean_none": float(np.mean(v_none)),
        "median_slide": float(np.median(v_slide)), "median_none": float(np.median(v_none))}


def main(cfg_path="config.yaml"):
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    INTERIM.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    prof = grid_profile(cfg)
    res = prof["transform"].a
    m = cfg["model"]

    print("1/5 terrain", flush=True)
    dem = cached("dem", lambda: build_dem(prof), prof)
    slope = cached("slope_deg", lambda: np.degrees(terrain.slope(dem, res)), prof)
    area = cached("upslope_area", lambda: terrain.upslope_area(dem, res), prof)
    mask = cached("glacier_water", lambda: build_geology_mask(prof), prof)

    print("2/5 soils, deposits, active layer, recharge", flush=True)
    names = ["soil_rho_dry", "soil_theta_v", "soil_ks", "deposit_code"]
    if not all((INTERIM / f"{n}.tif").exists() for n in names):
        s = build_ssurgo(prof)
        for n, k in zip(names, ["rho_dry", "theta_v", "ks", "deposit_code"]):
            grids.save(INTERIM / f"{n}.tif", s[k], prof)
    rho, theta, ks, dep = (grids.load(INTERIM / f"{n}.tif")[0] for n in names)
    dep = np.where(np.isnan(dep), deposits.terrain_fallback(slope, area), dep)
    dep = np.where(mask > 0, 0, dep)  # glaciers and water: no deposit
    alt = cached("active_layer", lambda: build_alt(cfg, prof), prof)
    precip = cached("precip_2010s", lambda: build_climate(
        RAW / "climate" / "pr_decadal_mean_annual_total_mm_5modelAvg_rcp45_2010_2019.tif", prof), prof)

    print("3/5 thawed critical friction angle", flush=True)
    z = np.clip(np.where(np.isnan(alt), m["default_depth_m"], alt), m["min_depth_m"], None)
    q = m["recharge_fraction"] * precip / 1000.0
    gamma = model.unit_weight(model.wet_bulk_density(rho, theta))
    beta = np.radians(slope)
    zw = model.saturated_depth(z, ks, q, area, res, beta, form=m["form"])
    phi = model.critical_friction_angle(gamma, z, zw, beta, form=m["form"])
    phi = np.where((mask > 0) | np.isnan(ks) | np.isnan(rho), np.nan, phi).astype("float32")
    grids.save(INTERIM / "phi_crit.tif", phi, prof)
    class_table(phi, prof).to_csv(RESULTS / "classes_thawed.csv", index=False)

    print("4/5 permafrost and scenarios", flush=True)
    codes = dep.astype(np.int16)
    rows = []
    for sc in cfg["scenarios"]:
        for dec in cfg["decades"]:
            f = RAW / "climate" / f"tas_decadal_mean_annual_mean_c_5modelAvg_{sc}_{dec}.tif"
            if not f.exists():
                continue
            maat = cached(f"maat_{sc}_{dec}", lambda: build_climate(f, prof), prof)
            pf = permafrost.probability_raster(maat, codes)
            inst = model.instability_index(phi, np.nan_to_num(pf, nan=0.0))
            inst = np.where(np.isnan(phi), np.nan, inst).astype("float32")
            grids.save(INTERIM / f"pf_{sc}_{dec}.tif", pf, prof)
            grids.save(INTERIM / f"instability_{sc}_{dec}.tif", inst, prof)
            ok = ~np.isnan(inst)
            cell_km2 = res * res / 1e6
            row = {"scenario": sc, "decade": dec,
                   "pct_unstable_gt20": float(100 * np.mean(inst[ok] > 20)),
                   "pct_unstable_gt35": float(100 * np.mean(inst[ok] > 35)),
                   "pf_mean": float(np.nanmean(pf)),
                   "km2_pf_ge40": float(np.sum(pf >= 0.4) * cell_km2),
                   "km2_pf_zero": float(np.sum(pf == 0) * cell_km2)}
            rows.append(row)
            if dec == cfg["decades"][0] and sc == cfg["scenarios"][0]:
                class_table(inst, prof).to_csv(RESULTS / "classes_weighted_baseline.csv", index=False)
            print("  ", sc, dec, round(row["pct_unstable_gt20"], 2), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "scenario_summary.csv", index=False)

    print("5/5 validation", flush=True)
    v = run_validation(cfg, prof, phi)
    ok = ~np.isnan(phi)
    summary = {"cells": int(ok.sum()), "area_km2": float(ok.sum() * res * res / 1e6),
               "phi_mean": float(np.nanmean(phi)), "phi_median": float(np.nanmedian(phi)),
               "phi_sd": float(np.nanstd(phi)), "validation": v}
    json.dump(summary, open(RESULTS / "summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
