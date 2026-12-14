"""End-to-end workflow. Each stage writes GeoTIFFs to data/interim so later
stages (and the walkthrough) can reuse them without recomputing.

    python -m pss.pipeline config.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from rasterio.warp import Resampling

from pss import grids, model, permafrost, soils, terrain, validation

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"


def _path(p):
    return p if str(p).startswith("http") else ROOT / p


def _have(p):
    return str(p).startswith("http") or Path(p).exists()


def stage_terrain(cfg):
    out = INTERIM / "dem.tif"
    if out.exists():
        dem, prof = grids.load(out)
    else:
        dem, prof = terrain.read_dem(cfg["inputs"]["dem"], cfg["study_area"]["bbox"],
                                     res=cfg["study_area"]["resolution_m"])
        grids.save(out, dem, prof)
    cell = prof["transform"].a
    beta = terrain.slope(dem, cell)
    area = terrain.upslope_area(dem, cell)
    grids.save(INTERIM / "slope_deg.tif", np.degrees(beta), prof)
    grids.save(INTERIM / "upslope_area.tif", area, prof)
    return dem, prof, beta, area


def stage_soils(cfg, prof):
    d = cfg["soil_defaults"]
    shape = (prof["height"], prof["width"])
    try:
        units = soils.map_units(cfg["study_area"]["bbox"])
        props = soils.properties(units["mukey"])
        units = units.merge(props, on="mukey", how="left")
        layers = {c: grids.rasterize(units, c, prof) for c in ("rho_dry", "theta_v", "ks")}
    except Exception as exc:  # offline, or no SSURGO coverage
        print(f"  SSURGO unavailable ({exc}); using soil_defaults everywhere")
        layers = {c: np.full(shape, np.nan) for c in ("rho_dry", "theta_v", "ks")}
    for c in layers:
        layers[c] = np.where(np.isnan(layers[c]), d[c], layers[c])
        grids.save(INTERIM / f"soil_{c}.tif", layers[c], prof)
    gamma = model.unit_weight(model.wet_bulk_density(layers["rho_dry"], layers["theta_v"]))
    return gamma, layers["ks"]


def stage_hydrology(cfg, prof):
    alt = grids.match_raster(_path(cfg["inputs"]["active_layer_thickness"]), prof)
    rch = gpd.read_file(_path(cfg["inputs"]["recharge"]))
    q = grids.rasterize(rch, cfg["inputs"]["recharge_column"], prof)
    return alt, q


def stage_phi_crit(cfg, prof, beta, area, gamma, ks, z, q):
    b = cfg["model"]["b"] or prof["transform"].a
    form = cfg["model"]["form"]
    zw = model.saturated_depth(z, ks, q, area, b, beta, form=form)
    phi = model.critical_friction_angle(gamma, z, zw, beta, form=form)
    grids.save(INTERIM / f"phi_crit_{form}.tif", phi, prof)
    return phi


def stage_permafrost(cfg, prof, phi):
    geo = gpd.read_file(_path(cfg["inputs"]["surficial_geology"]))
    geo["code"] = geo["deposit"].map(permafrost.CODES)
    codes = grids.rasterize(geo, "code", prof, fill=0)
    rows = []
    for sc in cfg["scenarios"]:
        for dec in cfg["decades"]:
            maat_path = _path(cfg["inputs"]["maat"].format(scenario=sc, decade=dec))
            if not maat_path.exists():
                continue
            maat = grids.match_raster(maat_path, prof)
            pf = permafrost.probability_raster(maat, codes)
            inst = model.instability_index(phi, np.nan_to_num(pf, nan=0.0))
            inst = np.where(np.isnan(pf) & (codes > 0), np.nan, inst)  # glacier / water
            grids.save(INTERIM / f"pf_{sc}_{dec}.tif", pf, prof)
            grids.save(INTERIM / f"instability_{sc}_{dec}.tif", inst, prof)
            rows.append({"scenario": sc, "decade": dec, **class_areas(inst, prof),
                         "pct_unstable_gt20": 100 * np.nanmean(np.abs(inst) > 20)})
    return pd.DataFrame(rows)


def class_areas(arr, prof):
    cls = model.classify(arr)
    cell_km2 = abs(prof["transform"].a * prof["transform"].e) / 1e6
    return {f"km2_{label}": float((cls == i).sum() * cell_km2)
            for i, (_, label) in enumerate(model.STABILITY_CLASSES)}


def stage_validation(cfg, prof, phi):
    slides = gpd.read_file(_path(cfg["inputs"]["landslides"])).to_crs(prof["crs"])
    pts = slides.geometry.representative_point()
    v_slide = validation.sample(phi, prof, pts.x.values, pts.y.values)
    v_slide = v_slide[~np.isnan(v_slide)]
    xs, ys = validation.random_absences(phi, prof, min(cfg["validation"]["n_absence"], len(v_slide) * 10 or 1),
                                        seed=cfg["validation"]["seed"])
    v_none = validation.sample(phi, prof, xs, ys)
    res = validation.evaluate(v_slide, v_none)
    np.savez(RESULTS / "validation.npz", slide=v_slide, none=v_none, fpr=res["fpr"], tpr=res["tpr"])
    return res


def main(cfg_path="config.yaml"):
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    INTERIM.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    print("1/6 terrain");  dem, prof, beta, area = stage_terrain(cfg)
    print("2/6 soils");    gamma, ks = stage_soils(cfg, prof)
    need = ["active_layer_thickness", "recharge"]
    if not all(_have(_path(cfg["inputs"][k])) for k in need):
        print("Stop: add active-layer thickness and recharge (see data/README.md) to continue.")
        return
    print("3/6 hydrology"); z, q = stage_hydrology(cfg, prof)
    print("4/6 phi_crit");  phi = stage_phi_crit(cfg, prof, beta, area, gamma, ks, z, q)
    pd.DataFrame([class_areas(phi, prof)]).to_csv(RESULTS / "thawed_class_areas.csv", index=False)
    if _have(_path(cfg["inputs"]["surficial_geology"])):
        print("5/6 permafrost and scenarios")
        stage_permafrost(cfg, prof, phi).to_csv(RESULTS / "scenario_summary.csv", index=False)
    if _have(_path(cfg["inputs"]["landslides"])):
        print("6/6 validation"); res = stage_validation(cfg, prof, phi)
        print(f"  AUC = {res['auc']:.3f} (n = {res['n_slide']} landslides, {res['n_none']} absences)")


if __name__ == "__main__":
    main(*sys.argv[1:])
