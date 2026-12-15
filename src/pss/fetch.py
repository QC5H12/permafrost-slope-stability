"""Download every public input into data/raw.

    python -m pss.fetch

Sources: USGS 3DEP 2 arc-second DEM tiles, SSURGO via Soil Data Access, ESA
Permafrost_cci active-layer thickness v5, SNAP downscaled CMIP5 decadal climate
(5-model average), the Geologic Map of Alaska (SIM 3340) and the Alaska landslide
inventory (DGGS DDS 23). Large files are skipped if already present.
"""
from __future__ import annotations

import math
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

from pss import soils

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

DEM_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/2/TIFF/current/{t}/USGS_2_{t}.tif"
ALT_URL = ("https://dap.ceda.ac.uk/neodc/esacci/permafrost/data/active_layer_thickness/L4/area4/pp/"
           "v05.0/northern_hemisphere/{y}/ESACCI-PERMAFROST-L4-ALT-MODISLST_CRYOGRID-AREA4_PP-{y}-fv05.0.nc")
SNAP = "https://data.snap.uaf.edu/data/Base/AK_771m/projected/AR5_CMIP5_models/"
TAS_URL = SNAP + ("Projected_Monthly_and_Derived_Temperature_Products_771m_CMIP5_AR5/derived/"
                  "tas_decadal_summaries_AK_771m_5modelAvg_{s}.zip")
PR_URL = SNAP + ("Projected_Monthly_and_Derived_Precipitation_Products_771m_CMIP5_AR5/derived/"
                 "pr_decadal_summaries_AK_771m_5modelAvg_rcp45.zip")
GEOLOGY_URL = "https://pubs.usgs.gov/sim/3340/sim3340_gdb.zip"
LANDSLIDE_URL = "https://dggs.alaska.gov/webpubs/data/dds023_landslide_inventory_db_02_Sep_2025.zip"


def curl(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(dest), url], check=True)
    return dest


def lonlat_bounds(bounds):
    x0, y0, x1, y1 = bounds
    t = Transformer.from_crs(3338, 4326, always_xy=True)
    X, Y = np.meshgrid(np.linspace(x0, x1, 60), np.linspace(y0, y1, 60))
    lon, lat = t.transform(X, Y)
    return lon.min(), lat.min(), lon.max(), lat.max()


def dem_tiles(bounds):
    w, s, e, n = lonlat_bounds(bounds)
    return [f"n{la:02d}w{lo:03d}" for la in range(math.floor(s) + 1, math.floor(n) + 2)
            for lo in range(math.ceil(-e), math.ceil(-w) + 1)]


def fetch_ssurgo(bounds, out):
    """Map-unit polygons (simplified ~30 m), soil properties and parent material."""
    import geopandas as gpd
    from shapely import wkt
    if (out / "ssurgo_polys.gpkg").exists():
        return
    w, s, e, n = lonlat_bounds(bounds)
    tiles = [(x, y) for x in np.arange(math.floor(w), math.ceil(e), 1.0)
             for y in np.arange(math.floor(s * 2) / 2, n, 0.5)]

    def tile(xy):
        x, y = xy
        poly = f"POLYGON(({x} {y}, {x+1} {y}, {x+1} {y+.5}, {x} {y+.5}, {x} {y}))"
        return soils._sda(f"""SELECT mupolygonkey, mukey, mupolygongeo.Reduce(0.0003).STAsText() AS wkt
            FROM mupolygon WHERE mupolygonkey IN
            (SELECT * FROM SDA_Get_Mupolygonkey_from_intersection_with_WktWgs84('{poly}'))""")

    with ThreadPoolExecutor(6) as ex:
        df = pd.concat([d for d in ex.map(tile, tiles) if len(d)]).drop_duplicates("mupolygonkey")
    g = gpd.GeoDataFrame(df.drop(columns="wkt"), geometry=df["wkt"].map(wkt.loads), crs=4326).to_crs(3338)
    g["mukey"] = g["mukey"].astype(int)
    keys = sorted(g["mukey"].unique())
    props, pms = [], []
    for i in range(0, len(keys), 300):
        ks = keys[i:i + 300]
        props.append(soils.properties(ks))
        pms.append(soils.parent_material(ks))
    g.to_file(out / "ssurgo_polys.gpkg")
    pd.concat(props).to_csv(out / "ssurgo_props.csv", index=False)
    pd.concat(pms).to_csv(out / "ssurgo_parent_material.csv", index=False)


def unzip(zpath, members, dest):
    with zipfile.ZipFile(zpath) as z:
        for m in members:
            target = Path(dest) / Path(m).name
            if not target.exists():
                target.write_bytes(z.read(m))


def main(cfg_path="config.yaml"):
    cfg = yaml.safe_load(open(ROOT / cfg_path))
    bounds = cfg["study_area"]["bounds_3338"]
    RAW.mkdir(parents=True, exist_ok=True)
    print("DEM tiles")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda t: curl(DEM_URL.format(t=t), RAW / "dem" / f"{t}.tif"), dem_tiles(bounds)))
    print("SSURGO")
    fetch_ssurgo(bounds, RAW)
    print("Permafrost_cci active-layer thickness")
    for y in cfg["alt_years"]:
        curl(ALT_URL.format(y=y), RAW / "alt" / f"alt_{y}.nc")
    print("SNAP climate")
    clim = RAW / "climate"
    clim.mkdir(exist_ok=True)
    for s in cfg["scenarios"]:
        z = curl(TAS_URL.format(s=s), RAW / f"tas_{s}.zip")
        unzip(z, [f"decadal_mean/tas_decadal_mean_annual_mean_c_5modelAvg_{s}_{d}.tif"
                  for d in cfg["decades"]], clim)
    z = curl(PR_URL, RAW / "pr_rcp45.zip")
    unzip(z, ["decadal_mean/pr_decadal_mean_annual_total_mm_5modelAvg_rcp45_2010_2019.tif"], clim)
    print("Geology and landslides")
    for url, name in [(GEOLOGY_URL, "sim3340_gdb.zip"), (LANDSLIDE_URL, "landslides.zip")]:
        z = curl(url, RAW / name)
        with zipfile.ZipFile(z) as zz:
            zz.extractall(RAW / name.replace(".zip", ""))
    inner = next((RAW / "landslides").rglob("*.zip"), None)
    if inner:
        with zipfile.ZipFile(inner) as zz:
            zz.extractall(RAW / "landslides")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:])
