"""Put every input layer on the DEM grid."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio import features
from rasterio.warp import Resampling, reproject


def save(path, array, profile):
    with rasterio.open(path, "w", **{**profile, "dtype": "float32", "nodata": np.nan}) as dst:
        dst.write(np.asarray(array, dtype="float32"), 1)


def load(path):
    with rasterio.open(path) as src:
        return src.read(1, masked=True).filled(np.nan).astype("float32"), src.profile


def match_raster(src_path, profile, resampling=Resampling.bilinear, band=1):
    """Reproject a raster onto the grid described by `profile`."""
    out = np.full((profile["height"], profile["width"]), np.nan, dtype="float32")
    with rasterio.open(src_path) as src:
        reproject(rasterio.band(src, band), out, dst_transform=profile["transform"],
                  dst_crs=profile["crs"], resampling=resampling, dst_nodata=np.nan)
    return out


def rasterize(gdf, column, profile, fill=np.nan):
    """Burn a vector attribute onto the grid (e.g. SSURGO map units, geology codes)."""
    gdf = gdf.to_crs(profile["crs"])
    shapes = ((geom, val) for geom, val in zip(gdf.geometry, gdf[column]) if geom is not None)
    return features.rasterize(shapes, out_shape=(profile["height"], profile["width"]),
                              transform=profile["transform"], fill=fill, dtype="float64",
                              all_touched=False)
