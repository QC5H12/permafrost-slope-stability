"""Terrain derivatives: slope (Horn 3x3, as in ArcGIS Pro) and D8 upslope area."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds

ALASKA_ALBERS = "EPSG:3338"
USGS_13_URL = ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/"
               "current/{tile}/USGS_13_{tile}.tif")


def tile_name(lat, lon):
    """3DEP 1x1 degree tile containing a point, named by its NW corner."""
    return f"n{int(np.floor(lat)) + 1:02d}w{int(np.ceil(-lon)):03d}"


def read_dem(src_path, bbox, res=10.0, dst_crs=ALASKA_ALBERS):
    """Read a lon/lat bbox (W, S, E, N) from a DEM (path or URL; COGs are read by
    window) and reproject it to an equal-area grid. Returns (array, profile)."""
    with rasterio.open(src_path) as src:
        win = from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=win, masked=True).filled(np.nan).astype("float32")
        transform = src.window_transform(win)
        transform_dst, w, h = calculate_default_transform(
            src.crs, dst_crs, data.shape[1], data.shape[0], *rasterio.windows.bounds(win, src.transform),
            resolution=res)
        out = np.full((h, w), np.nan, dtype="float32")
        reproject(data, out, src_transform=transform, src_crs=src.crs,
                  dst_transform=transform_dst, dst_crs=dst_crs,
                  resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    profile = dict(driver="GTiff", height=h, width=w, count=1, dtype="float32",
                   crs=dst_crs, transform=transform_dst, nodata=np.nan, compress="deflate")
    return out, profile


def slope(dem, cellsize):
    """Slope in radians using Horn's (1981) 3x3 finite difference."""
    z = np.pad(dem, 1, mode="edge")
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * cellsize)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + c)) / (8 * cellsize)
    return np.arctan(np.hypot(dzdx, dzdy))


_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def fill_depressions(dem, eps=1e-4):
    """Priority-flood depression filling with a small gradient (Barnes et al., 2014),
    so every cell drains to the edge of the grid or a nodata cell."""
    import heapq

    h, w = dem.shape
    filled = dem.astype("float64").copy()
    done = np.isnan(filled)
    heap = []
    for r in range(h):
        for c in range(w):
            if done[r, c]:
                continue
            edge = r in (0, h - 1) or c in (0, w - 1) or any(
                done[r + dr, c + dc] for dr, dc in _OFFSETS
                if 0 <= r + dr < h and 0 <= c + dc < w and np.isnan(dem[r + dr, c + dc]))
            if edge:
                heapq.heappush(heap, (filled[r, c], r, c))
                done[r, c] = True
    while heap:
        z, r, c = heapq.heappop(heap)
        for dr, dc in _OFFSETS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and not done[rr, cc]:
                filled[rr, cc] = max(filled[rr, cc], z + eps)
                done[rr, cc] = True
                heapq.heappush(heap, (filled[rr, cc], rr, cc))
    return filled


def d8_receivers(filled, cellsize):
    """Flat index of each cell's steepest-descent neighbour (-1 if none)."""
    h, w = filled.shape
    z = np.pad(filled, 1, constant_values=np.nan)
    best = np.zeros((h, w))
    recv = np.full((h, w), -1, dtype=np.int64)
    rows, cols = np.indices((h, w))
    for dr, dc in _OFFSETS:
        nb = z[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        drop = (filled - nb) / (cellsize * np.hypot(dr, dc))
        better = np.nan_to_num(drop, nan=-np.inf) > best
        best = np.where(better, drop, best)
        recv = np.where(better, (rows + dr) * w + (cols + dc), recv)
    return recv


def upslope_area(dem, cellsize):
    """D8 contributing area in m^2 (including the cell itself), as ArcGIS
    Flow Accumulation + 1 cell multiplied by cell area."""
    filled = fill_depressions(dem)
    recv = d8_receivers(filled, cellsize).ravel()
    acc = np.where(np.isnan(dem), 0.0, 1.0).ravel()
    order = np.argsort(-np.nan_to_num(filled, nan=-np.inf).ravel(), kind="stable")
    for i in order:  # high to low: each cell passes its total downstream
        j = recv[i]
        if j >= 0:
            acc[j] += acc[i]
    acc = acc.reshape(dem.shape) * cellsize**2
    return np.where(np.isnan(dem), np.nan, acc)
