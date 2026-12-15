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


import heapq

import numba

_DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1])
_DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1])


@numba.njit(cache=True)
def _priority_flood(dem, eps):
    h, w = dem.shape
    filled = dem.copy()
    done = np.isnan(filled)
    heap = [(0.0, 0, 0)]
    heap.pop()
    for r in range(h):
        for c in range(w):
            if done[r, c]:
                continue
            edge = r == 0 or r == h - 1 or c == 0 or c == w - 1
            if not edge:
                for k in range(8):
                    if np.isnan(dem[r + _DR[k], c + _DC[k]]):
                        edge = True
                        break
            if edge:
                heapq.heappush(heap, (filled[r, c], r, c))
                done[r, c] = True
    while len(heap) > 0:
        z, r, c = heapq.heappop(heap)
        for k in range(8):
            rr, cc = r + _DR[k], c + _DC[k]
            if 0 <= rr < h and 0 <= cc < w and not done[rr, cc]:
                if filled[rr, cc] < z + eps:
                    filled[rr, cc] = z + eps
                done[rr, cc] = True
                heapq.heappush(heap, (filled[rr, cc], rr, cc))
    return filled


def fill_depressions(dem, eps=1e-4):
    """Priority-flood depression filling with a small gradient (Barnes et al., 2014),
    so every cell drains to the edge of the grid or a nodata cell."""
    return _priority_flood(np.asarray(dem, dtype=np.float64), eps)


@numba.njit(cache=True)
def _d8_accumulate(filled, cellsize):
    h, w = filled.shape
    n = h * w
    recv = np.full(n, -1, dtype=np.int64)
    acc = np.zeros(n)
    for r in range(h):
        for c in range(w):
            z = filled[r, c]
            if np.isnan(z):
                continue
            acc[r * w + c] = 1.0
            best = 0.0
            for k in range(8):
                rr, cc = r + _DR[k], c + _DC[k]
                if 0 <= rr < h and 0 <= cc < w:
                    zn = filled[rr, cc]
                    if not np.isnan(zn):
                        d = cellsize * (1.4142135623730951 if _DR[k] != 0 and _DC[k] != 0 else 1.0)
                        drop = (z - zn) / d
                        if drop > best:
                            best = drop
                            recv[r * w + c] = rr * w + cc
    flat = filled.ravel()
    key = np.where(np.isnan(flat), -np.inf, flat)
    order = np.argsort(-key, kind="mergesort")
    for i in order:
        j = recv[i]
        if j >= 0:
            acc[j] += acc[i]
    return acc.reshape(h, w)


def upslope_area(dem, cellsize):
    """D8 contributing area in m^2 (including the cell itself), as ArcGIS
    Flow Accumulation + 1 cell multiplied by cell area."""
    dem = np.asarray(dem, dtype=np.float64)
    acc = _d8_accumulate(fill_depressions(dem), float(cellsize)) * cellsize**2
    return np.where(np.isnan(dem), np.nan, acc)
