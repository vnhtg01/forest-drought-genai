"""Statistical and spatial validation metrics. All of them ignore NaN (sea) pixels."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

KM_PER_DEGREE = 111.2
CELL_KM_NS = 0.25 * KM_PER_DEGREE
CELL_KM_EW = 0.25 * KM_PER_DEGREE * np.cos(np.deg2rad(46.25))


def morans_i(maps: np.ndarray) -> np.ndarray:
    """Moran's I with queen contiguity for each map of shape (N, H, W)."""
    valid = ~np.isnan(maps)
    z = np.where(valid, maps - np.nanmean(maps, axis=(1, 2), keepdims=True), 0.0)
    num = np.zeros(len(maps))
    weight = np.zeros(len(maps))
    # Four shifts cover each unordered pair of neighbours once.
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a, b = _shifted(z, dy, dx)
        va, vb = _shifted(valid, dy, dx)
        num += (a * b).sum(axis=(1, 2))
        weight += (va & vb).sum(axis=(1, 2))
    var = (z**2).sum(axis=(1, 2)) / valid.sum(axis=(1, 2))
    return num / weight / np.where(var > 0, var, np.nan)


def variogram(maps: np.ndarray, max_lag: int = 20, axis: str = "ew") -> np.ndarray:
    """Semivariance averaged over maps for lags of 1..max_lag cells, east-west or north-south."""
    out = []
    for k in range(1, max_lag + 1):
        a, b = _shifted(maps, 0, k) if axis == "ew" else _shifted(maps, k, 0)
        out.append(0.5 * np.nanmean((a - b) ** 2))
    return np.array(out)


def _shifted(x: np.ndarray, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = x.shape[-2:]
    if dx >= 0:
        return x[:, : h - dy, : w - dx], x[:, dy:, dx:]
    return x[:, : h - dy, -dx:], x[:, dy:, : w + dx]


def nearest_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMSE from each map in ``a`` to its closest map in ``b`` (land pixels only)."""
    land = ~np.isnan(b).any(axis=0)
    return cdist(a[:, land], b[:, land]).min(axis=1) / np.sqrt(land.sum())


def compare(real: np.ndarray, generated: np.ndarray) -> dict[str, float]:
    """Distances between two sets of drought-code maps, in physical units."""
    r, g = real[~np.isnan(real)], generated[~np.isnan(generated)]
    vario_err = []
    for axis in ("ew", "ns"):
        vr, vg = variogram(real, axis=axis), variogram(generated, axis=axis)
        vario_err.append(np.mean(np.abs(vg / vr - 1)))
    return {
        "ks": float(stats.ks_2samp(r, g).statistic),
        "w1_pixel": float(stats.wasserstein_distance(r, g)),
        "w1_map_mean": float(
            stats.wasserstein_distance(np.nanmean(real, axis=(1, 2)), np.nanmean(generated, axis=(1, 2)))
        ),
        "mean": float(g.mean()),
        "std": float(g.std()),
        "p95": float(np.percentile(g, 95)),
        "p99": float(np.percentile(g, 99)),
        "morans_i": float(np.nanmean(morans_i(generated))),
        "variogram_error": float(np.mean(vario_err)),
    }
