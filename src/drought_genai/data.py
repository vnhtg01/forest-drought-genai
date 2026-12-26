"""Loading, splitting and transforming the Copernicus drought-code maps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from scipy import stats

EPSILON = 1e-3  # shift applied before Box-Cox: the drought code is exactly 0 on soaked soil
PADDED_SHAPE = (48, 64)  # 43 x 63 maps are padded to a multiple of 16


@dataclass
class DroughtMaps:
    """Daily maps, shape (day, lat, lon). Row 0 is the northern edge; sea pixels are NaN."""

    values: np.ndarray
    years: np.ndarray
    dates: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def land(self) -> np.ndarray:
        return ~np.isnan(self.values).any(axis=0)

    def select(self, years: list[int]) -> np.ndarray:
        """Maps belonging to the given calendar years."""
        return self.values[np.isin(self.years, years)]


def load_maps(path: str | Path) -> DroughtMaps:
    """Read the EWDS NetCDF file (variable ``drtcode``)."""
    with xr.open_dataset(path) as ds:
        da = ds["drtcode"].sortby("latitude", ascending=False).sortby("longitude")
        time = da["valid_time"]
        return DroughtMaps(
            values=da.values.astype(np.float32),
            years=time.dt.year.values,
            dates=time.values.astype("datetime64[D]"),
            lat=da["latitude"].values,
            lon=da["longitude"].values,
        )


@dataclass
class BoxCoxScaler:
    """Box-Cox followed by standardisation, fitted on the land pixels of the training years."""

    lam: float
    mean: float
    std: float

    @classmethod
    def fit(cls, maps: np.ndarray, max_values: int = 500_000, seed: int = 0) -> BoxCoxScaler:
        x = maps[~np.isnan(maps)].astype(np.float64) + EPSILON
        sample = x
        if x.size > max_values:
            sample = np.random.default_rng(seed).choice(x, max_values, replace=False)
        lam = float(stats.boxcox_normmax(sample, method="mle"))
        y = (x**lam - 1) / lam
        return cls(lam, float(y.mean()), float(y.std()))

    def transform(self, maps: np.ndarray) -> np.ndarray:
        y = ((maps.astype(np.float64) + EPSILON) ** self.lam - 1) / self.lam
        return ((y - self.mean) / self.std).astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        base = self.lam * (z.astype(np.float64) * self.std + self.mean) + 1
        x = np.clip(base, 0, None) ** (1 / self.lam) - EPSILON
        return np.clip(x, 0, None).astype(np.float32)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def pad(x: torch.Tensor) -> torch.Tensor:
    """Zero-pad (..., H, W) on the bottom and right to PADDED_SHAPE."""
    h, w = x.shape[-2:]
    return torch.nn.functional.pad(x, (0, PADDED_SHAPE[1] - w, 0, PADDED_SHAPE[0] - h))


def to_tensor(z: np.ndarray) -> torch.Tensor:
    """Transformed maps (N, H, W) with NaN sea -> padded tensor (N, 1, 48, 64) with sea at 0."""
    return pad(torch.from_numpy(np.nan_to_num(z, nan=0.0)).float().unsqueeze(1))


def from_tensor(x: torch.Tensor, scaler: BoxCoxScaler, land: np.ndarray) -> np.ndarray:
    """Model output -> drought-code maps (N, H, W) with NaN over the sea."""
    h, w = land.shape
    maps = scaler.inverse(x[:, 0, :h, :w].cpu().numpy())
    maps[:, ~land] = np.nan
    return maps
