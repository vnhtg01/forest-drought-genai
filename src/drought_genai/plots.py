"""Figures of the README. Run ``python -m drought_genai.plots`` after ``drought-genai evaluate``."""

from __future__ import annotations

import argparse
import json
from importlib import resources
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from . import metrics
from .cli import load_checkpoint
from .data import BoxCoxScaler, from_tensor, load_maps

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COLORS = {"PCA-Gaussian": "#257de0", "VAE": "#f47230", "WGAN-GP": "#00b894", "DDPM": "#6a4ce2"}
CMAP = LinearSegmentedColormap.from_list("drought", ["#fdf3e3", "#f9c784", "#ee8434", "#b5451b", "#5a1a0c"])
CMAP.set_bad("#e9eef2")
VMAX = 900
BORDERS = json.loads(resources.files(__package__).joinpath("borders.json").read_text())

plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def draw_map(ax, field: np.ndarray, title: str = "", **kwargs):
    """Draw one map, north up, with coastlines and borders."""
    kwargs = {"cmap": CMAP, "vmin": 0, "vmax": VMAX} | kwargs
    image = ax.imshow(field, extent=(-5.625, 10.125, 40.875, 51.625), origin="upper", **kwargs)
    ax.add_collection(LineCollection(BORDERS, colors="#3a3a3a", linewidths=0.5))
    ax.set(xlim=(-5.625, 10.125), ylim=(40.875, 51.625), xticks=[], yticks=[])
    ax.set_aspect(1 / np.cos(np.deg2rad(46.25)))
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=10, loc="center")
    return image


def by_quantile(maps: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Maps whose spatial mean sits at the given quantiles of the set."""
    order = np.argsort(np.nanmean(maps, axis=(1, 2)))
    return maps[order[(qs * (len(maps) - 1)).astype(int)]]


def map_grid(sets: dict[str, np.ndarray], path: Path, title: str) -> None:
    qs = np.array([0.1, 0.35, 0.6, 0.8, 0.95])
    labels = ["Wet day (10th pct.)", "35th", "60th", "80th", "Very dry day (95th)"]
    fig, axes = plt.subplots(
        len(sets), 5, figsize=(12.5, 2.25 * len(sets) + 0.6), layout="constrained", squeeze=False
    )
    for r, (name, maps) in enumerate(sets.items()):
        row = axes[r]
        for ax, field, label in zip(row, by_quantile(maps, qs), labels, strict=True):
            image = draw_map(ax, field, "" if r else label)
        row[0].set_ylabel(name, fontsize=11, color=INK)
    fig.colorbar(image, ax=axes, shrink=min(0.8, 1.6 / len(sets) + 0.2), label="Drought code", extend="max")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def data_overview(data, split: dict, path: Path) -> None:
    fig = plt.figure(figsize=(12.5, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1.35, 1])
    for k, year in enumerate([2017, 2020, 2022, 2024]):
        ax = fig.add_subplot(grid[0, k])
        day = np.datetime64(f"{year}-08-15")
        image = draw_map(ax, data.values[data.dates == day][0], f"15 August {year}")
    fig.colorbar(image, ax=fig.axes, shrink=0.85, label="Drought code", extend="max")
    ax = fig.add_subplot(grid[1, :])
    series = np.nanmean(data.values, axis=(1, 2))
    ax.plot(data.dates, series, color="#b5451b", lw=1.4)
    for name in ("val", "test"):
        a, b = min(split[name]), max(split[name]) + 1
        ax.axvspan(np.datetime64(f"{a}-01-01"), np.datetime64(f"{b}-01-01"), color="#eef1f4", zorder=0)
        ax.text(np.datetime64(f"{a}-01-20"), 520, {"val": "validation", "test": "test"}[name], color=MUTED)
    ax.text(np.datetime64("2016-01-20"), 520, "training", color=MUTED)
    ax.set(ylim=(0, 570), xlim=(data.dates[0], data.dates[-1]), title="Mean over land, daily")
    fig.suptitle("The data: ten years of daily maps", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def validation(real: np.ndarray, sets: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout="constrained")
    qs = np.linspace(1, 99.5, 200)
    lags = np.arange(1, 21) * metrics.CELL_KM_EW

    def lines(ax, x, func):
        for name, maps in sets.items():
            if name in COLORS:
                ax.plot(x, func(maps), color=COLORS[name], lw=2, label=name)
        ax.plot(x, func(sets["Real training years"]), color=MUTED, lw=2, ls=(0, (1, 1.5)))
        ax.plot(x, func(real), color=INK, lw=2, ls="--")
        ax.lines[-2].set_label("Real training years")
        ax.lines[-1].set_label("Real test years")

    lines(axes[0], qs, lambda m: np.nanpercentile(m.astype(np.float32), qs))
    axes[0].set(title="Pixel values", xlabel="Percentile", ylabel="Drought code")
    lines(axes[1], lags, lambda m: metrics.variogram(m) / 1e3)
    axes[1].set(title="Spatial variability", xlabel="East-west distance (km)", ylabel="Semivariance (x1000)")
    axes[1].set_ylim(0)
    order = np.linspace(0, 100, 101)
    lines(axes[2], order, lambda m: np.percentile(np.nanmean(m, axis=(1, 2)), order))
    axes[2].set(title="Whole-map mean", xlabel="Percentile of days", ylabel="Drought code")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
    fig.suptitle(
        "Do generated maps behave like real ones?", x=0.01, ha="left", fontsize=14, fontweight="bold"
    )
    fig.savefig(path)
    plt.close(fig)


def ablation(npz: Path, scaler: BoxCoxScaler, land: np.ndarray, path: Path) -> None:
    d = np.load(npz)
    fig = plt.figure(figsize=(12.5, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 1])
    ax = fig.add_subplot(grid[:, 0])
    floor = 1 - 2240 / 2709
    for key, name, color in [
        ("loss_resize", "Output stretched 40x56 to 43x63 (before)", "#f47230"),
        ("loss_pad", "Input padded to 48x64 (after)", "#257de0"),
    ]:
        y = np.convolve(d[key], np.ones(50) / 50, mode="valid")
        ax.plot(np.arange(len(y)) + 50, y, color=color, lw=2, label=name)
    ax.axhline(
        floor, color=INK, lw=1.2, ls="--", label=f"Theoretical floor of the stretched output: {floor:.3f}"
    )
    ax.set(ylim=(0, 0.5), xlabel="Training step", title="Noise-prediction MSE")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for r, (key, name) in enumerate([("maps_resize", "Before"), ("maps_pad", "After")]):
        z = np.where(land, d[key], np.nan)
        for c in range(3):
            draw = fig.add_subplot(grid[r, c + 1])
            draw_map(draw, scaler.inverse(z[c]))
            if c == 0:
                draw.set_ylabel(name, color=INK)
    fig.suptitle(
        "One line of code kept the first diffusion model from learning",
        x=0.01, ha="left", fontsize=14, fontweight="bold",
    )  # fmt: skip
    fig.savefig(path)
    plt.close(fig)


def denoising_gif(checkpoint: Path, path: Path, seed: int = 3) -> None:
    model, scaler, land, _ = load_checkpoint(checkpoint)
    torch.manual_seed(seed)
    trace: list[torch.Tensor] = []
    model.sample(8, trace=trace)
    steps = [*range(0, len(trace), 5), *[len(trace) - 1] * 15]
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.6), layout="constrained")
    images = [draw_map(ax, np.where(land, 0.0, np.nan)) for ax in axes.flat]
    title = fig.suptitle(" ", fontsize=12, fontweight="bold")

    def update(k: int):
        for image, field in zip(images, from_tensor(trace[steps[k]], scaler, land), strict=True):
            image.set_data(field)
        title.set_text(f"Denoising step {steps[k] + 1} / {len(trace)}")
        return images

    FuncAnimation(fig, update, frames=len(steps)).save(path, PillowWriter(fps=10), dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="assets")
    args = parser.parse_args()
    cfg, out = yaml.safe_load(Path(args.config).read_text()), Path(args.out)
    out.mkdir(exist_ok=True)
    data = load_maps(cfg["data"])
    train, real = data.select(cfg["split"]["train"]), data.select(cfg["split"]["test"])
    with np.load("results/samples.npz") as f:
        sets = {name: f[name].astype(np.float32) for name in f.files}

    data_overview(data, cfg["split"], out / "data.png")
    map_grid(
        {"Real": real, "DDPM": sets["DDPM"]},
        out / "hero.png",
        "Real drought maps (2024-2025) and maps drawn by the diffusion model",
    )
    models = {k: v for k, v in sets.items() if k in COLORS}
    map_grid({"Real": real} | models, out / "models.png", "Same dryness level, one row per model")
    validation(real, sets, out / "validation.png")
    npz = Path("results/ablation_output_resize.npz")
    if npz.exists():
        ablation(npz, BoxCoxScaler.fit(train), data.land, out / "ablation.png")
    denoising_gif(Path("checkpoints/ddpm.pt"), out / "denoising.gif")


if __name__ == "__main__":
    main()
