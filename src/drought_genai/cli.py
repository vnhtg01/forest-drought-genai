"""Command line: ``drought-genai train | sample | evaluate``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from . import metrics
from .data import PADDED_SHAPE, BoxCoxScaler, from_tensor, load_maps, to_tensor
from .models import DDPM, VAE, Generator, PCAGaussian
from .train import TRAINERS

NAMES = {"pca": "PCA-Gaussian", "vae": "VAE", "wgan": "WGAN-GP", "ddpm": "DDPM"}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def land_tensor(land: np.ndarray) -> torch.Tensor:
    out = torch.zeros(1, 1, *PADDED_SHAPE)
    out[..., : land.shape[0], : land.shape[1]] = torch.from_numpy(land).float()
    return out


def save_checkpoint(path: Path, name: str, model, scaler, land, history, cfg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "name": name,
            "cfg": cfg,
            "state": model.state_dict(),
            "scaler": scaler.to_dict(),
            "land": torch.from_numpy(land),
            "history": history,
        },
        path,
    )


def load_checkpoint(path: str | Path):
    """Return (model, scaler, land, checkpoint). A checkpoint is enough to sample: no data needed."""
    ckpt = torch.load(path, map_location=device(), weights_only=True)
    cfg, land = ckpt["cfg"], ckpt["land"].cpu().numpy()
    if ckpt["name"] == "vae":
        model = VAE(cfg["latent"], cfg["width"])
    elif ckpt["name"] == "wgan":
        model = Generator(land_tensor(land), cfg["latent"], cfg["width"])
    else:
        model = DDPM(land_tensor(land), cfg["width"], cfg["timesteps"])
    model.load_state_dict(ckpt["state"])
    return model.to(device()).eval(), BoxCoxScaler(**ckpt["scaler"]), land, ckpt


def generate(path: str | Path, n: int, seed: int = 0, batch: int = 128) -> np.ndarray:
    """Draw n drought-code maps (n, 43, 63) from a checkpoint, NaN over the sea."""
    model, scaler, land, _ = load_checkpoint(path)
    torch.manual_seed(seed)
    parts = [model.sample(min(batch, n - i)) for i in range(0, n, batch)]
    return from_tensor(torch.cat(parts), scaler, land)


def cmd_train(args, cfg) -> None:
    data = load_maps(cfg["data"])
    train = data.select(cfg["split"]["train"])
    scaler = BoxCoxScaler.fit(train)
    x = to_tensor(scaler.transform(train)).to(device())
    land = land_tensor(data.land).to(device())
    for name in TRAINERS if args.model == "all" else [args.model]:
        torch.manual_seed(cfg["seed"])
        model, history = TRAINERS[name](x, land, cfg[name])
        path = Path(args.out) / f"{name}.pt"
        save_checkpoint(path, name, model, scaler, data.land, history, cfg[name])
        print("saved", path)


def cmd_sample(args, cfg) -> None:
    maps = generate(args.checkpoint, args.n, args.seed)
    np.save(args.out, maps)
    print(f"{args.out}: {maps.shape}, drought code {np.nanmin(maps):.0f} to {np.nanmax(maps):.0f}")


def cmd_evaluate(args, cfg) -> None:
    data = load_maps(cfg["data"])
    train = data.select(cfg["split"]["train"])
    n = cfg["evaluation"]["n_samples"]
    rng = np.random.default_rng(cfg["seed"])

    # Real training days are the reference: they show how much two sets of real years differ.
    sets = {"Real training years": train[rng.choice(len(train), n, replace=False)]}
    scaler = BoxCoxScaler.fit(train)
    sets[NAMES["pca"]] = scaler.inverse(PCAGaussian().fit(scaler.transform(train)).sample(n))
    for name in TRAINERS:
        path = Path(args.checkpoints) / f"{name}.pt"
        if path.exists():
            sets[NAMES[name]] = generate(path, n, cfg["seed"])

    def nearest(maps: np.ndarray) -> float:
        """Median distance to the closest training map: near 0 would mean copying."""
        return float(np.median(metrics.nearest_distance(maps, train)))

    copying = {name: nearest(maps) for name, maps in sets.items() if name != "Real training years"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "samples.npz", **{k: v.astype(np.float16) for k, v in sets.items()})
    results = {}
    for split, years in cfg["split"].items():
        real = data.select(years)
        rows = {f"Real {split} years": metrics.compare(real, real)}
        if split != "train":
            rows[f"Real {split} years"]["nearest_train"] = nearest(real)
        for name, maps in sets.items():
            rows[name] = metrics.compare(real, maps)
            if name in copying:
                rows[name]["nearest_train"] = copying[name]
        results[split] = rows
        print(f"\nCompared with the {split} years {years}\n{markdown_table(rows)}")
    (out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


def markdown_table(rows: dict[str, dict[str, float]]) -> str:
    cols = list(list(rows.values())[-1])
    lines = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, row in rows.items():
        cells = [f"{row[c]:.3g}" if c in row else "" for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="drought-genai", description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("train", help="train one model or all of them")
    p.add_argument("model", choices=[*TRAINERS, "all"])
    p.add_argument("--out", default="checkpoints")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("sample", help="generate maps from a checkpoint")
    p.add_argument("checkpoint")
    p.add_argument("-n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="samples.npy")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("evaluate", help="compare every checkpoint with real years")
    p.add_argument("--checkpoints", default="checkpoints")
    p.add_argument("--out", default="results")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    args.func(args, cfg)


if __name__ == "__main__":
    main()
