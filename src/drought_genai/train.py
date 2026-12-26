"""Training loops. Every function returns a trained network and its loss history."""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .models import DDPM, VAE, Critic, Generator, gradient_penalty

Batch = Callable[[], torch.Tensor]


def make_batch(x: torch.Tensor, size: int) -> Batch:
    return lambda: x[torch.randint(len(x), (size,), device=x.device)]


def train_vae(x: torch.Tensor, land: torch.Tensor, cfg: dict) -> tuple[nn.Module, list[float]]:
    model = VAE(cfg["latent"], cfg["width"]).to(x.device)
    opt = torch.optim.Adam(model.parameters(), cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])
    batch, history = make_batch(x, cfg["batch_size"]), []
    for step in range(cfg["steps"]):
        loss = model.loss(batch(), land, cfg["beta"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
        log("vae", step, history)
    return model.eval(), history


def train_wgan(x: torch.Tensor, land: torch.Tensor, cfg: dict) -> tuple[nn.Module, list[float]]:
    """History holds the critic's estimate of the Wasserstein distance."""
    gen = Generator(land, cfg["latent"], cfg["width"]).to(x.device)
    critic = Critic(cfg["width"]).to(x.device)
    opt_g = torch.optim.Adam(gen.parameters(), cfg["lr"], betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), cfg["lr"], betas=(0.0, 0.9))
    batch, n, history = make_batch(x, cfg["batch_size"]), cfg["batch_size"], []
    for step in range(cfg["steps"]):
        for _ in range(cfg["n_critic"]):
            real = batch()
            fake = gen(torch.randn(n, cfg["latent"], device=x.device)).detach()
            distance = critic(real).mean() - critic(fake).mean()
            loss = -distance + cfg["gp_weight"] * gradient_penalty(critic, real, fake)
            opt_c.zero_grad()
            loss.backward()
            opt_c.step()
        loss_g = -critic(gen(torch.randn(n, cfg["latent"], device=x.device))).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        history.append(distance.item())
        log("wgan", step, history)
    return gen.eval(), history


def train_ddpm(x: torch.Tensor, land: torch.Tensor, cfg: dict) -> tuple[nn.Module, list[float]]:
    model = DDPM(land, cfg["width"], cfg["timesteps"]).to(x.device)
    ema = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])
    batch, history = make_batch(x, cfg["batch_size"]), []
    for step in range(cfg["steps"]):
        loss = model.loss(batch())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        decay = min(cfg["ema"], (step + 1) / (step + 10))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
                p_ema.lerp_(p, 1 - decay)
        history.append(loss.item())
        log("ddpm", step, history)
    return ema.eval(), history


TRAINERS = {"vae": train_vae, "wgan": train_wgan, "ddpm": train_ddpm}


def log(name: str, step: int, history: list[float], every: int = 250) -> None:
    if (step + 1) % every == 0:
        print(f"[{name}] step {step + 1:5d}  loss {np.mean(history[-every:]):.4f}", flush=True)
