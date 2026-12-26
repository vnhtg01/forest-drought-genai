"""PCA-Gaussian baseline, VAE, WGAN-GP and DDPM. Networks work on (N, 1, 48, 64) tensors."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class PCAGaussian:
    """Independent Gaussians on the leading principal components: the baseline to beat."""

    def __init__(self, explained: float = 0.99):
        self.explained = explained

    def fit(self, z: np.ndarray) -> PCAGaussian:
        """Fit on transformed maps (N, H, W) with NaN sea."""
        self.land = ~np.isnan(z).any(axis=0)
        x = z[:, self.land].astype(np.float64)
        self.mean = x.mean(axis=0)
        eigval, eigvec = np.linalg.eigh(np.cov(x - self.mean, rowvar=False))
        eigval, eigvec = eigval[::-1], eigvec[:, ::-1]
        share = np.cumsum(eigval) / eigval.sum()
        self.k = int(np.searchsorted(share, self.explained)) + 1
        self.basis = eigvec[:, : self.k] * np.sqrt(eigval[: self.k])
        return self

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        coef = np.random.default_rng(seed).standard_normal((n, self.k))
        out = np.full((n, *self.land.shape), np.nan, dtype=np.float32)
        out[:, self.land] = self.mean + coef @ self.basis.T
        return out


def _down(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))


def _up(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2), nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()
    )


class VAE(nn.Module):
    def __init__(self, latent: int = 32, width: int = 32):
        super().__init__()
        self.latent = latent
        c = [width, 2 * width, 4 * width, 4 * width]
        self.enc = nn.Sequential(_down(1, c[0]), _down(c[0], c[1]), _down(c[1], c[2]), nn.Flatten())
        self.to_stats = nn.Linear(c[2] * 6 * 8, 2 * latent)
        self.from_z = nn.Linear(latent, c[2] * 6 * 8)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (c[2], 6, 8)),
            _up(c[2], c[1]),
            _up(c[1], c[0]),
            _up(c[0], c[0]),
            nn.Conv2d(c[0], 1, 3, padding=1),
        )

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(self.from_z(z))

    def loss(self, x: torch.Tensor, land: torch.Tensor, beta: float) -> torch.Tensor:
        """Masked MSE + beta * KL, both divided by the number of land pixels."""
        mu, logvar = self.to_stats(self.enc(x)).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        mse = masked_mse(self.decode(z), x, land)
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(1).mean()
        return mse + beta * kl / land.sum()

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return self.decode(torch.randn(n, self.latent, device=self.from_z.weight.device))


class Generator(nn.Module):
    def __init__(self, land: torch.Tensor, latent: int = 64, width: int = 48):
        super().__init__()
        self.latent = latent
        self.register_buffer("land", land.float())
        self.net = nn.Sequential(
            nn.Linear(latent, 4 * width * 6 * 8),
            nn.Unflatten(1, (4 * width, 6, 8)),
            nn.ReLU(),
            _up(4 * width, 2 * width),
            _up(2 * width, width),
            _up(width, width),
            nn.Conv2d(width, 1, 3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Sea is forced to the same constant as in the data, so the critic cannot use it.
        return self.net(z) * self.land

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        return self(torch.randn(n, self.latent, device=self.land.device))


class Critic(nn.Module):
    """No batch norm: the gradient penalty is defined sample by sample."""

    def __init__(self, width: int = 48):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(w, 2 * w, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(2 * w, 4 * w, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(4 * w * 6 * 8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(len(real), 1, 1, 1, device=real.device)
    x = (eps * real + (1 - eps) * fake).requires_grad_(True)
    (grad,) = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
    return ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()


class ResBlock(nn.Module):
    def __init__(self, i: int, o: int, t_dim: int):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, i), nn.Conv2d(i, o, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, o), nn.Conv2d(o, o, 3, padding=1)
        self.time = nn.Linear(t_dim, o)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x))) + self.time(t)[:, :, None, None]
        return self.conv2(F.silu(self.norm2(h))) + self.skip(x)


class UNet(nn.Module):
    """Small U-Net. Input height and width must be multiples of 8.

    ``resize_output=True`` reproduces the bug of the first version of this project, for the
    ablation only: it accepts any size, loses the odd rows and columns in the pooling layers and
    stretches the prediction back with a bilinear interpolation.
    """

    def __init__(self, width: int = 32, resize_output: bool = False):
        super().__init__()
        w, t = width, 4 * width
        self.width, self.resize_output = width, resize_output
        self.time = nn.Sequential(nn.Linear(width, t), nn.SiLU(), nn.Linear(t, t), nn.SiLU())
        self.stem = nn.Conv2d(1, w, 3, padding=1)
        self.d1, self.d2, self.d3 = ResBlock(w, w, t), ResBlock(w, 2 * w, t), ResBlock(2 * w, 4 * w, t)
        self.mid = ResBlock(4 * w, 4 * w, t)
        self.u3, self.u2, self.u1 = ResBlock(8 * w, 2 * w, t), ResBlock(4 * w, w, t), ResBlock(2 * w, w, t)
        self.out = nn.Sequential(nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        if not self.resize_output and (size[0] % 8 or size[1] % 8):
            raise ValueError(f"UNet input must be a multiple of 8, got {tuple(size)}: pad it first")
        freq = torch.exp(-math.log(1e4) * torch.arange(self.width // 2, device=x.device) / (self.width // 2))
        angle = 1000 * t[:, None] * freq[None]
        emb = self.time(torch.cat([angle.sin(), angle.cos()], dim=1))
        h1 = self.d1(self.stem(x), emb)
        h2 = self.d2(F.avg_pool2d(h1, 2), emb)
        h3 = self.d3(F.avg_pool2d(h2, 2), emb)
        h = self.mid(F.avg_pool2d(h3, 2), emb)
        for block, skip in ((self.u3, h3), (self.u2, h2), (self.u1, h1)):
            h = F.interpolate(h, scale_factor=2)
            h = block(torch.cat([h, skip[..., : h.shape[-2], : h.shape[-1]]], dim=1), emb)
        h = self.out(h)
        if h.shape[-2:] != size:
            h = F.interpolate(h, size=size, mode="bilinear", align_corners=False)
        return h


class DDPM(nn.Module):
    """Denoising diffusion with a cosine schedule and v-prediction (Salimans & Ho, 2022)."""

    def __init__(self, land: torch.Tensor, width: int = 32, steps: int = 200):
        super().__init__()
        self.net, self.steps = UNet(width), steps
        s = torch.arange(steps + 1) / steps
        f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        self.register_buffer("land", land.float())
        self.register_buffer("betas", betas)
        self.register_buffer("abar", torch.cumprod(1 - betas, 0))

    def loss(self, x0: torch.Tensor) -> torch.Tensor:
        t = torch.randint(self.steps, (len(x0),), device=x0.device)
        a = self.abar[t].sqrt()[:, None, None, None]
        s = (1 - self.abar[t]).sqrt()[:, None, None, None]
        noise = torch.randn_like(x0)
        pred = self.net(a * x0 + s * noise, t / self.steps)
        return masked_mse(pred, a * noise - s * x0, self.land)

    @torch.no_grad()
    def sample(self, n: int, clip: float = 3.5, trace: list | None = None) -> torch.Tensor:
        """Ancestral sampling. ``trace`` collects the noisy state after every step."""
        dev = self.betas.device
        x = torch.randn(n, 1, 48, 64, device=dev)
        for i in reversed(range(self.steps)):
            a, s = self.abar[i].sqrt(), (1 - self.abar[i]).sqrt()
            v = self.net(x, torch.full((n,), i / self.steps, device=dev))
            # The loss ignores the sea, so the network's output there is arbitrary: without this
            # mask it leaks into the land pixels step after step.
            x0 = (a * x - s * v).clamp(-clip, clip) * self.land
            prev = self.abar[i - 1] if i else torch.ones((), device=dev)
            beta = self.betas[i]
            mean = (prev.sqrt() * beta * x0 + (1 - beta).sqrt() * (1 - prev) * x) / (1 - self.abar[i])
            var = beta * (1 - prev) / (1 - self.abar[i])
            x = mean + var.sqrt() * torch.randn_like(x) if i else mean
            if trace is not None:
                trace.append(x.cpu())
        return x


def masked_mse(pred: torch.Tensor, target: torch.Tensor, land: torch.Tensor) -> torch.Tensor:
    """MSE over land pixels only; ``land`` is a (1, 1, 48, 64) tensor of 0 and 1."""
    return ((pred - target) ** 2 * land).sum() / (land.sum() * len(pred))
