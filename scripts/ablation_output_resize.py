"""Why the first DDPM of this project only produced noise.

Its U-Net took 43 x 63 maps, dropped the odd rows and columns while pooling, produced a 40 x 56
prediction and stretched it to 43 x 63 with a bilinear interpolation. The target is white noise with
43 * 63 = 2709 independent pixels, while the stretched output only spans 40 * 56 = 2240 dimensions,
so the MSE cannot go below 1 - 2240 / 2709 = 0.173 whatever the training time.

This script trains the same network twice (epsilon-prediction, linear schedule, 500 steps, as in the
first version), with and without the stretch, and saves losses and samples.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from drought_genai.data import BoxCoxScaler, load_maps, pad, to_tensor
from drought_genai.models import UNet

T = 500


def run(x: torch.Tensor, resize: bool, steps: int) -> tuple[list[float], np.ndarray]:
    torch.manual_seed(0)
    x = x[..., :43, :63] if resize else x
    net = UNet(32, resize_output=resize).to(x.device)
    opt = torch.optim.Adam(net.parameters(), 5e-4)
    betas = torch.linspace(1e-4, 0.02, T, device=x.device)
    abar = torch.cumprod(1 - betas, 0)
    losses = []
    for step in range(steps):
        x0 = x[torch.randint(len(x), (32,), device=x.device)]
        t = torch.randint(T, (32,), device=x.device)
        a = abar[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(x0)
        pred = net(a.sqrt() * x0 + (1 - a).sqrt() * noise, t / T)
        loss = F.mse_loss(pred[..., :43, :63], noise[..., :43, :63])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 250 == 0:
            print(f"resize={resize} step {step + 1} loss {np.mean(losses[-250:]):.4f}", flush=True)

    net.eval()
    with torch.no_grad():
        s = torch.randn(4, *x.shape[1:], device=x.device)
        for i in reversed(range(T)):
            eps = net(s, torch.full((4,), i / T, device=x.device))
            s = (s - betas[i] / (1 - abar[i]).sqrt() * eps) / (1 - betas[i]).sqrt()
            if i:
                s = s + betas[i].sqrt() * torch.randn_like(s)
    return losses, pad(s[..., :43, :63]).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--out", default="results/ablation_output_resize.npz")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    data = load_maps(cfg["data"])
    train = data.select(cfg["split"]["train"])
    scaler = BoxCoxScaler.fit(train)
    x = to_tensor(scaler.transform(train)).to("cuda" if torch.cuda.is_available() else "cpu")
    loss_resize, maps_resize = run(x, True, args.steps)
    loss_pad, maps_pad = run(x, False, args.steps)
    np.savez_compressed(
        args.out,
        loss_resize=loss_resize,
        loss_pad=loss_pad,
        maps_resize=maps_resize[:, 0, :43, :63],
        maps_pad=maps_pad[:, 0, :43, :63],
    )


if __name__ == "__main__":
    main()
