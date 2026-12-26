import numpy as np
import pytest
import torch

from drought_genai import metrics
from drought_genai.cli import generate, land_tensor, save_checkpoint
from drought_genai.data import BoxCoxScaler, from_tensor, to_tensor
from drought_genai.models import DDPM, VAE, Critic, Generator, PCAGaussian, UNet, gradient_penalty

H, W = 43, 63


@pytest.fixture
def maps():
    """Smooth, positive, skewed fields with a sea corner and some exact zeros."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:H, 0:W] / 20
    phase, level = rng.uniform(0, 6, (40, 1, 1)), rng.gamma(2, 80, (40, 1, 1))
    out = np.clip(level * (1.2 + np.sin(x + phase) + np.cos(y + phase)), 0, None)
    out[:, :8, :10] = np.nan
    return out.astype(np.float32)


@pytest.fixture
def land(maps):
    return ~np.isnan(maps[0])


def test_scaler_roundtrip(maps):
    maps[0, 20, 20] = 0.0
    scaler = BoxCoxScaler.fit(maps)
    z = scaler.transform(maps)
    assert abs(np.nanmean(z)) < 1e-2 and abs(np.nanstd(z) - 1) < 1e-2
    np.testing.assert_allclose(scaler.inverse(z), maps, atol=0.05)


def test_inverse_is_physical_for_any_model_output(maps):
    out = BoxCoxScaler.fit(maps).inverse(np.linspace(-50, 5, 200))
    assert np.isfinite(out).all() and (out >= 0).all()


def test_tensor_roundtrip_restores_sea(maps, land):
    scaler = BoxCoxScaler.fit(maps)
    x = to_tensor(scaler.transform(maps))
    assert x.shape == (40, 1, 48, 64) and not x.isnan().any()
    back = from_tensor(x, scaler, land)
    np.testing.assert_allclose(back, maps, rtol=1e-3, atol=0.05)


def test_morans_i_smooth_versus_noise(maps):
    noise = np.random.default_rng(1).standard_normal(maps.shape)
    noise[np.isnan(maps)] = np.nan
    assert metrics.morans_i(maps).min() > 0.9
    assert abs(metrics.morans_i(noise).mean()) < 0.02


def test_morans_i_matches_definition():
    z = np.random.default_rng(2).standard_normal((5, 6))
    z[1, 2] = np.nan
    c = z - np.nanmean(z)
    num = w = 0
    for i in range(5):
        for j in range(6):
            for ni in range(max(i - 1, 0), min(i + 2, 5)):
                for nj in range(max(j - 1, 0), min(j + 2, 6)):
                    if (ni, nj) != (i, j) and not np.isnan(c[i, j] * c[ni, nj]):
                        num, w = num + c[i, j] * c[ni, nj], w + 1
    expected = num / w / np.nanmean(c**2)
    assert metrics.morans_i(z[None])[0] == pytest.approx(expected)


def test_variogram_of_white_noise_is_its_variance():
    x = np.random.default_rng(3).normal(0, 2, (50, H, W))
    np.testing.assert_allclose(metrics.variogram(x), 4, rtol=0.05)


def test_compare_identical_sets_is_zero(maps):
    row = metrics.compare(maps, maps)
    assert row["ks"] == row["w1_pixel"] == row["w1_map_mean"] == row["variogram_error"] == 0


def test_pca_gaussian_reproduces_mean(maps, land):
    z = BoxCoxScaler.fit(maps).transform(maps)
    s = PCAGaussian().fit(z).sample(4000)
    assert np.isnan(s[:, ~land]).all()
    np.testing.assert_allclose(s[:, land].mean(0), z[:, land].mean(0), atol=0.1)


def test_unet_rejects_unpadded_maps():
    with pytest.raises(ValueError, match="multiple of 8"):
        UNet(16)(torch.zeros(1, 1, H, W), torch.zeros(1))


def test_resized_output_cannot_fit_white_noise():
    """The bug of the first DDPM: a 40x56 output stretched to 43x63 has an MSE floor of 0.173."""
    basis = torch.nn.functional.interpolate(
        torch.eye(40 * 56).view(-1, 1, 40, 56), size=(H, W), mode="bilinear", align_corners=False
    ).flatten(1)
    q, _ = torch.linalg.qr(basis.T)
    noise = torch.randn(64, H * W)
    best = noise @ q @ q.T
    assert ((noise - best) ** 2).mean().item() == pytest.approx(1 - 2240 / 2709, abs=0.01)


def test_losses_backpropagate(maps, land):
    x, mask = to_tensor(BoxCoxScaler.fit(maps).transform(maps))[:4], land_tensor(land)
    for loss in (VAE(8, 8).loss(x, mask, 0.05), DDPM(mask, 16, 10).loss(x)):
        loss.backward()
        assert torch.isfinite(loss)
    fake = Generator(mask, 8, 8)(torch.randn(4, 8))
    assert (fake[..., mask[0, 0] == 0] == 0).all()
    assert torch.isfinite(gradient_penalty(Critic(8), x, fake.detach()))


def test_checkpoint_is_enough_to_sample(maps, land, tmp_path):
    cfg = {"width": 16, "timesteps": 5}
    path = tmp_path / "ddpm.pt"
    save_checkpoint(path, "ddpm", DDPM(land_tensor(land), 16, 5), BoxCoxScaler.fit(maps), land, [0.0], cfg)
    a, b = generate(path, 3, seed=1), generate(path, 3, seed=1)
    assert a.shape == (3, H, W) and np.isnan(a[:, ~land]).all() and np.nanmin(a) >= 0
    np.testing.assert_array_equal(a, b)


def test_ddpm_keeps_the_sea_at_its_training_value(land):
    model = DDPM(land_tensor(land), 16, 5)
    torch.nn.init.normal_(model.net.out[-1].weight)
    out = model.sample(2)
    assert (out[..., land_tensor(land)[0, 0] == 0] == 0).all()
