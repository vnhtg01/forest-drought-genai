# Generating drought maps with VAE, WGAN-GP and diffusion

[![CI](https://github.com/USERNAME/forest-drought-genai/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/forest-drought-genai/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Ten years of drought are a short record for anyone who has to plan for wildfires or price the insurance of
forests. This project trains three generative models on daily maps of the **drought code**, the
fire-weather index that tracks how dry the deep soil layers are, and tests whether the maps they draw have
the statistics and the spatial structure of real ones.

![Real and generated drought maps](assets/hero.png)

## Results

Trained on 2016-2022, compared with two years that no model has seen (2024-2025), 731 maps each:


|                         | KS distance ↓ | Wasserstein distance ↓ | 99th percentile | Moran's I | Variogram error ↓ |
| ------------------------- | ---------------- | ------------------------- | ----------------- | ----------- | -------------------- |
| **Real test years**     | 0              | 0                       | 788             | 0.865     | 0                  |
| *Real training years*   | *0.089*        | *32.1*                  | *829*           | *0.874*   | *15%*              |
| PCA-Gaussian (baseline) | 0.105          | 34.7                    | 1090            | 0.869     | 54%                |
| VAE                     | 0.093          | **24.4**                | 760             | 0.887     | 16%                |
| WGAN-GP                 | **0.076**      | 45.9                    | 916             | 0.866     | 44%                |
| DDPM                    | 0.120          | 31.3                    | 806             | 0.879     | **5%**             |

How to read it: the row *Real training years* shows how much two sets of real years differ from each other.
A gap of that size is climate, not model error.

- **The diffusion model has the best spatial structure.** Its variogram error is the lowest against the
  training, validation and test years alike, and its 99th percentile is the closest to the training data.
- **No model wins everywhere.** WGAN-GP has the lowest KS distance but exaggerates contrasts. The VAE has the
  lowest Wasserstein distance but smooths the maps: its variogram is about 28% off the training data.
- **The linear baseline is hard to dismiss.** Gaussian draws on principal components match ordinary days, and
  fail on the extremes.
- **The models do not copy.** The median distance from a DDPM map to its closest training map is 42 drought-code
  points, against 7 between two consecutive days and 62 for a real map of an unseen year.

![Statistical validation](assets/validation.png)

<details>
<summary>Maps from every model</summary>

![Maps from every model](assets/models.png)

</details>

## From noise to drought

![Denoising animation](assets/denoising.gif)

## The bug that looked like a lack of compute

In the first version of this project, the diffusion model produced only checkerboard noise after 500 epochs, and
we blamed the GPU budget. The cause was one line. The U-Net dropped the odd rows and columns of the 43 x 63 maps
while pooling, then stretched its 40 x 56 output back with a bilinear interpolation.

The network has to predict white noise, which has 43 x 63 = 2709 independent values. A stretched 40 x 56 output
only has 2240 degrees of freedom, so the loss can never go below 1 - 2240 / 2709 = **0.173**. Our loss was stuck
near 0.20. Padding the maps to 48 x 64 removes the limit:

![Before and after the fix](assets/ablation.png)

(Same small network and schedule in both runs, 1500 steps; `scripts/ablation_output_resize.py`.)

The rewrite had a bug of its own. Its loss ignores the sea, so the network's output there is arbitrary, and during
sampling it leaked into the land pixels and made the maps far too dry. Holding the sea at its training value fixed
it without retraining. Both cases now have a test.

## Data

![Overview of the data](assets/data.png)

3653 daily maps from the [Copernicus Emergency Management Service](https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1),
2016 to 2025, on a 0.25° grid of 43 x 63 cells. The window covers France and parts of its neighbours. See
[data/README.md](data/README.md) to download it.

## Method

```mermaid
flowchart LR
    A[Daily maps<br/>43 x 63] --> B[Split by year<br/>train 2016-22, val 23, test 24-25]
    B --> C[Box-Cox and<br/>standardisation<br/>fitted on train]
    C --> D[VAE]
    C --> E[WGAN-GP]
    C --> F[DDPM]
    C --> G[PCA-Gaussian<br/>baseline]
    D & E & F & G --> H[Back to<br/>drought code]
    H --> I[Distribution, extremes,<br/>variogram, Moran's I,<br/>copy check]
```

- **Split by whole years.** Two consecutive days are almost identical, so a random split would leak the test set
  into the training set.
- **Land pixels only.** The sea is left out of the losses and of the metrics.
- **No p-values.** Neighbouring pixels are correlated and there are millions of them, so a KS test always rejects.
  The distances themselves are compared, with real years as the reference.

## Quick start

```bash
git clone https://github.com/vnhtg01/forest-drought-genai.git
cd forest-drought-genai
pip install -e ".[dev]"

# Generate 16 maps from the trained diffusion model (no data needed)
drought-genai sample checkpoints/ddpm.pt -n 16 --out samples.npy

# Reproduce everything (needs the data)
drought-genai train all
drought-genai evaluate
python scripts/ablation_output_resize.py
python -m drought_genai.plots

pytest
```

Training all three models takes about two hours on two CPU cores. All settings are in
[configs/default.yaml](configs/default.yaml).

```
src/drought_genai/   data.py  models.py  train.py  metrics.py  plots.py  cli.py
scripts/             ablation of the diffusion bug
tests/               13 tests, run by GitHub Actions
checkpoints/         trained VAE, WGAN-GP and DDPM (9 MB)
results/             metrics.json
```

## Limits

- Seven training years contain few independent droughts. These maps cannot support a 1-in-100-year return
  period or a regulatory capital calculation.
- One training run per model, on a small CPU budget. Small gaps in the table may not survive another seed.
- The VAE's KL weight was tuned on 2023; the two other models were not tuned.
- Maps are drawn independently: there is no season input and no continuity from one day to the next.

Next steps: condition the diffusion model on the month, generate sequences of days, and add temperature and rain.

## Authors

Charlotte Darga, Khac Vinh Tang and Linh Chi Vu. Started as a group project for the Generative AI course at
ENSAE ParisTech - Polytechnic Institut of Paris (April 2026), then rewritten, corrected and re-evaluated.

Code under the [MIT licence](LICENSE). Data: Copernicus Emergency Management Service, DOI
[10.24381/cds.0e89c522](https://doi.org/10.24381/cds.0e89c522). Borders: Natural Earth, public domain.

References: Kingma & Welling (2014), VAE; Gulrajani et al. (2017), WGAN-GP; Ho et al. (2020), DDPM;
Salimans & Ho (2022), v-prediction.
