# Bayesian Digit Demixing

**Recover overlapping digits from noisy, incomplete observations.**

Convolutional VAE + class-conditioned priors + MALA posterior sampling

<img src="results/figures/readme_hero_case_vae_27.png" width="760" alt="A partially observed MNIST mixture and its two reconstructions under the class-conditioned prior.">

*Held-out 2 + 7 mixture · 50% random mask · middle-ranked case by reconstruction error among 100 mixtures.*

## Results

Digit classes are given at inference. The benchmark compares six digit pairs under four observation masks.

| Comparison | Posterior-mean reconstruction MSE |
| --- | --- |
| Independent class priors vs. standard normal | **30–68% lower** across all 24 settings |
| Class priors coupled by optimal transport vs. independent class priors | **4% lower to 8% higher** |

<img src="results/figures/readme_uncertainty_case_vae_27.png" width="760" alt="Posterior standard deviation and actual reconstruction error for the same held-out mixture.">

| Uncertainty diagnostic | Result |
| --- | --- |
| Pixelwise posterior spread vs. absolute error | **0.69–0.76** Pearson correlation |
| Empirical coverage of nominal 90% intervals on ink pixels | **36–52%** |

## How it works

A VAE decodes each latent code $z_i$ into a digit. The sampler matches their sum on the observed pixels indicated by $M$.

```math
p(z_1,z_2 \mid y,M) \propto
\exp\!\left[-\frac{\lVert M\odot(y-D(z_1)-D(z_2))\rVert^2}{2\sigma^2}\right]p(z_1,z_2).
```

## Quick start

```bash
python -m pip install -r requirements.txt
```

[Run the short benchmark](docs/reproduction.md#install-and-run-a-small-check). The first run downloads MNIST and trains a VAE if needed.

## Documentation

[Bayesian model and sampler](docs/method.md) · [Experiments](docs/experiments.md) · [Reproduction](docs/reproduction.md) · [Notebook](demixing.ipynb)
