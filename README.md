# Bayesian Digit Demixing

**Recover overlapping digits from noisy, incomplete observations.**

Bayesian inverse problems · Generative priors · Posterior sampling

<img src="results/figures/readme_hero_case_vae_27.png" width="760" alt="A real MNIST mixture with missing pixels and its two digit reconstructions under the class-conditioned prior.">

<sub>Held-out 2 + 7 mixture with a random 50% observation mask. Dark blue marks unobserved pixels. The two digit classes are given during inference.</sub>

## Research questions

| Question | Finding |
| --- | --- |
| Does class information improve reconstruction? | **30–68% lower posterior-mean MSE** across all 24 tested pair and mask settings, compared with a standard-normal latent prior. |
| Can posterior uncertainty locate reconstruction errors? | **0.69–0.76 Pearson correlation** between pixelwise posterior spread and absolute error, averaged within each setting. |
| Does optimal transport improve the joint latent prior? | The apparent gain in one fixed-step comparison disappears after adapting the sampler. Matched-budget warm starts show no consistent advantage. |

## Beyond reconstruction

Posterior samples give a reconstruction and a pixelwise uncertainty map. Regions of high posterior spread often coincide with reconstruction errors. Coverage of the nominal 90% intervals averaged **36–52%** on ink pixels across settings, so their uncertainty remained undercalibrated.

<img src="results/figures/readme_uncertainty_case_vae_27.png" width="760" alt="A held-out demixing example showing where posterior standard deviation and actual reconstruction error are concentrated.">

Both figures show the same class-conditioned case, ranked 51st by reconstruction MSE among 100 test mixtures.

[Experiment design and interpretation](docs/experiments.md) · [Full reconstruction gallery](results/figures/readme_pairs_gallery_vae.png)

## How it works

A convolutional VAE learns a latent representation from MNIST. Given the two classes, MALA samples a pair of latent codes whose decoded digits explain the observed pixels. The independent class prior and the optimal-transport prior use the same within-class statistics.

```math
p(z_1,z_2 \mid y,M) \propto
\exp\!\left[-\frac{\lVert M\odot(y-D(z_1)-D(z_2))\rVert^2}{2\sigma^2}\right]p(z_1,z_2).
```

[Bayesian model and sampler](docs/method.md)

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/coupling_study.py table --pair 2 7 --core --adapt-rate 0.05 \
  --n-examples 3 --n-chains 2 --anneal 40 --warmup 20 --keep 40 --thin 2 \
  --output results/smoke.pt
```

The first run downloads MNIST and trains and caches a VAE. The short run exercises the three priors under four masks. [Reproduce the experiments](docs/reproduction.md) · [Notebook walkthrough](demixing.ipynb)
