# Experiments and interpretation

[Project overview](../README.md) · [Model and sampler](method.md) · [Reproduction](reproduction.md)

## Does class information help reconstruct the two digits?

The main benchmark uses six MNIST digit pairs and four observation masks. The masks give all pixels, a central 14×14 window, a random subset with 50% keep probability, or vertical stripes. Each pair and mask uses 100 test mixtures shared across the priors. The class-conditioned methods receive the two digit classes.

The error for a mixture is the mean, over pixels, of the sum of the squared errors for the two reconstructed digits. The reconstruction is the posterior mean after aligning the decoded pairs to the two reference digits. This metric differs from the error of a single chain endpoint.

Compared with the standard-normal prior, the independent class prior lowered posterior-mean MSE by **30–68%** across the 24 settings. The largest reduction was for fully observed 1+7 mixtures. The coupled prior gave smaller and mixed changes relative to the independent class prior.

[Per-pair numerical results](../results/pairs_vae.md) · [Full reconstruction gallery](../results/figures/readme_pairs_gallery_vae.png) · [Summary heatmap](../results/figures/readme_pairs_gain_vae.png)

## Does posterior uncertainty locate large errors?

For each mixture, we correlate posterior standard deviation with the absolute posterior-mean error over the pixels of both digits. Averaging these pixelwise Pearson correlations within each setting gives **0.69–0.76** across the 24 settings. That describes how well the uncertainty maps locate errors.

Coverage probes how wide the intervals are in absolute terms. The central 90% intervals are the 5th and 95th percentiles of the decoded samples. We evaluate their coverage where either the reference image or its posterior mean is brighter than 0.1. Average empirical coverage on these ink pixels was **36–52%** across settings. Split R-hat and effective sample size are reported on the log-density traces. The coverage and chain diagnostics point to a limit of the current inference procedure.

[Uncertainty maps across all six pairs](../results/figures/readme_pairs_uncertainty_vae.png)

## Does optimal transport add value after tuning the sampler?

### Prior comparison under matched protocols

The 5+6 random-mask check crosses two initialization distributions with fixed and adaptive MALA step sizes. Each protocol shares its test mixtures and sampling seeds across **A** (class prior) and **B** (class prior with transport coupling). The table averages the paired differences over seeds within each problem. A positive A − B means that the coupled prior has lower MSE. The reported z-score is the paired mean difference divided by its standard error.

From standard-normal initialization and fixed steps, MSE changes from **0.0337 to 0.0317** with coupling. With adaptive steps and the same initialization, the respective means are **0.0214 and 0.0216**. With class-prior initialization and adaptive steps, both round to **0.0215**. The apparent advantage under fixed steps is therefore sensitive to the sampling protocol.

[Protocol check results](../results/protocol_check_vae_56_random.md) · [Protocol check figure](../results/figures/protocol_check_vae_56_random.png)

### Optimal transport as a warm start

The warm-start study separates the choice of posterior from the choice of how to explore it. It compares three runs under the same step budget and with shared starting states and random seeds.

| Method | Early exploration | Final sampling target |
| --- | --- | --- |
| A · Class prior | Independent class prior | Independent class posterior |
| B · Class prior with OT | OT-coupled prior | OT-coupled posterior |
| C · OT warm start | OT-coupled prior | Independent class posterior |

A and C target the same posterior. Their comparison shows whether exploration with the OT prior helps under budgets of 500 to 8,000 steps. C shows no consistent advantage across the three tested pair and mask conditions. The reference for posterior-mean distance is a 32,000-step class-only run. Its chain disagreement in some examples limits its use as a reference. The table's paired C − A columns report the mean change and its standard error. Negative values favor the warm start.

[Warm-start results](../results/warmstart_vae.md) · [Budget comparison curves](../results/figures/warmstart_curves_vae.png)
