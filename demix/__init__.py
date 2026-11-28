"""Bayesian demixing of superimposed MNIST digits with learned latent priors.

y = x1 + x2 + noise  ->  sample p(z1, z2 | y) with MALA, where x_i = decoder(z_i).

Modules
-------
utils       seeding, device, project paths
data        MNIST loading, forward model, observation masks, random pair sampling
models      ConvAE / ConvVAE
losses      supervised contrastive loss
train       training loops + checkpoint caching
ot          Sinkhorn couplings and class-pair displacement statistics
posterior   priors and (latent / pixel) demixing posteriors
mala        generic batched MALA sampler
experiment  permutation-invariant MSE benchmark
plotting    figure helpers
"""

from .utils import get_device, set_seed

__all__ = ["get_device", "set_seed"]
