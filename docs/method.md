# Model and sampler

[Project overview](../README.md) · [Experiments](experiments.md) · [Reproduction](reproduction.md)

## From a partial mixture to two digits

Suppose we observe the sum of two handwritten digits through a known pixel mask. Even where the sum is observed, multiple pairs of strokes can explain it. We model that ambiguity as a posterior distribution. In the class-conditioned experiments, the two digit classes are supplied to the inference algorithm.

Let $D$ be a decoder trained on individual MNIST images and let $z_1,z_2$ be the two latent codes. For a mask $M$ and noise standard deviation $\sigma$, the model on the observed pixels is

```math
M\odot y=M\odot\bigl(D(z_1)+D(z_2)+\eta\bigr),
\qquad
\eta\sim\mathcal N(0,\sigma^2 I).
```

The corresponding posterior combines the fit on observed pixels with a prior over latent digits.

```math
p(z_1,z_2\mid y,M)\propto
p(z_1,z_2)
\exp\!\left(
-\frac{\lVert M\odot(y-D(z_1)-D(z_2))\rVert^2}{2\sigma^2}
\right).
```

The headline experiments use a 32-dimensional convolutional variational autoencoder trained on MNIST's training split. Each code corresponds to the encoder mean of an individual training digit when fitting the class priors. The benchmark then mixes images drawn from the test split, using $\sigma=0.1$.

## What changes between priors?

- **Standard normal.** The two codes are independent standard Gaussian draws.
- **Class conditioned.** Each code has a Gaussian prior fitted to training digits of its supplied class. The two codes are independent before conditioning on the observed mixture.
- **Class conditioned with optimal transport.** The code fits an entropic Sinkhorn coupling between the two training latent clouds with squared Euclidean costs. The coupling supplies a cross-covariance $C_{\mathrm{OT}}$. Before the shared covariance shrinkage, the prior has covariance

```math
\begin{pmatrix}
\Sigma_A & \rho C_{\mathrm{OT}} \\
\rho C_{\mathrm{OT}}^{\mathsf T} & \Sigma_B
\end{pmatrix}.
```

Here $A$ and $B$ are the known classes, $\Sigma_A$ and $\Sigma_B$ are their fitted covariances, and $\rho$ controls coupling strength. At $\rho=0$ the two blocks are independent. The core comparison uses $\rho=1$ for the coupled prior. Sharing the means and within-class blocks isolates the contribution of the cross-covariance in that comparison.

## From posterior samples to uncertainty maps

The Metropolis-adjusted Langevin algorithm (MALA) uses a gradient-guided proposal for the concatenated code $z=(z_1,z_2)$. In the implementation, the proposal from a current state takes the form

```math
z'=z+\frac{h}{2}g(z)+\sqrt{h}\,\xi,
\qquad
\xi\sim\mathcal N(0,I),
```

where $h$ is the step size and $g(z)$ is the clipped gradient of the current log density. The Metropolis–Hastings correction uses both proposal densities. During warm-up, the likelihood is tempered and the step size can adapt separately for each chain. Sampling uses the full likelihood and the adapted steps stay fixed.

Decoding the retained samples gives a posterior mean, pixelwise standard deviations and central 90% intervals. Evaluation aligns each decoded pair to the reference digits to account for label switching. The reference images are used for scoring and visualization after sampling. The [experiment guide](experiments.md) explains how the reconstruction, uncertainty and chain diagnostics are interpreted.

[Posterior definitions](../demix/posterior.py) · [Prior fitting](../demix/ot.py) · [Sampler](../demix/mala.py)
