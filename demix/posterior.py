"""Priors over (z1, z2) and the demixing posteriors log p(z | y).

Every posterior is a callable mapping a batch z of shape (B, D) to (B,)
unnormalised log densities, which is all the MALA sampler needs.
"""

import torch

from .ot import DisplacementStats, shrink_cov

_EPS = 1e-6


# --------------------------------------------------------------------------- #
# Latent priors: log p(z1, z2), each z_i of shape (B, d)
# --------------------------------------------------------------------------- #
class StandardNormalPrior:
    """z1, z2 ~ N(0, I) independently (the 'baseline' prior)."""

    def log_prob(self, z1, z2):
        return -0.5 * (z1.pow(2).sum(1) + z2.pow(2).sum(1))

    def sample(self, n, latent_dim, device="cpu"):
        return torch.randn(n, 2 * latent_dim, device=device)


class DisplacementMixturePrior:
    """z1 ~ N(0, I);  z2 - z1 ~ sum_k pi_k N(m_k, diag(v_k) / strength).

    ``var_floor`` clamps each v_k from below. With ``normalized=False`` (the
    setting used for the reported results) the Gaussian log-determinant is
    dropped, so components with larger variance are implicitly up-weighted;
    set ``normalized=True`` for a properly normalised mixture.
    """

    def __init__(self, stats: DisplacementStats, strength=100.0, var_floor=0.05,
                 normalized=False):
        self.stats = stats
        self.strength = strength
        self.var_floor = var_floor
        self.normalized = normalized

    def log_prob(self, z1, z2):
        s = self.stats
        var = s.variances.clamp_min(self.var_floor) + _EPS             # (K, d)
        diff = (z2 - z1).unsqueeze(1) - s.means.unsqueeze(0)           # (B, K, d)
        log_comp = -0.5 * self.strength * (diff.pow(2) / var).sum(-1)  # (B, K)
        if self.normalized:
            log_comp = log_comp - 0.5 * torch.log(var / self.strength).sum(-1)
        log_pi = torch.log(s.pair_probs / (s.pair_probs.sum() + _EPS) + _EPS)
        log_p_delta = torch.logsumexp(log_comp + log_pi, dim=1)
        return -0.5 * z1.pow(2).sum(1) + log_p_delta

    def sample(self, n, latent_dim, device="cpu"):
        """Draw (z1, z2) from N(0, I) x mixture (using the un-sharpened v_k)."""
        s = self.stats
        k = torch.multinomial(s.pair_probs / s.pair_probs.sum(), n, replacement=True)
        z1 = torch.randn(n, latent_dim, device=device)
        delta = s.means[k] + torch.sqrt(s.variances[k] + _EPS) * torch.randn_like(z1)
        return torch.cat([z1, z1 + delta], dim=1)


class _Gaussian:
    """N(mean, cov) with a precomputed inverse Cholesky factor (MPS-friendly)."""

    def __init__(self, mean, cov):
        L = torch.linalg.cholesky(cov.cpu().double())
        self.mean = mean
        self.L = L.to(mean)
        self.L_inv = torch.linalg.inv(L).to(mean)            # (D, D)
        self.half_logdet = torch.log(torch.diagonal(L)).sum().item()

    def log_prob(self, x):                                    # (B, D) -> (B,)
        w = (x - self.mean) @ self.L_inv.T
        return -0.5 * w.pow(2).sum(1) - self.half_logdet

    def sample(self, n):
        return self.mean + torch.randn(n, len(self.mean), device=self.mean.device) @ self.L.T


class GaussianPrior:
    """Joint Gaussian on z = [z1, z2]:  N([m_A, m_B], [[S_A, C], [C^T, S_B]]).

    C = 0 gives the class-conditional independent prior p_A(z1) p_B(z2);
    C = rho * C_OT gives the moment-matched prior of the rho-mixed OT coupling.
    """

    @classmethod
    def from_pair_coupling(cls, stats, rho, shrinkage):
        """Build the joint latent prior at the given OT coupling strength."""
        return cls(stats.joint_mean(), shrink_cov(stats.joint_cov(rho), shrinkage))

    def __init__(self, mean, cov):
        self.g = _Gaussian(mean, cov)
        self.d = len(mean) // 2

    def log_prob(self, z1, z2):
        return self.g.log_prob(torch.cat([z1, z2], 1))

    def sample(self, n, latent_dim=None, device=None):
        return self.g.sample(n)


class DisplacementGaussianPrior:
    """The paper's prior with a single pair and full covariance:
    z1 ~ N(0, I),  z2 - z1 ~ N(m, cov / strength).
    With a diagonal ``cov`` this equals DisplacementMixturePrior(normalized=True), K = 1.
    """

    def __init__(self, mean, cov, strength=1.0):
        self.g = _Gaussian(mean, cov / strength)

    def log_prob(self, z1, z2):
        return -0.5 * z1.pow(2).sum(1) + self.g.log_prob(z2 - z1)

    def sample(self, n, latent_dim, device="cpu"):
        z1 = torch.randn(n, latent_dim, device=device)
        return torch.cat([z1, z1 + self.g.sample(n)], 1)


# --------------------------------------------------------------------------- #
# Posteriors
# --------------------------------------------------------------------------- #
def _masked_gaussian_loglik(y, recon, mask, sigma):
    resid = y - recon
    if mask is not None:
        resid = resid * mask
    return -0.5 / sigma**2 * resid.pow(2).flatten(1).sum(1)


class LatentDemixingPosterior:
    """log p(z | y) = log N(y; D(z1) + D(z2), sigma^2 I) [on observed pixels] + log p(z1, z2).

    ``y`` / ``mask`` may have batch size 1 (broadcast over chains) or B.
    ``beta`` tempers the likelihood (beta < 1 flattens it; used for annealed warm-up).
    """

    def __init__(self, model, prior, y, mask=None, sigma=0.1):
        self.beta = 1.0
        self.model = model.eval()
        self.prior = prior
        self.y = y
        self.mask = mask
        self.sigma = sigma
        self.latent_dim = model.latent_dim

    def split(self, z):
        return z[:, :self.latent_dim], z[:, self.latent_dim:]

    def decode(self, z):
        z1, z2 = self.split(z)
        return self.model.decode(z1), self.model.decode(z2)

    def __call__(self, z):
        z1, z2 = self.split(z)
        recon = self.model.decode(z1) + self.model.decode(z2)
        ll = _masked_gaussian_loglik(self.y, recon, self.mask, self.sigma)
        return self.beta * ll + self.prior.log_prob(z1, z2)


class PixelDemixingPosterior:
    """Pixel-space baseline: z = [x1, x2] flattened, x_i ~ N(0, tau^2 I)."""

    def __init__(self, y, sigma=0.1, tau=1.0):
        self.y = y.reshape(1, -1)
        self.n_pix = self.y.shape[1]
        self.sigma = sigma
        self.tau = tau

    def split(self, z):
        return z[:, :self.n_pix], z[:, self.n_pix:]

    def __call__(self, z):
        x1, x2 = self.split(z)
        ll = -0.5 / self.sigma**2 * (self.y - x1 - x2).pow(2).sum(1)
        lp = -0.5 / self.tau**2 * (x1.pow(2).sum(1) + x2.pow(2).sum(1))
        return ll + lp
