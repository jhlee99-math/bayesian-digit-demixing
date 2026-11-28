"""Entropic OT couplings between class-conditional latent clouds.

For each ordered class pair (A, B) we couple encoded latents Z_A and Z_B with
a Sinkhorn plan gamma and summarise the displacement Delta = z_B - z_A by its
gamma-weighted mean and per-dimension variance.

Note: because gamma has uniform marginals, the mean displacement always equals
mean(Z_B) - mean(Z_A), whatever the coupling. The coupling only affects the
*variance*: an OT plan pairs similar-looking digits and so shrinks Var[Delta]
compared to the independent coupling (coupling="independent").
"""

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

LabelPair = tuple[int, int]
PAIR_REGIMES = ("sum9_only", "sum_weighted", "uniform")


# --------------------------------------------------------------------------- #
# Sinkhorn
# --------------------------------------------------------------------------- #
def sinkhorn(C, epsilon: float = 0.1, n_iters: int = 100, a=None, b=None):
    """Entropic OT plan for cost matrix C (NA, NB), computed in the log domain
    so that small epsilon does not underflow exp(-C / epsilon)."""
    NA, NB = C.shape
    kw = dict(device=C.device, dtype=C.dtype)
    log_a = torch.full((NA,), -math.log(NA), **kw) if a is None else a.log()
    log_b = torch.full((NB,), -math.log(NB), **kw) if b is None else b.log()
    log_K = -C / epsilon
    f = torch.zeros(NA, **kw)
    g = torch.zeros(NB, **kw)
    for _ in range(n_iters):
        f = log_a - torch.logsumexp(log_K + g[None, :], dim=1)
        g = log_b - torch.logsumexp(log_K + f[:, None], dim=0)
    return torch.exp(f[:, None] + log_K + g[None, :])


@torch.no_grad()
def displacement_stats(Z_A, Z_B, epsilon=0.1, n_iters=100, coupling="ot"):
    """Mean and per-dim variance of z_B - z_A under a coupling of Z_A and Z_B.

    coupling: "ot"           entropic OT on squared Euclidean cost (rescaled to mean 1)
              "independent"  product of marginals (gamma = a b^T)
    """
    NA, NB = len(Z_A), len(Z_B)
    if coupling == "ot":
        C = torch.cdist(Z_A, Z_B).pow(2)
        gamma = sinkhorn(C / C.mean(), epsilon=epsilon, n_iters=n_iters)
    elif coupling == "independent":
        gamma = torch.full((NA, NB), 1.0 / (NA * NB), device=Z_A.device, dtype=Z_A.dtype)
    else:
        raise ValueError(f"Unknown coupling {coupling!r}")
    gamma = gamma / gamma.sum()

    # Moments of Delta_ij = Z_B[j] - Z_A[i] without materialising (NA, NB, d).
    row, col = gamma.sum(1), gamma.sum(0)
    mean = col @ Z_B - row @ Z_A
    second = col @ Z_B.pow(2) + row @ Z_A.pow(2) - 2 * ((gamma @ Z_B) * Z_A).sum(0)
    var = (second - mean.pow(2)).clamp_min(0.0)
    return mean, var


# --------------------------------------------------------------------------- #
# Class-pair displacement prior statistics
# --------------------------------------------------------------------------- #
@dataclass
class DisplacementStats:
    label_pairs: list
    means: torch.Tensor        # (K, d)
    variances: torch.Tensor    # (K, d)
    pair_probs: torch.Tensor   # (K,)

    def to(self, device):
        return DisplacementStats(self.label_pairs, self.means.to(device),
                                 self.variances.to(device), self.pair_probs.to(device))


@torch.no_grad()
def encode_by_label(model, dataset, labels, n_per_label=1000, device="cpu", batch_size=1000):
    """{label: (n, d) latents of the first n training images with that label}."""
    model.eval()
    targets = torch.as_tensor(dataset.targets)
    out = {}
    for lab in labels:
        idx = torch.nonzero(targets == lab).squeeze(1)[:n_per_label]
        if len(idx) == 0:
            raise ValueError(f"No samples with label {lab}")
        zs = []
        for chunk in idx.split(batch_size):
            x = torch.stack([dataset[i][0] for i in chunk.tolist()]).to(device)
            zs.append(model.encode(x))
        out[lab] = torch.cat(zs)
    return out


def fit_displacement_prior(model, dataset, label_pairs: Sequence[LabelPair], pair_probs=None,
                           n_per_label=1000, epsilon=0.1, n_iters=200, coupling="ot",
                           device="cpu") -> DisplacementStats:
    labels = sorted({lab for pair in label_pairs for lab in pair})
    Z = encode_by_label(model, dataset, labels, n_per_label=n_per_label, device=device)

    means, variances = zip(*(
        displacement_stats(Z[a], Z[b], epsilon=epsilon, n_iters=n_iters, coupling=coupling)
        for a, b in label_pairs
    ))
    K = len(label_pairs)
    if pair_probs is None:
        pair_probs = torch.full((K,), 1.0 / K)
    return DisplacementStats(
        label_pairs=list(label_pairs),
        means=torch.stack(means).to(device),
        variances=torch.stack(variances).to(device),
        pair_probs=torch.as_tensor(pair_probs, dtype=torch.float32).to(device),
    )


# --------------------------------------------------------------------------- #
# Full second-order statistics of a coupling (single class pair)
# --------------------------------------------------------------------------- #
@dataclass
class PairCouplingStats:
    """Moments of (z_A, z_B) under the independent and OT couplings.

    Any coupling with the empirical marginals has the same means and the same
    within-class covariances; couplings differ only in the cross-covariance
    C = Cov_gamma(z_A, z_B). The independent coupling has C = 0, and the
    rho-mixture gamma_rho = (1 - rho) gamma_ind + rho gamma_OT has C = rho C_OT.
    """
    label_pair: tuple
    mean_a: torch.Tensor   # (d,)
    mean_b: torch.Tensor   # (d,)
    cov_a: torch.Tensor    # (d, d)
    cov_b: torch.Tensor    # (d, d)
    cross_ot: torch.Tensor  # (d, d)  Cov_OT(z_A, z_B)
    marginal_err: float     # max |gamma 1 - a|, |gamma^T 1 - b| (Sinkhorn convergence)

    @property
    def disp_mean(self):
        return self.mean_b - self.mean_a

    def cross(self, rho=1.0):
        return rho * self.cross_ot

    def disp_cov(self, rho=1.0):
        """Cov(z_B - z_A) = Sigma_A + Sigma_B - C - C^T under gamma_rho."""
        C = self.cross(rho)
        return self.cov_a + self.cov_b - C - C.T

    def joint_mean(self):
        return torch.cat([self.mean_a, self.mean_b])

    def joint_cov(self, rho=1.0):
        C = self.cross(rho)
        return torch.cat([torch.cat([self.cov_a, C], 1), torch.cat([C.T, self.cov_b], 1)], 0)

    def to(self, device):
        f = lambda t: t.to(device)
        return PairCouplingStats(self.label_pair, f(self.mean_a), f(self.mean_b), f(self.cov_a),
                                 f(self.cov_b), f(self.cross_ot), self.marginal_err)


@torch.no_grad()
def fit_pair_coupling(model, dataset, label_pair: LabelPair, n_per_label=1000,
                      epsilon=0.1, n_iters=500, device="cpu") -> PairCouplingStats:
    a, b = label_pair
    Z = encode_by_label(model, dataset, [a, b], n_per_label=n_per_label, device=device)
    Z_A, Z_B = Z[a].cpu().double(), Z[b].cpu().double()  # Sinkhorn on CPU in float64
    NA, NB = len(Z_A), len(Z_B)

    C = torch.cdist(Z_A, Z_B).pow(2)
    gamma = sinkhorn(C / C.mean(), epsilon=epsilon, n_iters=n_iters)
    gamma = gamma / gamma.sum()
    err = max((gamma.sum(1) - 1 / NA).abs().max().item(), (gamma.sum(0) - 1 / NB).abs().max().item())

    mA, mB = Z_A.mean(0), Z_B.mean(0)
    A, B = Z_A - mA, Z_B - mB
    stats = PairCouplingStats(
        label_pair=tuple(label_pair),
        mean_a=mA, mean_b=mB,
        cov_a=A.T @ A / NA, cov_b=B.T @ B / NB,
        cross_ot=A.T @ gamma @ B,
        marginal_err=err,
    )
    return _cast(stats, device)


def _cast(s: PairCouplingStats, device):
    f = lambda t: t.to(device=device, dtype=torch.float32)
    return PairCouplingStats(s.label_pair, f(s.mean_a), f(s.mean_b), f(s.cov_a), f(s.cov_b),
                             f(s.cross_ot), s.marginal_err)


def shrink_cov(S, lam=0.1, jitter=1e-4):
    """(1 - lam) S + lam diag(S) + jitter I  (convex shrinkage toward the diagonal)."""
    return (1 - lam) * S + lam * torch.diag(torch.diagonal(S)) + jitter * torch.eye(len(S), device=S.device)


def build_label_pairs(regime: str = "sum9_only"):
    """Unordered digit pairs (a < b) and their prior probabilities.

    sum9_only    : only pairs with a + b = 9, uniform
    sum_weighted : all pairs, weight 1 / (1 + |a + b - 9|)
    uniform      : all 45 pairs, uniform
    """
    pairs = [(a, b) for a in range(10) for b in range(a + 1, 10)]
    if regime == "sum9_only":
        pairs = [(a, b) for a, b in pairs if a + b == 9]
        weights = torch.ones(len(pairs))
    elif regime == "sum_weighted":
        weights = torch.tensor([1.0 / (1.0 + abs(a + b - 9)) for a, b in pairs])
    elif regime == "uniform":
        weights = torch.ones(len(pairs))
    else:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {PAIR_REGIMES}")
    return pairs, weights / weights.sum()
