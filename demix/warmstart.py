"""Does the OT coupling help *find* good decompositions faster?

Three samplers are run on the same problems from the same class-prior
initialisation, with the same compute budget ``n_steps``:

    A  class only      explore with p_A p_B,      target p_A p_B
    B  class + OT      explore with OT joint,     target OT joint     (different posterior)
    C  OT warm start   explore with OT joint,     target p_A p_B

Each run has three phases (fractions of ``n_steps``):

    explore  [0, 1/2)    likelihood tempered, beta: beta0 -> 1 geometrically, explore prior
    warm-up  [1/2, 3/4)  beta = 1, target prior                (C switches prior here)
    keep     [3/4, 1)    beta = 1, target prior, step size frozen, samples kept

Per-chain step sizes adapt towards acceptance ``target_acc`` in the first two
phases with the same rule for every method.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from .diagnostics import ess, split_rhat
from .experiment import DemixProblems, _decode_aligned, _rep
from .mala import mala_step
from .posterior import LatentDemixingPosterior


@dataclass
class ScheduledRun:
    samples: torch.Tensor      # (S, E*C, D) kept states
    step_size: torch.Tensor    # (E*C,) final step sizes
    acceptance: float          # keep-phase acceptance
    seconds: float


def _sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def run_scheduled(model, explore_prior, target_prior, problems: DemixProblems, z0, n_steps,
                  sigma_obs=0.1, h0=3e-3, target_acc=0.574, adapt_rate=0.05, n_keep=100,
                  beta0=1e-3, grad_clip=10.0, device="cpu") -> ScheduledRun:
    C = z0.shape[0] // len(problems)
    y, mask = _rep(problems.y, C), _rep(problems.mask, C)
    explore = LatentDemixingPosterior(model, explore_prior, y, mask, sigma=sigma_obs)
    target = LatentDemixingPosterior(model, target_prior, y, mask, sigma=sigma_obs)

    n_explore, n_warm = n_steps // 2, n_steps // 4
    n_keep_steps = n_steps - n_explore - n_warm
    thin = max(1, n_keep_steps // n_keep)
    betas = np.geomspace(beta0, 1.0, n_explore)

    z = z0.detach().clone()
    log_h = torch.full((z.shape[0],), float(np.log(h0)), device=device)
    kept, n_acc = [], 0.0
    _sync(device)
    t0 = time.time()
    for t in range(n_steps):
        if t < n_explore:
            post = explore
            post.beta = float(betas[t])
        else:
            post = target
            post.beta = 1.0
        z, acc, _ = mala_step(post, z, log_h.exp(), grad_clip)
        if t < n_explore + n_warm:
            log_h += adapt_rate * (acc.float() - target_acc)
        else:
            n_acc += acc.float().mean().item()
            if (t - n_explore - n_warm) % thin == 0:
                kept.append(z.clone())
    _sync(device)
    return ScheduledRun(torch.stack(kept), log_h.exp(), n_acc / n_keep_steps, time.time() - t0)


@torch.no_grad()
def class_logp(model, class_prior, problems, samples, sigma_obs=0.1):
    """log pi_class(z | y) of kept samples (S, E*C, D) -> (S, E*C)."""
    C = samples.shape[1] // len(problems)
    post = LatentDemixingPosterior(model, class_prior, _rep(problems.y, C), _rep(problems.mask, C),
                                   sigma=sigma_obs)
    return torch.stack([post(s) for s in samples])


def _n_modes(chain_means, threshold):
    """Greedy clustering of chain-mean images (C, P): number of clusters whose
    members are within ``threshold`` per-pixel MSE of the cluster seed."""
    centres = []
    for m in chain_means:
        if not any(((m - c) ** 2).mean() < threshold for c in centres):
            centres.append(m)
    return len(centres)


@torch.no_grad()
def summarise(model, class_prior, problems, run: ScheduledRun, n_chains, ref_mean=None,
              sigma_obs=0.1, mode_threshold=0.01):
    """Per-example metrics of one scheduled run."""
    E, C = len(problems), n_chains
    post = LatentDemixingPosterior(model, class_prior, problems.y, problems.mask, sigma=sigma_obs)
    X = _decode_aligned(post, run.samples, problems.x1, problems.x2, C).float()   # (E, C*S, 2, 28, 28)
    S = X.shape[1] // C
    Xc = X.view(E, C, S, 2, 28, 28)
    gt = torch.cat([problems.x1, problems.x2], 1).cpu()
    mean = X.mean(1)

    lp = class_logp(model, class_prior, problems, run.samples, sigma_obs).cpu().double()
    lp = lp.view(S, E, C).permute(1, 2, 0).numpy()                                 # (E, C, S)

    chain_means = Xc.mean(2).flatten(2)                                              # (E, C, P)
    spread = torch.stack([torch.cdist(cm, cm).pow(2).sum() / (C * (C - 1)) / cm.shape[1]
                          for cm in chain_means]).numpy()
    out = dict(
        mse_truth=(mean - gt).pow(2).sum(1).flatten(1).mean(1).numpy(),
        class_logp=lp.mean(axis=(1, 2)),
        best_chain_logp=lp.mean(axis=2).max(axis=1),
        rhat=np.array([split_rhat(t) for t in lp]),
        ess=np.array([ess(t) for t in lp]),
        chain_spread=spread,
        n_modes=np.array([_n_modes(cm, mode_threshold) for cm in chain_means]),
    )
    if ref_mean is not None:
        out["dist_ref"] = (mean - ref_mean).pow(2).sum(1).flatten(1).mean(1).numpy()
    return out, mean
