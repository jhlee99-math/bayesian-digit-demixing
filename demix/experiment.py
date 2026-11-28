"""Demixing benchmarks.

``make_problems`` draws a fixed set of observations (ground-truth pairs, noise,
masks) so that every prior is evaluated on exactly the same data.

``run_demixing_benchmark``  endpoint MSE after a short run (the paper's metric)
``evaluate_posterior``      full posterior evaluation from kept MALA samples:
                            posterior-mean MSE, coverage, std/error correlation,
                            split-R-hat and ESS of the log-density trace.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from .data import PairSampler, make_mask, mix_images
from .diagnostics import ess, split_rhat
from .mala import mala_step, run_mala
from .posterior import LatentDemixingPosterior


# --------------------------------------------------------------------------- #
# Problems
# --------------------------------------------------------------------------- #
@dataclass
class DemixProblems:
    x1: torch.Tensor                # (E, 1, 28, 28)
    x2: torch.Tensor
    y: torch.Tensor
    mask: Optional[torch.Tensor]    # (E, 1, 28, 28) or None
    labels: torch.Tensor            # (E, 2)
    mask_mode: str
    keep_prob: float

    def __len__(self):
        return len(self.x1)


def make_problems(sampler: PairSampler, label_pairs, n_examples, pair_probs=None,
                  mask_mode="full", keep_prob=0.5, sigma_obs=0.1, clamp=False,
                  device="cpu", seed=0) -> DemixProblems:
    """Draw ``n_examples`` random test pairs, mix them and build masks.

    clamp=False keeps y = x1 + x2 + noise, matching the Gaussian likelihood.
    """
    gen = torch.Generator().manual_seed(seed)
    x1, x2, labels = sampler.draw(n_examples, label_pairs, pair_probs, generator=gen)

    noise = torch.randn(x1.shape, generator=gen)
    y = x1 + x2 + sigma_obs * noise
    if clamp:
        y = y.clamp(0, 1)
    if mask_mode == "random":
        mask = (torch.rand(y.shape, generator=gen) < keep_prob).float()
    else:
        mask = make_mask(y, mode=mask_mode)
    to = lambda t: None if t is None else t.to(device)
    return DemixProblems(to(x1), to(x2), to(y), to(mask), labels, mask_mode, keep_prob)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _pair_err(a1, a2, b1, b2):
    return ((a1 - b1).pow(2) + (a2 - b2).pow(2)).flatten(1).mean(1)


def permutation_invariant_mse(x1_hat, x2_hat, x1, x2):
    """Per-sample min over the two assignments of mean_pixels[(e1)^2 + (e2)^2]."""
    return torch.minimum(_pair_err(x1_hat, x2_hat, x1, x2), _pair_err(x1_hat, x2_hat, x2, x1))


def align_to_truth(x1_hat, x2_hat, x1, x2):
    """Swap (x1_hat, x2_hat) per sample when the swapped assignment is closer to
    the ground truth (evaluation-time fix of the label-switching symmetry)."""
    swap = _pair_err(x1_hat, x2_hat, x2, x1) < _pair_err(x1_hat, x2_hat, x1, x2)
    s = swap.view(-1, 1, 1, 1)
    return torch.where(s, x2_hat, x1_hat), torch.where(s, x1_hat, x2_hat)


def _rep(t, C):
    return None if t is None else t.repeat_interleave(C, dim=0)


def _init(prior, n, d, init, device):
    if init == "prior":
        return prior.sample(n, d, device=device)
    return torch.randn(n, 2 * d, device=device)


# --------------------------------------------------------------------------- #
# Endpoint benchmark (paper metric)
# --------------------------------------------------------------------------- #
@dataclass
class DemixResult:
    mse_mean: float
    mse_std: float
    acceptance: float
    mse_per_example: torch.Tensor  # (E,)

    def __str__(self):
        return f"MSE {self.mse_mean:.4f} ± {self.mse_std:.4f}  (acc {self.acceptance:.3f})"


def run_demixing_benchmark(model, prior, problems: DemixProblems, n_chains=4, n_steps=300,
                           step_size=1e-3, sigma_obs=0.1, grad_clip=10.0, init="normal",
                           device="cpu") -> DemixResult:
    """Run ``n_chains`` MALA chains per problem and score the decoded endpoints
    with the permutation-invariant MSE (averaged over chains, then examples)."""
    E, C, d = len(problems), n_chains, model.latent_dim
    post = LatentDemixingPosterior(model, prior, _rep(problems.y, C), _rep(problems.mask, C),
                                   sigma=sigma_obs)
    res = run_mala(post, _init(prior, E * C, d, init, device), n_steps, step_size, grad_clip)
    with torch.no_grad():
        x1_hat, x2_hat = post.decode(res.z)
        mse = permutation_invariant_mse(x1_hat, x2_hat, _rep(problems.x1, C), _rep(problems.x2, C))
    per_example = mse.view(E, C).mean(1).cpu()
    return DemixResult(per_example.mean().item(), per_example.std().item(),
                       res.acceptance.mean().item(), per_example)


def sweep(model, priors: dict, sampler, label_pairs, pair_probs=None,
          mask_modes=("full", "center", "random", "stripe"), n_examples=100,
          sigma_obs=0.1, device="cpu", seed=0, verbose=True, **kwargs):
    """Endpoint benchmark for every (prior, mask). All priors share the problems."""
    results = {}
    for mode in mask_modes:
        problems = make_problems(sampler, label_pairs, n_examples, pair_probs, mask_mode=mode,
                                 sigma_obs=sigma_obs, device=device, seed=seed)
        for name, prior in priors.items():
            r = run_demixing_benchmark(model, prior, problems, sigma_obs=sigma_obs,
                                       device=device, **kwargs)
            results[(name, mode)] = r
            if verbose:
                print(f"{name:>14s} | {mode:<6s} | {r}")
    return results


def results_table(results: dict) -> str:
    """Markdown table: rows = mask modes, columns = priors."""
    names = list(dict.fromkeys(k[0] for k in results))
    modes = list(dict.fromkeys(k[1] for k in results))
    lines = ["| mask | " + " | ".join(names) + " |",
             "|---" * (len(names) + 1) + "|"]
    for m in modes:
        cells = [f"{results[(n, m)].mse_mean:.4f} ± {results[(n, m)].mse_std:.4f}" for n in names]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Full posterior evaluation
# --------------------------------------------------------------------------- #
METRICS = ("mse_post_mean", "mse_sample", "mse_end", "coverage90", "std_err_corr", "rhat", "ess")


@dataclass
class PosteriorEval:
    """Per-example metrics (each an (E,) array) plus posterior summaries."""
    metrics: dict                    # name -> np.ndarray (E,)
    acceptance: float
    post_mean: torch.Tensor          # (E, 2, 28, 28)  aligned posterior mean of (x1, x2)
    post_std: torch.Tensor           # (E, 2, 28, 28)
    config: dict = field(default_factory=dict)

    def summary(self):
        out = {k: float(np.nanmean(v)) for k, v in self.metrics.items()}
        out["rhat_frac_gt_1.1"] = float(np.mean(self.metrics["rhat"] > 1.1))
        out["acceptance"] = self.acceptance
        return out


@torch.no_grad()
def _decode_aligned(post, samples, x1, x2, C):
    """samples (S, E*C, D) -> aligned images (E, C*S, 2, 28, 28) as float16 on CPU."""
    S, EC, _ = samples.shape
    E = EC // C
    gt1, gt2 = _rep(x1, C), _rep(x2, C)
    out = torch.empty(S, EC, 2, 28, 28, dtype=torch.float16)
    for s in range(S):
        a, b = post.decode(samples[s])
        a, b = align_to_truth(a, b, gt1, gt2)
        out[s] = torch.cat([a, b], 1).half().cpu()
    return out.view(S, E, C, 2, 28, 28).permute(1, 2, 0, 3, 4, 5).reshape(E, C * S, 2, 28, 28)


def evaluate_posterior(model, prior, problems: DemixProblems, n_chains=4, n_warmup=500,
                       n_keep=500, thin=10, step_size=1e-3, sigma_obs=0.1, grad_clip=10.0,
                       init="normal", anneal=0, beta0=1e-3, ink_threshold=0.1,
                       adapt_rate=0.0, target_acc=0.574, device="cpu") -> PosteriorEval:
    """Run MALA, discard ``n_warmup`` steps, keep every ``thin``-th of the next
    ``n_keep`` steps, and evaluate the resulting posterior approximation.

    coverage90   fraction of "ink" pixels (gt or posterior mean > ink_threshold)
                 whose ground truth lies in the central 90% sample interval
    std_err_corr Pearson correlation between posterior std and |posterior-mean error|
                 over all pixels of both sources
    rhat / ess   split-R-hat and bulk ESS of the log-posterior trace across chains

    anneal > 0 prepends ``anneal`` steps in which the likelihood is tempered by
    beta rising geometrically from ``beta0`` to 1 (before the regular warm-up).

    adapt_rate > 0 gives every chain its own step size, nudged towards acceptance
    ``target_acc`` during the anneal and warm-up steps and frozen while samples are kept.
    """
    E, C, d = len(problems), n_chains, model.latent_dim
    post = LatentDemixingPosterior(model, prior, _rep(problems.y, C), _rep(problems.mask, C),
                                   sigma=sigma_obs)
    z = _init(prior, E * C, d, init, device)
    h = torch.full((E * C,), float(step_size), device=device) if adapt_rate > 0 else step_size

    def step(z, h):
        z, acc, _ = mala_step(post, z, h, grad_clip)
        if adapt_rate > 0:
            h = h * torch.exp(adapt_rate * (acc.float() - target_acc))
        return z, h

    for beta in np.geomspace(beta0, 1.0, anneal):
        post.beta = float(beta)
        z, h = step(z, h)
    post.beta = 1.0
    if adapt_rate > 0:
        for _ in range(n_warmup):
            z, h = step(z, h)
        res = run_mala(post, z, n_keep, h, grad_clip, burnin=0, thin=thin)
    else:
        res = run_mala(post, z, n_warmup + n_keep, step_size, grad_clip, burnin=n_warmup, thin=thin)

    # Endpoint metric (paper) for continuity
    with torch.no_grad():
        x1_end, x2_end = post.decode(res.z)
        mse_end = permutation_invariant_mse(x1_end, x2_end, _rep(problems.x1, C),
                                            _rep(problems.x2, C)).view(E, C).mean(1).cpu().numpy()

    X = _decode_aligned(post, res.samples, problems.x1, problems.x2, C).float()  # (E, N, 2, 28, 28)
    gt = torch.cat([problems.x1, problems.x2], 1).cpu()                          # (E, 2, 28, 28)
    mean, std = X.mean(1), X.std(1)
    qs = torch.tensor([0.05, 0.95])
    q05, q95 = torch.stack([torch.quantile(x.flatten(1), qs, dim=0) for x in X], 1).unflatten(-1, gt.shape[1:])

    def per_ex_mse(a):  # mean over pixels of (e1^2 + e2^2)
        return (a - gt).pow(2).sum(1).flatten(1).mean(1)

    mse_post_mean = per_ex_mse(mean).numpy()
    mse_sample = (X - gt.unsqueeze(1)).pow(2).sum(2).flatten(2).mean(2).mean(1).numpy()

    ink = (gt > ink_threshold) | (mean > ink_threshold)
    inside = (gt >= q05) & (gt <= q95)
    coverage = ((inside & ink).flatten(1).sum(1) / ink.flatten(1).sum(1).clamp_min(1)).numpy()

    err = (mean - gt).abs().flatten(1)
    sd = std.flatten(1)
    ec, sc = err - err.mean(1, keepdim=True), sd - sd.mean(1, keepdim=True)
    corr = ((ec * sc).sum(1) / (ec.norm(dim=1) * sc.norm(dim=1) + 1e-12)).numpy()

    trace = res.logp.cpu().double().numpy().reshape(-1, E, C).transpose(1, 2, 0)  # (E, C, S)
    rhat = np.array([split_rhat(t) for t in trace])
    n_eff = np.array([ess(t) for t in trace])

    return PosteriorEval(
        metrics=dict(mse_post_mean=mse_post_mean, mse_sample=mse_sample, mse_end=mse_end,
                     coverage90=coverage, std_err_corr=corr, rhat=rhat, ess=n_eff),
        acceptance=res.acceptance.mean().item(),
        post_mean=mean, post_std=std,
        config=dict(n_chains=C, n_warmup=n_warmup, anneal=anneal, n_keep=n_keep, thin=thin,
                    step_size=step_size, mask_mode=problems.mask_mode,
                    keep_prob=problems.keep_prob),
    )
