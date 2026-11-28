"""Batched Metropolis-adjusted Langevin algorithm (MALA)."""

from dataclasses import dataclass
from typing import Callable, Optional

import torch

LogProb = Callable[[torch.Tensor], torch.Tensor]  # (B, D) -> (B,)


def _logp_and_grad(log_prob: LogProb, z, grad_clip):
    z = z.detach().requires_grad_(True)
    logp = log_prob(z)
    grad, = torch.autograd.grad(logp.sum(), z)
    if grad_clip is not None:
        grad = grad.clamp(-grad_clip, grad_clip)
    return logp.detach(), grad.detach()


def mala_step(log_prob: LogProb, z, step_size: float, grad_clip: Optional[float] = 10.0):
    """One MALA step for each of the B independent chains in z (B, D).

    ``step_size`` is a float or a (B,) tensor of per-chain step sizes.

    The proposal mean uses the (optionally clipped) gradient in both directions,
    so the MH correction keeps the target exact.
    Returns (z_next, accepted, logp_next): accepted is a (B,) bool tensor and
    logp_next the (B,) log density at z_next.
    """
    h = step_size                                         # float or per-chain (B,) tensor
    hc = h.unsqueeze(1) if torch.is_tensor(h) else h
    logp, grad = _logp_and_grad(log_prob, z, grad_clip)
    mean_fwd = z + 0.5 * hc * grad
    z_prop = mean_fwd + hc**0.5 * torch.randn_like(z)

    logp_prop, grad_prop = _logp_and_grad(log_prob, z_prop, grad_clip)
    mean_bwd = z_prop + 0.5 * hc * grad_prop

    log_q_fwd = -0.5 / h * (z_prop - mean_fwd).pow(2).sum(1)
    log_q_bwd = -0.5 / h * (z - mean_bwd).pow(2).sum(1)
    log_alpha = (logp_prop + log_q_bwd) - (logp + log_q_fwd)

    accepted = torch.log(torch.rand_like(log_alpha)) < log_alpha
    z_next = torch.where(accepted.unsqueeze(1), z_prop, z.detach())
    logp_next = torch.where(accepted, logp_prop, logp)
    return z_next, accepted, logp_next


@dataclass
class MALAResult:
    z: torch.Tensor                    # (B, D) final states
    acceptance: torch.Tensor           # (B,) per-chain acceptance rate (whole run)
    samples: Optional[torch.Tensor]    # (S, B, D) kept states, if requested
    logp: Optional[torch.Tensor]       # (S, B) log density of kept states


def run_mala(log_prob: LogProb, z0, n_steps: int, step_size: float,
             grad_clip: Optional[float] = 10.0, burnin: Optional[int] = None,
             thin: int = 1) -> MALAResult:
    """Run B chains in parallel from z0 (B, D).

    If ``burnin`` is given, states at steps burnin, burnin + thin, ... are kept.
    """
    z = z0.detach().clone()
    n_acc = torch.zeros(z.shape[0], device=z.device)
    kept, kept_logp = [], []
    for t in range(n_steps):
        z, acc, logp = mala_step(log_prob, z, step_size, grad_clip)
        n_acc += acc.float()
        if burnin is not None and t >= burnin and (t - burnin) % thin == 0:
            kept.append(z.clone())
            kept_logp.append(logp.clone())
    return MALAResult(
        z=z,
        acceptance=n_acc / n_steps,
        samples=torch.stack(kept) if kept else None,
        logp=torch.stack(kept_logp) if kept else None,
    )
