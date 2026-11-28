"""MCMC convergence diagnostics (split-R-hat, bulk ESS) for traces of shape (C, S)."""

import numpy as np


def split_rhat(x) -> float:
    """Split-R-hat (Gelman et al.) of a scalar trace x with shape (chains, steps)."""
    x = np.asarray(x, dtype=np.float64)
    S = x.shape[1] // 2 * 2
    x = np.concatenate([x[:, :S // 2], x[:, S // 2:S]], axis=0)
    n = x.shape[1]
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    if W <= 0:
        return float("nan")
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def ess(x) -> float:
    """Bulk effective sample size with Geyer's initial positive sequence."""
    x = np.asarray(x, dtype=np.float64)
    C, S = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * S, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :S] / S          # (C, S)

    W = (acov[:, 0] * S / (S - 1)).mean()
    var_plus = W * (S - 1) / S + (x.mean(axis=1).var(ddof=1) if C > 1 else 0.0)
    if var_plus <= 0:
        return float("nan")
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0

    pairs, prev = [], np.inf
    for t in range(0, S - 1, 2):
        p = rho[t] + rho[t + 1]
        if p < 0:
            break
        prev = min(prev, p)            # monotone sequence
        pairs.append(prev)
    tau = -1.0 + 2.0 * sum(pairs)
    return float(C * S / max(tau, 1e-8))
