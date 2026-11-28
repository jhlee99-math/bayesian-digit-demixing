"""What does the OT coupling add to the latent demixing prior?

Every prior below except `N(0,I)` receives the same class information (which
two digits are mixed); they differ only in how z1 and z2 are tied together.

  table    prior ablation x mask type (full / center / random / stripe)
  rho      coupling strength rho in [0, 1] x observation rate (random masks)
  figures  tables, plots and example figures from the saved results

Examples
--------
python scripts/coupling_study.py table --pair 2 7
python scripts/coupling_study.py rho   --pair 2 7
python scripts/coupling_study.py figures --pair 2 7
python scripts/coupling_study.py table --pair 4 9 --core   # 3 priors only, ~15 min
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from demix import get_device, set_seed  # noqa: E402
from demix.data import PairSampler  # noqa: E402
from demix.experiment import METRICS, evaluate_posterior, make_problems  # noqa: E402
from demix.ot import fit_pair_coupling, shrink_cov  # noqa: E402
from demix.posterior import (DisplacementGaussianPrior, GaussianPrior,  # noqa: E402
                             StandardNormalPrior)
from demix.train import prepare_mnist_model  # noqa: E402
from demix.utils import RESULTS_DIR, save_result  # noqa: E402

MASKS = ["full", "center", "random", "stripe"]
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
KEEP_PROBS = [0.05, 0.1, 0.2, 0.35, 0.5, 1.0]


# --------------------------------------------------------------------------- #
# Priors
# --------------------------------------------------------------------------- #
def displacement_priors(st, strength, lam):
    m = st.disp_mean
    v_ind = torch.diagonal(st.disp_cov(0.0))
    v_ot = torch.diagonal(st.disp_cov(1.0))
    tag = f"λ={strength:g}"
    return {
        f"disp ind diag ({tag})": DisplacementGaussianPrior(m, torch.diag(v_ind), strength),
        f"disp ind diag, var-matched ({tag})":
            DisplacementGaussianPrior(m, torch.diag(v_ind * v_ot.sum() / v_ind.sum()), strength),
        f"disp OT diag ({tag})": DisplacementGaussianPrior(m, torch.diag(v_ot), strength),
        f"disp OT full ({tag})": DisplacementGaussianPrior(m, shrink_cov(st.disp_cov(1.0), lam), strength),
    }


def ablation_priors(st, lam, strengths=(1.0, 100.0), core=False):
    priors = {
        "N(0,I) baseline": StandardNormalPrior(),
        "class indep  p_A p_B": GaussianPrior.from_pair_coupling(st, 0.0, lam),
        "class OT joint (ρ=1)": GaussianPrior.from_pair_coupling(st, 1.0, lam),
    }
    if core:
        return priors
    for s in strengths:
        priors |= displacement_priors(st, s, lam)
    return priors


# --------------------------------------------------------------------------- #
# Setup / IO
# --------------------------------------------------------------------------- #
def setup(args):
    set_seed(args.seed)
    device = get_device()
    model, train_ds, test_ds = prepare_mnist_model(
        args.model, latent_dim=args.latent_dim, epochs=args.epochs, device=device
    )
    st = fit_pair_coupling(model, train_ds, tuple(args.pair), n_per_label=args.n_per_label,
                           epsilon=args.epsilon, n_iters=500, device=device)
    print(f"pair {st.label_pair}: Sinkhorn marginal error {st.marginal_err:.2e}")
    print(f"  tr Cov(Δ): independent {st.disp_cov(0).trace():.2f}, OT {st.disp_cov(1).trace():.2f}")
    print(f"  ‖C_OT‖_F / sqrt(‖Σ_A‖_F ‖Σ_B‖_F) = "
          f"{st.cross_ot.norm() / (st.cov_a.norm() * st.cov_b.norm()).sqrt():.3f}")
    return device, test_ds, model, st


def out_path(args, study):
    if args.output is not None:
        return args.output
    a, b = args.pair
    core = "core_" if getattr(args, "core", False) else ""
    adapt = "adapt_" if getattr(args, "adapt_rate", 0) > 0 else ""
    return RESULTS_DIR / f"{study}_{core}{adapt}{args.model}_{a}{b}.pt"


def run_one(model, prior, problems, args, device):
    return evaluate_posterior(model, prior, problems, n_chains=args.n_chains,
                              n_warmup=args.warmup, n_keep=args.keep, thin=args.thin,
                              anneal=args.anneal, adapt_rate=args.adapt_rate,
                              step_size=args.step_size, sigma_obs=args.sigma_obs, device=device)


def pack(ev):
    return dict(metrics=ev.metrics, acceptance=ev.acceptance, config=ev.config,
                post_mean=ev.post_mean.half(), post_std=ev.post_std.half())


def pack_problems(p):
    f = lambda t: None if t is None else t.cpu().half()
    return dict(x1=f(p.x1), x2=f(p.x2), y=f(p.y), mask=f(p.mask), labels=p.labels)


def log(name, cond, ev, t0):
    s = ev.summary()
    print(f"{cond:>10s} | {name:<38s} | mse(pm) {s['mse_post_mean']:.4f}  mse(end) {s['mse_end']:.4f}"
          f"  cov90 {s['coverage90']:.2f}  corr {s['std_err_corr']:.2f}  R̂ {s['rhat']:.2f}"
          f"  ess {s['ess']:.0f}  acc {s['acceptance']:.2f}  [{time.time() - t0:.0f}s]", flush=True)


# --------------------------------------------------------------------------- #
# Studies
# --------------------------------------------------------------------------- #
def study_table(args):
    device, test_ds, model, st = setup(args)
    sampler = PairSampler(test_ds)
    priors = ablation_priors(st, args.shrink, core=args.core)
    out = dict(pair=tuple(args.pair), args=vars(args), runs={}, problems={})
    for mode in MASKS:
        problems = make_problems(sampler, [tuple(args.pair)], args.n_examples, mask_mode=mode,
                                 keep_prob=0.5, sigma_obs=args.sigma_obs, device=device,
                                 seed=args.seed)
        out["problems"][mode] = pack_problems(problems)
        for name, prior in priors.items():
            t0 = time.time()
            ev = run_one(model, prior, problems, args, device)
            out["runs"][(name, mode)] = pack(ev)
            log(name, mode, ev, t0)
        save_result(out, out_path(args, "table"))


def study_rho(args):
    device, test_ds, model, st = setup(args)
    sampler = PairSampler(test_ds)
    rhos = (0.0, 1.0) if args.core else RHOS               # --core: class prior vs + OT only
    priors = {f"ρ={r:g}": GaussianPrior.from_pair_coupling(st, r, args.shrink) for r in rhos}
    priors["N(0,I) baseline"] = StandardNormalPrior()
    if not args.core:
        priors["disp OT diag (λ=100)"] = displacement_priors(st, 100.0, args.shrink)["disp OT diag (λ=100)"]
    out = dict(pair=tuple(args.pair), args=vars(args), runs={}, problems={})
    for kp in KEEP_PROBS:
        problems = make_problems(sampler, [tuple(args.pair)], args.n_examples, mask_mode="random",
                                 keep_prob=kp, sigma_obs=args.sigma_obs, device=device,
                                 seed=args.seed)
        out["problems"][kp] = pack_problems(problems)
        for name, prior in priors.items():
            t0 = time.time()
            ev = run_one(model, prior, problems, args, device)
            out["runs"][(name, kp)] = pack(ev)
            log(name, f"keep {kp:g}", ev, t0)
        save_result(out, out_path(args, "rho"))


# --------------------------------------------------------------------------- #
# Figures and tables
# --------------------------------------------------------------------------- #
def paired(a, b):
    """mean and standard error of the paired difference a - b."""
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def table_markdown(res, ref="class indep  p_A p_B"):
    runs = res["runs"]
    names = list(dict.fromkeys(k[0] for k in runs))
    lines = []
    for mode in MASKS:
        lines += [f"\n**mask = {mode}**\n",
                  "| prior | MSE (post. mean) | Δ vs p_A p_B (±SE) | MSE (endpoint) | 90% cov. | corr(std, err) | R̂>1.1 | ESS |",
                  "|---|---|---|---|---|---|---|---|"]
        base = runs[(ref, mode)]["metrics"]["mse_post_mean"]
        for n in names:
            m = runs[(n, mode)]["metrics"]
            d, se = paired(m["mse_post_mean"], base)
            lines.append(
                f"| {n} | {m['mse_post_mean'].mean():.4f} | {d:+.4f} ± {se:.4f} | "
                f"{m['mse_end'].mean():.4f} | {np.nanmean(m['coverage90']):.2f} | "
                f"{np.nanmean(m['std_err_corr']):.2f} | {np.mean(m['rhat'] > 1.1):.0%} | "
                f"{np.nanmedian(m['ess']):.0f} |")
    return "\n".join(lines)


def make_figures(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, b = args.pair
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_{a}{b}"

    tpath, rpath = out_path(args, "table"), out_path(args, "rho")
    if tpath.exists():
        res = torch.load(tpath, weights_only=False)
        md = table_markdown(res)
        (RESULTS_DIR / f"table_{tag}.md").write_text(md + "\n")
        print(md)
        uncertainty_figure(plt, res, "center", fig_dir / f"uncertainty_center_{tag}.png")
        failure_figure(plt, res, "center", fig_dir / f"failures_center_{tag}.png")

    if rpath.exists():
        res = torch.load(rpath, weights_only=False)
        rho_figure(plt, res, fig_dir / f"rho_vs_obs_rate_{tag}.png")
        print(rho_markdown(res))
        (RESULTS_DIR / f"rho_{tag}.md").write_text(rho_markdown(res) + "\n")


def rho_markdown(res):
    runs = res["runs"]
    names = list(dict.fromkeys(k[0] for k in runs))
    kps = list(dict.fromkeys(k[1] for k in runs))
    lines = ["| keep prob | " + " | ".join(names) + " | best ρ |",
             "|---" * (len(names) + 2) + "|"]
    for kp in kps:
        vals = {n: runs[(n, kp)]["metrics"]["mse_post_mean"].mean() for n in names}
        best = min((n for n in names if n.startswith("ρ=")), key=vals.get)
        lines.append(f"| {kp:g} | " + " | ".join(f"{vals[n]:.4f}" for n in names) + f" | {best} |")
    return "\n".join(lines)


def rho_figure(plt, res, path):
    runs = res["runs"]
    names = list(dict.fromkeys(k[0] for k in runs))
    kps = list(dict.fromkeys(k[1] for k in runs))
    rho_names = [n for n in names if n.startswith("ρ=")]
    cmap = plt.get_cmap("viridis")

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for metric, ax, ylabel in [("mse_post_mean", axs[0], "MSE of posterior mean"),
                               ("coverage90", axs[1], "90% interval coverage (ink pixels)"),
                               ("std_err_corr", axs[2], "corr(posterior std, |error|)")]:
        for i, n in enumerate(rho_names):
            m = np.array([np.nanmean(runs[(n, kp)]["metrics"][metric]) for kp in kps])
            se = np.array([np.nanstd(runs[(n, kp)]["metrics"][metric], ddof=1)
                           / np.sqrt(len(runs[(n, kp)]["metrics"][metric])) for kp in kps])
            c = cmap(i / max(len(rho_names) - 1, 1))
            ax.plot(kps, m, "o-", color=c, label=n)
            ax.fill_between(kps, m - se, m + se, color=c, alpha=0.15)
        for n, style in [("N(0,I) baseline", "k--"), ("disp OT diag (λ=100)", "r:")]:
            if (n, kps[0]) in runs:
                ax.plot(kps, [np.nanmean(runs[(n, kp)]["metrics"][metric]) for kp in kps],
                        style, label=n)
        if metric == "coverage90":
            ax.axhline(0.9, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(kps)
        ax.set_xticklabels([f"{k:g}" for k in kps])
        ax.set_xlabel("observation rate (random mask keep prob)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"Coupling strength ρ vs observation rate, pair {res['pair']}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


def _img(ax, x, title=None, cmap="gray", vmax=None):
    ax.imshow(np.asarray(x, dtype=np.float32), cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def uncertainty_figure(plt, res, mode, path, names=("N(0,I) baseline", "class indep  p_A p_B",
                                                    "class OT joint (ρ=1)", "disp OT diag (λ=100)"),
                       n_examples=3):
    pr = res["problems"][mode]
    y = pr["y"].float() * (pr["mask"].float() if pr["mask"] is not None else 1)
    fig, axs = plt.subplots(n_examples, 1 + 2 * len(names), figsize=(2 * (1 + 2 * len(names)), 2.2 * n_examples),
                            squeeze=False)
    for r in range(n_examples):
        _img(axs[r, 0], y[r, 0], "observed y" if r == 0 else None)
        for j, n in enumerate(names):
            run = res["runs"][(n, mode)]
            mean, std = run["post_mean"][r].float(), run["post_std"][r].float()
            _img(axs[r, 1 + 2 * j], torch.cat([mean[0], mean[1]], 1).clamp(0, 1),
                 f"{n}\nmean x1 | x2" if r == 0 else None)
            _img(axs[r, 2 + 2 * j], torch.cat([std[0], std[1]], 1), "std" if r == 0 else None,
                 cmap="hot", vmax=0.5)
    fig.suptitle(f"Posterior mean and pixel std, mask = {mode}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


def failure_figure(plt, res, mode, path, worse="class OT joint (ρ=1)", ref="class indep  p_A p_B",
                   n_show=4):
    """Examples where the OT-coupled prior is most worse than the independent one."""
    pr = res["problems"][mode]
    a = res["runs"][(worse, mode)]["metrics"]["mse_post_mean"]
    b = res["runs"][(ref, mode)]["metrics"]["mse_post_mean"]
    idx = np.argsort(a - b)[::-1][:n_show]
    y = pr["y"].float() * (pr["mask"].float() if pr["mask"] is not None else 1)
    fig, axs = plt.subplots(n_show, 4, figsize=(11, 2.3 * n_show), squeeze=False)
    for r, i in enumerate(idx):
        gt = torch.cat([pr["x1"][i, 0], pr["x2"][i, 0]], 1).float()
        _img(axs[r, 0], y[i, 0], "observed y" if r == 0 else None)
        _img(axs[r, 1], gt, "ground truth x1 | x2" if r == 0 else None)
        for c, n, v in [(2, ref, b[i]), (3, worse, a[i])]:
            m = res["runs"][(n, mode)]["post_mean"][i].float()
            _img(axs[r, c], torch.cat([m[0], m[1]], 1).clamp(0, 1))
            axs[r, c].set_title(f"{n}\nMSE {v:.3f}" if r == 0 else f"MSE {v:.3f}", fontsize=9)
    fig.suptitle(f"Largest losses of '{worse}' vs '{ref}', mask = {mode}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", choices=["table", "rho", "figures"])
    p.add_argument("--model", default="vae", choices=["ae", "ae_cls", "vae"])
    p.add_argument("--pair", type=int, nargs=2, default=[2, 7])
    p.add_argument("--n-examples", type=int, default=100)
    p.add_argument("--n-chains", type=int, default=8)
    p.add_argument("--anneal", type=int, default=2000,
                   help="likelihood-tempered steps before warm-up (0 = off)")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--keep", type=int, default=1000)
    p.add_argument("--thin", type=int, default=20)
    p.add_argument("--step-size", type=float, default=3e-3)
    p.add_argument("--sigma-obs", type=float, default=0.1)
    p.add_argument("--epsilon", type=float, default=0.1, help="Sinkhorn epsilon (cost rescaled to mean 1)")
    p.add_argument("--n-per-label", type=int, default=1000)
    p.add_argument("--shrink", type=float, default=0.1, help="covariance shrinkage toward diagonal")
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, help="result path for table or rho")
    p.add_argument("--adapt-rate", type=float, default=0.0,
                   help="> 0: per-chain step sizes adapted towards 57%% acceptance during anneal and "
                        "warm-up (files get an 'adapt_' tag). 0 = fixed --step-size")
    p.add_argument("--core", action="store_true",
                   help="table: only N(0,I), p_A p_B and the OT joint prior "
                        "(saved as table_core_*.pt; used for the multi-pair figures)")
    args = p.parse_args()
    if args.output is not None and args.study == "figures":
        p.error("--output applies to table and rho")
    {"table": study_table, "rho": study_rho, "figures": make_figures}[args.study](args)


if __name__ == "__main__":
    main()
