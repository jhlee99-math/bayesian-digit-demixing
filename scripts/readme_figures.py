"""Figures for README.md, drawn from the saved coupling-study results.

    python scripts/readme_figures.py --pair 2 7 --model vae

Reads results/{table,rho}_{model}_{ab}.pt and writes results/figures/readme_*.png.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIG = RESULTS / "figures"

# Palette (categorical slots in fixed order) + neutral inks
BASE, INDEP, OT, PAPER = "#8d8b86", "#2a78d6", "#eb6834", "#e34948"
INK, INK2, GRID, SURF = "#1d1d1b", "#6b6a66", "#e6e5e1", "#ffffff"
HIDDEN = np.array([0.13, 0.16, 0.26])        # colour of unobserved pixels

N01, PAPB, JOINT, LAM100 = ("N(0,I) baseline", "class indep  p_A p_B",
                            "class OT joint (ρ=1)", "disp OT diag (λ=100)")
SHOW = PAPB          # prior shown in the example / uncertainty figures (the class prior)
LABEL = {N01: "N(0, I)", PAPB: "class prior  p_A·p_B", JOINT: "class prior + OT coupling",
         LAM100: "OT displacement, λ=100"}
MASKS = ["full", "center", "random", "stripe"]
MASK_LABEL = {"full": "full", "center": "center 14×14", "random": "random 50%", "stripe": "stripes"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "savefig.facecolor": SURF, "savefig.dpi": 160,
})


def f32(t):
    return np.asarray(t.float() if torch.is_tensor(t) else t, dtype=np.float32)


def observed_rgb(y, mask):
    """Observed pixels in grey, unobserved ones in a dark blue tint."""
    g = np.clip(f32(y), 0, 1.0)[..., None].repeat(3, -1)
    if mask is None:
        return g
    m = f32(mask)[..., None]
    return m * g + (1 - m) * HIDDEN


def pair_img(a, b, gap=2, fill=0.0):
    a, b = np.clip(f32(a), 0, 1), np.clip(f32(b), 0, 1)
    return np.concatenate([a, np.full((a.shape[0], gap), fill), b], 1)


def show(ax, img, cmap="gray", vmax=1.0):
    ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def pick_examples(res, mode, k, quantile=(0.1, 0.5)):
    """Representative examples: ranked by posterior-mean MSE of the displayed prior,
    taken from the given quantile band (not the single best)."""
    mse = res["runs"][(SHOW, mode)]["metrics"]["mse_post_mean"]
    order = np.argsort(mse)
    lo, hi = (int(q * len(order)) for q in quantile)
    return order[np.linspace(lo, hi, k).astype(int)]


# --------------------------------------------------------------------------- #
def hero(res, path, per_mask=2):
    rows = [(m, i) for m in MASKS for i in pick_examples(res, m, per_mask)]
    fig, axs = plt.subplots(len(rows), 4, figsize=(8.6, 1.2 * len(rows)),
                            gridspec_kw=dict(width_ratios=[1, 2.07, 2.07, 2.07], wspace=0.06,
                                             hspace=0.08))
    titles = ["observed  y", "ground truth  x₁ | x₂", "posterior mean", "posterior std"]
    for r, (mode, i) in enumerate(rows):
        pr, run = res["problems"][mode], res["runs"][(SHOW, mode)]
        mask = None if pr["mask"] is None else pr["mask"][i, 0]
        mean, std = run["post_mean"][i], run["post_std"][i]
        show(axs[r, 0], observed_rgb(pr["y"][i, 0], mask))
        show(axs[r, 1], pair_img(pr["x1"][i, 0], pr["x2"][i, 0]))
        show(axs[r, 2], pair_img(mean[0], mean[1]))
        show(axs[r, 3], pair_img(std[0] / 0.4, std[1] / 0.4), cmap="magma")
        if r % per_mask == 0:
            axs[r, 0].set_ylabel(MASK_LABEL[mode], rotation=0, ha="right", va="center",
                                 color=INK, fontsize=10, labelpad=8)
        if r == 0:
            for ax, t in zip(axs[0], titles):
                ax.set_title(t, fontsize=10, pad=6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def prior_ladder(res, path):
    names = [N01, PAPB, JOINT]
    colors = [BASE, INDEP, OT]
    fig, axs = plt.subplots(1, len(MASKS), figsize=(11, 3.1), sharey=False)
    for ax, mode in zip(axs, MASKS):
        vals, ses = [], []
        for n in names:
            v = res["runs"][(n, mode)]["metrics"]["mse_post_mean"]
            vals.append(v.mean()); ses.append(v.std(ddof=1) / np.sqrt(len(v)))
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, height=0.62, color=colors, edgecolor=SURF, linewidth=2)
        ax.errorbar(vals, y, xerr=ses, fmt="none", ecolor=INK2, elinewidth=1, capsize=0)
        for yy, v, e in zip(y, vals, ses):
            ax.text(v + e + max(vals) * 0.03, yy, f"{v:.4f}", va="center", fontsize=9, color=INK)
        gain = 1 - vals[1] / vals[0]              # class prior vs N(0, I)
        ax.set_title(f"{MASK_LABEL[mode]}", loc="left", pad=20)
        ax.text(0.0, 1.03, f"−{gain:.0%} error vs N(0, I)", fontsize=9, color=INK2,
                va="bottom", transform=ax.transAxes)
        ax.set_xlim(0, max(vals) * 1.38)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[n] for n in names] if ax is axs[0] else [])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    fig.supxlabel("posterior-mean MSE  (lower is better, bars ± 1 SE over 100 test mixtures)",
                  fontsize=9, color=INK2)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def obs_rate_curve(res, path):
    runs = res["runs"]
    kps = list(dict.fromkeys(k[1] for k in runs))
    series = [(N01, BASE, "N(0, I)", "--"), ("ρ=0", INDEP, "class prior  p_A·p_B  (ρ=0)", "-"),
              ("ρ=1", OT, "class prior + OT coupling  (ρ=1)", "-")]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))

    ax = axs[0]
    for n, c, lab, ls in series:
        m = np.array([runs[(n, k)]["metrics"]["mse_post_mean"].mean() for k in kps])
        se = np.array([runs[(n, k)]["metrics"]["mse_post_mean"].std(ddof=1)
                       / np.sqrt(len(runs[(n, k)]["metrics"]["mse_post_mean"])) for k in kps])
        ax.fill_between(kps, m - se, m + se, color=c, alpha=0.15, lw=0)
        ax.plot(kps, m, ls, color=c, lw=2, marker="o", ms=5, mec=SURF, mew=1.5, label=lab)
    ax.set_xscale("log"); ax.set_xticks(kps); ax.set_xticklabels([f"{k:.0%}" for k in kps])
    ax.minorticks_off()
    ax.set_xlabel("fraction of observed pixels")
    ax.set_ylabel("posterior-mean MSE")
    ax.set_title("Error vs observation rate", loc="left")
    ax.grid(color=GRID, lw=0.8); ax.legend(frameon=False, fontsize=8.5)

    ax = axs[1]
    for n, c, lab in [("ρ=0", INDEP, "class prior"), ("ρ=1", OT, "+ OT coupling")]:
        rel = np.array([1 - runs[(n, k)]["metrics"]["mse_post_mean"].mean()
                        / runs[(N01, k)]["metrics"]["mse_post_mean"].mean() for k in kps])
        ax.plot(kps, 100 * rel, color=c, lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
        ax.annotate(lab, (kps[-1], 100 * rel[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ticks = [k for k in kps if k != 0.35]
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([f"{k:.0%}" for k in ticks])
    ax.minorticks_off()
    ax.set_xlim(kps[0] * 0.85, kps[-1] * 2.6)
    ax.set_xlabel("fraction of observed pixels")
    ax.set_ylabel("error reduction vs N(0, I)  [%]")
    ax.set_title("Gain over the uninformed prior", loc="left")
    ax.grid(color=GRID, lw=0.8)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def uncertainty(res, path, mode="center", k=4):
    pr, run = res["problems"][mode], res["runs"][(SHOW, mode)]
    corr = run["metrics"]["std_err_corr"]
    idx = np.argsort(corr)[::-1][int(0.2 * len(corr)):][:k]   # well-calibrated but not the very top
    fig, axs = plt.subplots(k, 4, figsize=(8.6, 1.22 * k),
                            gridspec_kw=dict(width_ratios=[1, 2.07, 2.07, 2.07], wspace=0.06,
                                             hspace=0.08))
    titles = ["observed  y", "posterior mean", "posterior std", "actual |error|"]
    for r, i in enumerate(idx):
        mask = None if pr["mask"] is None else pr["mask"][i, 0]
        mean, std = run["post_mean"][i].float(), run["post_std"][i].float()
        gt = torch.stack([pr["x1"][i, 0], pr["x2"][i, 0]]).float()
        err = (mean - gt).abs()
        show(axs[r, 0], observed_rgb(pr["y"][i, 0], mask))
        show(axs[r, 1], pair_img(mean[0], mean[1]))
        show(axs[r, 2], pair_img(std[0] / 0.4, std[1] / 0.4), cmap="magma")
        show(axs[r, 3], pair_img(err[0] / 0.8, err[1] / 0.8), cmap="magma")
        axs[r, 3].text(1.03, 0.5, f"r = {corr[i]:.2f}", transform=axs[r, 3].transAxes,
                       va="center", fontsize=9, color=INK2)
    for ax, t in zip(axs[0], titles):
        ax.set_title(t, fontsize=10, pad=6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def portfolio_case(res, hero_path, uncertainty_path):
    """Draw one representative masked mixture and its posterior uncertainty."""
    mode = "random"
    problem = res["problems"][mode]
    run = res["runs"][(SHOW, mode)]
    mse = run["metrics"]["mse_post_mean"]
    # Use the upper median so the same case represents both figures.
    index = np.argsort(mse, kind="stable")[len(mse) // 2]
    truth = np.stack([f32(problem[name][index, 0]) for name in ("x1", "x2")])
    mean = f32(run["post_mean"][index])
    std = f32(run["post_std"][index])
    error = np.abs(mean - truth)
    observed = observed_rgb(problem["y"][index, 0], problem["mask"][index, 0])

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.2),
                             gridspec_kw={"width_ratios": [28, 58, 58]})
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.20, top=0.83, wspace=0.12)
    for axis, title, image in zip(
        axes,
        ("Observed mixture", "Posterior mean", "True digits"),
        (observed, pair_img(*mean), pair_img(*truth)),
    ):
        show(axis, image)
        axis.set_title(title, pad=7)
    fig.text(0.03, 0.055, "Random 50% mask · Navy marks unobserved pixels", color=INK2)
    fig.savefig(hero_path)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.05),
                             gridspec_kw={"width_ratios": [1, 1, 0.045]})
    fig.subplots_adjust(left=0.03, right=0.94, bottom=0.20, top=0.82, wspace=0.10)
    for axis, title, values in zip(
        axes[:2], ("Posterior standard deviation", "Absolute reconstruction error"), (std, error),
    ):
        # Both maps use the same fraction-of-full-intensity scale.
        show(axis, pair_img(*values), cmap="magma")
        axis.set_title(title, pad=7)
    bar = fig.colorbar(axes[0].images[0], cax=axes[-1], ticks=[0, 0.5, 1])
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    fig.text(0.03, 0.055, "Same two digits · Both maps share a 0–1 pixel-intensity scale", color=INK2)
    fig.savefig(uncertainty_path)
    plt.close(fig)
    print("wrote", hero_path, "and", uncertainty_path)


# --------------------------------------------------------------------------- #
# Multi-pair figures
# --------------------------------------------------------------------------- #
def load_pairs(model, adapt=True):
    """{(a, b): table result} for every pair with a full or core table on disk.
    adapt=True uses the adaptive-step runs (table_core_adapt_*), False the fixed-step ones."""
    out = {}
    for f in sorted(RESULTS.glob(f"table_*{model}_*.pt")):
        if ("adapt" in f.stem) != adapt:
            continue
        ab = f.stem.rsplit("_", 1)[-1]
        pair = (int(ab[0]), int(ab[1]))
        if pair in out and "core" in f.stem:             # prefer the full table
            continue
        res = torch.load(f, weights_only=False)
        if all(m in res["problems"] for m in MASKS):     # skip runs still in progress
            out[pair] = res
    return dict(sorted(out.items()))


def pair_label(pair):
    return f"{pair[0]} + {pair[1]}"


def pairs_gallery(results, path):
    """One row per digit pair, one column per mask: observed y -> posterior mean x1 | x2."""
    pairs = list(results)
    fig, axs = plt.subplots(len(pairs), 4, figsize=(13, 1.12 * len(pairs)),
                            gridspec_kw=dict(wspace=0.08, hspace=0.1))
    axs = np.atleast_2d(axs)
    for r, pair in enumerate(pairs):
        res = results[pair]
        for c, mode in enumerate(MASKS):
            i = pick_examples(res, mode, 1, quantile=(0.25, 0.25))[0]
            pr, run = res["problems"][mode], res["runs"][(SHOW, mode)]
            mask = None if pr["mask"] is None else pr["mask"][i, 0]
            obs = observed_rgb(pr["y"][i, 0], mask)
            mean = np.clip(f32(run["post_mean"][i]), 0, 1)
            arrow = np.ones((28, 6, 3))
            sep = np.ones((28, 2, 3))
            img = np.concatenate([obs, arrow, mean[0][..., None].repeat(3, -1), sep,
                                  mean[1][..., None].repeat(3, -1)], 1)
            show(axs[r, c], img)
            if r == 0:
                axs[r, c].set_title(f"{MASK_LABEL[mode]}", fontsize=10, pad=6)
        axs[r, 0].set_ylabel(pair_label(pair), rotation=0, ha="right", va="center",
                             color=INK, fontsize=11, labelpad=10)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def _mse(res, name, mode):
    return res["runs"][(name, mode)]["metrics"]["mse_post_mean"]


def pairs_priors(results, path):
    """Grouped bars: posterior-mean MSE per digit pair, one panel per mask."""
    pairs = list(results)
    names, colors = [N01, PAPB, JOINT], [BASE, INDEP, OT]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    x = np.arange(len(pairs))
    w = 0.27
    for ax, mode in zip(axs.flat, MASKS):
        for j, (n, c) in enumerate(zip(names, colors)):
            v = np.array([_mse(results[p], n, mode).mean() for p in pairs])
            se = np.array([_mse(results[p], n, mode).std(ddof=1) / np.sqrt(len(_mse(results[p], n, mode)))
                           for p in pairs])
            ax.bar(x + (j - 1) * w, v, w, color=c, edgecolor=SURF, linewidth=1.5,
                   label=LABEL[n])
            ax.errorbar(x + (j - 1) * w, v, yerr=se, fmt="none", ecolor=INK2, elinewidth=0.9)
        ax.set_title(MASK_LABEL[mode], loc="left")
        ax.set_xticks(x); ax.set_xticklabels([pair_label(p) for p in pairs])
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    for ax in axs[:, 0]:
        ax.set_ylabel("posterior-mean MSE")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.03), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def pairs_gain_heatmap(results, path):
    """Left: error reduction of the class prior vs N(0,I).
    Right: extra reduction from the OT coupling vs the class prior, with paired-SE markers."""
    pairs = list(results)
    cls = np.zeros((len(pairs), len(MASKS)))
    ot = np.zeros_like(cls)
    z = np.zeros_like(cls)
    for r, p in enumerate(pairs):
        for c, m in enumerate(MASKS):
            a, b, j = _mse(results[p], N01, m), _mse(results[p], PAPB, m), _mse(results[p], JOINT, m)
            cls[r, c] = 100 * (1 - b.mean() / a.mean())
            ot[r, c] = 100 * (1 - j.mean() / b.mean())
            d = j - b
            z[r, c] = -d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 0.55 * len(pairs) + 1.6))
    lim = max(abs(ot).max(), 1)
    panels = [(axs[0], cls, "Blues", 0, max(cls.max(), 1), "class prior vs N(0, I)"),
              (axs[1], ot, "RdBu", -lim, lim, "+ OT coupling vs class prior")]
    for ax, M, cmap, lo, hi, title in panels:
        im = ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        for r in range(len(pairs)):
            for c in range(len(MASKS)):
                v = M[r, c]
                star = ""
                if M is ot:
                    star = "**" if abs(z[r, c]) > 3.1 else "*" if abs(z[r, c]) > 2 else ""
                frac = (v - lo) / (hi - lo + 1e-9)
                light = frac > 0.72 if M is cls else (frac > 0.8 or frac < 0.2)
                ax.text(c, r, f"−{v:.0f}%{star}" if v >= 0 else f"+{-v:.0f}%{star}",
                        ha="center", va="center", fontsize=9.5,
                        color="white" if light else INK)
        ax.set_xticks(range(len(MASKS))); ax.set_xticklabels([MASK_LABEL[m] for m in MASKS])
        ax.set_yticks(range(len(pairs))); ax.set_yticklabels([pair_label(p) for p in pairs])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left")
    axs[0].set_ylabel("digit pair")
    fig.text(0.5, -0.02, "cells: change in posterior-mean MSE (100 test mixtures each).   * |paired z| > 2 (uncorrected),  "
             "** |z| > 3.1 (Bonferroni over 24 cells)", ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)
    return pairs, cls, ot, z


def pairs_uncertainty(results, path, mode="center"):
    pairs = list(results)
    fig, axs = plt.subplots(len(pairs), 4, figsize=(8.6, 1.22 * len(pairs)),
                            gridspec_kw=dict(width_ratios=[1, 2.07, 2.07, 2.07], wspace=0.06,
                                             hspace=0.08))
    for r, pair in enumerate(pairs):
        res = results[pair]
        pr, run = res["problems"][mode], res["runs"][(SHOW, mode)]
        corr = run["metrics"]["std_err_corr"]
        i = np.argsort(corr)[::-1][len(corr) // 4]               # upper-quartile example
        mask = None if pr["mask"] is None else pr["mask"][i, 0]
        mean, std = run["post_mean"][i].float(), run["post_std"][i].float()
        gt = torch.stack([pr["x1"][i, 0], pr["x2"][i, 0]]).float()
        err = (mean - gt).abs()
        show(axs[r, 0], observed_rgb(pr["y"][i, 0], mask))
        show(axs[r, 1], pair_img(mean[0], mean[1]))
        show(axs[r, 2], pair_img(std[0] / 0.4, std[1] / 0.4), cmap="magma")
        show(axs[r, 3], pair_img(err[0] / 0.8, err[1] / 0.8), cmap="magma")
        axs[r, 0].set_ylabel(pair_label(pair), rotation=0, ha="right", va="center",
                             color=INK, fontsize=11, labelpad=10)
        axs[r, 3].text(1.03, 0.5, f"r = {corr[i]:.2f}\n(avg {np.nanmean(corr):.2f})",
                       transform=axs[r, 3].transAxes, va="center", fontsize=8.5, color=INK2)
    for ax, t in zip(axs[0], ["observed  y", "posterior mean", "posterior std", "actual |error|"]):
        ax.set_title(t, fontsize=10, pad=6)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def pairs_markdown(pairs, cls, ot, z):
    lines = ["| pair | " + " | ".join(f"{MASK_LABEL[m]}: class / +OT" for m in MASKS) + " |",
             "|---" * (len(MASKS) + 1) + "|"]
    for r, p in enumerate(pairs):
        cells = [f"−{cls[r, c]:.0f}% / {-ot[r, c]:+.1f}% (z={z[r, c]:+.1f})" for c in range(len(MASKS))]
        lines.append(f"| {pair_label(p)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vae")
    p.add_argument("--pair", type=int, nargs=2, default=(2, 7))
    args = p.parse_args()
    tag = f"{args.model}_{args.pair[0]}{args.pair[1]}"
    FIG.mkdir(parents=True, exist_ok=True)

    adapt = RESULTS / f"table_core_adapt_{tag}.pt"
    src = adapt if adapt.exists() else RESULTS / f"table_{tag}.pt"
    print("2-pair figures from", src.name)
    table = torch.load(src, weights_only=False)
    hero(table, FIG / f"readme_hero_{tag}.png")
    prior_ladder(table, FIG / f"readme_priors_{tag}.png")
    uncertainty(table, FIG / f"readme_uncertainty_{tag}.png")
    portfolio_case(table, FIG / f"readme_hero_case_{tag}.png", FIG / f"readme_uncertainty_case_{tag}.png")

    rho_adapt, rho_fixed = RESULTS / f"rho_core_adapt_{tag}.pt", RESULTS / f"rho_{tag}.pt"
    if rho_adapt.exists():
        obs_rate_curve(torch.load(rho_adapt, weights_only=False), FIG / f"readme_obs_rate_{tag}.png")
        if rho_fixed.exists():
            obs_rate_curve(torch.load(rho_fixed, weights_only=False), FIG / f"readme_obs_rate_fixed_{tag}.png")
    elif rho_fixed.exists():
        obs_rate_curve(torch.load(rho_fixed, weights_only=False), FIG / f"readme_obs_rate_{tag}.png")

    results = load_pairs(args.model, adapt=True) or load_pairs(args.model, adapt=False)
    if len(results) > 1:
        m = args.model
        pairs_gallery(results, FIG / f"readme_pairs_gallery_{m}.png")
        pairs_priors(results, FIG / f"readme_pairs_priors_{m}.png")
        pairs_uncertainty(results, FIG / f"readme_pairs_uncertainty_{m}.png")
        md = pairs_markdown(*pairs_gain_heatmap(results, FIG / f"readme_pairs_gain_{m}.png"))
        (RESULTS / f"pairs_{m}.md").write_text(md + "\n")
        print(md)


if __name__ == "__main__":
    main()
