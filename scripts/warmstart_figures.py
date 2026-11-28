"""Figures and tables for scripts/warmstart_study.py."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from readme_figures import GRID, INK, INK2, SURF

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = {"A class only": "#2a78d6", "B class + OT": "#eb6834", "C OT warm start": "#1baf7a"}
STYLE = {"A class only": "-", "B class + OT": "--", "C OT warm start": "-"}
PANELS = [("mse_truth", "MSE of posterior mean vs truth", False),
          ("dist_ref", "distance to reference posterior mean", False),
          ("class_logp", "class-posterior log density", True)]


def _series(runs, cond, name, budgets, key):
    vals = [runs[(cond, name, n)]["metrics"][key] for n in budgets]
    m = np.array([np.nanmean(v) for v in vals])
    se = np.array([np.nanstd(v, ddof=1) / np.sqrt(len(v)) for v in vals])
    return m, se


def curves(res, path):
    runs = res["runs"]
    conds = list(dict.fromkeys(k[0] for k in runs))
    names = list(dict.fromkeys(k[1] for k in runs))
    budgets = sorted({k[2] for k in runs})
    fig, axs = plt.subplots(len(PANELS), len(conds), figsize=(4.1 * len(conds), 3.0 * len(PANELS)),
                            squeeze=False)
    for c, cond in enumerate(conds):
        ref = res["ref"][cond]["metrics"]
        for r, (key, label, higher) in enumerate(PANELS):
            ax = axs[r, c]
            for n in names:
                m, se = _series(runs, cond, n, budgets, key)
                ax.fill_between(budgets, m - se, m + se, color=COLORS[n], alpha=0.14, lw=0)
                ax.plot(budgets, m, STYLE[n], color=COLORS[n], lw=2, marker="o", ms=4.5,
                        mec=SURF, mew=1.2, label=n)
            if key in ("mse_truth", "class_logp"):
                ax.axhline(np.nanmean(ref[key]), color=INK2, lw=1, ls=":",
                           label=f"reference ({res['args']['ref_steps']} steps, A)")
            ax.set_xscale("log")
            ax.set_xticks(budgets); ax.set_xticklabels([f"{b // 1000}k" if b >= 1000 else str(b)
                                                         for b in budgets])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=0.8)
            if c == 0:
                ax.set_ylabel(label + ("  ↑" if higher else "  ↓"), fontsize=9)
            if r == 0:
                ax.set_title(cond, loc="left")
            if r == len(PANELS) - 1:
                ax.set_xlabel("MALA steps per chain (budget)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def table(res):
    runs = res["runs"]
    conds = list(dict.fromkeys(k[0] for k in runs))
    names = list(dict.fromkeys(k[1] for k in runs))
    budgets = sorted({k[2] for k in runs})
    lines = []
    for cond in conds:
        ref = res["ref"][cond]
        lines += [f"\n**{cond}**  (OT fit {res['ot_seconds'][cond]:.1f}s; reference: mse "
                  f"{ref['metrics']['mse_truth'].mean():.4f}, R̂>1.1 in "
                  f"{np.mean(ref['metrics']['rhat'] > 1.1):.0%} of examples)\n",
                  "| budget | method | MSE vs truth | dist to ref | class log p | C − A: MSE (±SE) | "
                  "C − A: dist ref (±SE) | ESS | modes / 8 chains | sec |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for n_steps in budgets:
            a = runs[(cond, "A class only", n_steps)]["metrics"]
            for n in names:
                r = runs[(cond, n, n_steps)]
                m = r["metrics"]
                diff = ""
                if n.startswith("C"):
                    d1, s1 = paired(m["mse_truth"], a["mse_truth"])
                    d2, s2 = paired(m["dist_ref"], a["dist_ref"])
                    diff = f"{d1:+.4f} ± {s1:.4f} | {d2:+.4f} ± {s2:.4f}"
                else:
                    diff = " | "
                lines.append(f"| {n_steps} | {n} | {m['mse_truth'].mean():.4f} | {m['dist_ref'].mean():.4f} | "
                             f"{m['class_logp'].mean():.1f} | {diff} | {np.nanmedian(m['ess']):.0f} | "
                             f"{m['n_modes'].mean():.1f} | {r['seconds']:.0f} |")
    return "\n".join(lines)


def make_figures(args):
    res = torch.load(RESULTS / f"warmstart_{args.model}.pt", weights_only=False)
    curves(res, RESULTS / "figures" / f"warmstart_curves_{args.model}.png")
    md = table(res)
    (RESULTS / f"warmstart_{args.model}.md").write_text(md + "\n")
    print(md)
    pc = RESULTS / f"protocol_check_{args.model}_56_random.pt"
    if pc.exists():
        rows = protocol_figure(pc, RESULTS / "figures" / f"protocol_check_{args.model}_56_random.png")
        lines = ["| init | step | A class only | B class + OT | A − B (±SE, seeds averaged per problem) | z |",
                 "|---|---|---|---|---|---|"]
        lines += ["| {} | {} | {:.4f} | {:.4f} | {:+.4f} ± {:.4f} | {:+.1f} |".format(*r, r[4] / r[5]) for r in rows]
        md = "\n".join(lines)
        (RESULTS / f"protocol_check_{args.model}_56_random.md").write_text(md + "\n")
        print(md)


def protocol_figure(path_pt, path_png):
    """2x2 (init x step) check: A and B MSE per protocol, seeds averaged within problems."""
    o = torch.load(path_pt, weights_only=False)
    seeds = o["args"]["seeds"]
    cells = [(i, s) for i in ["N(0,I)", "class prior"] for s in ["fixed 3e-3", "adaptive"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    x = np.arange(len(cells))
    rows = []
    for k, (init, step) in enumerate(cells):
        A = np.mean([o["runs"][(init, step, s)]["A class only"] for s in seeds], 0)
        B = np.mean([o["runs"][(init, step, s)]["B class + OT"] for s in seeds], 0)
        d = A - B
        se = d.std(ddof=1) / np.sqrt(len(d))
        rows.append((init, step, A.mean(), B.mean(), d.mean(), se))
        for j, (v, n) in enumerate([(A, "A class only"), (B, "B class + OT")]):
            ax.bar(k + (j - 0.5) * 0.36, v.mean(), 0.36, color=COLORS[n], edgecolor=SURF, lw=1.5,
                   label=n if k == 0 else None)
        ax.text(k, max(A.mean(), B.mean()) + 0.0012,
                f"OT {-100 * d.mean() / A.mean():+.1f}%\n(z = {d.mean() / se:+.1f})",
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"init {i}\nstep {s}" for i, s in cells], fontsize=9)
    ax.set_ylabel("posterior-mean MSE")
    ax.set_ylim(0, max(r[2] for r in rows) * 1.3)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path_png, dpi=160, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path_png)
    return rows
