"""OT as an inference aid: class-only vs class+OT vs OT warm start, per compute budget.

    A  class only     explore + target with p_A p_B
    B  class + OT     explore + target with the OT joint prior (a different posterior)
    C  OT warm start  explore with the OT joint prior, then target p_A p_B

All methods share the problems, the class-prior initialisation, the random seed and
the step-size adaptation rule. A long class-only run gives the reference posterior
mean that A and C should both converge to.

    python scripts/warmstart_study.py                       # 3 default conditions
    python scripts/warmstart_study.py figures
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
from demix.experiment import make_problems  # noqa: E402
from demix.ot import fit_pair_coupling  # noqa: E402
from demix.posterior import GaussianPrior  # noqa: E402
from demix.train import prepare_mnist_model  # noqa: E402
from demix.utils import RESULTS_DIR, save_result  # noqa: E402
from demix.warmstart import run_scheduled, summarise  # noqa: E402

METHODS = {"A class only": ("class", "class"),
           "B class + OT": ("ot", "ot"),
           "C OT warm start": ("ot", "class")}
CONDITIONS = [((5, 6), "random"), ((4, 9), "random"), ((3, 8), "center")]


def out_path(args):
    return RESULTS_DIR / f"warmstart_{args.model}.pt"


def run(args):
    device = get_device()
    model, train_ds, test_ds = prepare_mnist_model(args.model, device=device)
    path = out_path(args)
    out = torch.load(path, weights_only=False) if path.exists() else dict(args=vars(args), runs={}, ref={},
                                                                         ot_seconds={})
    for pair, mode in CONDITIONS:
        cond = f"{pair[0]}+{pair[1]} {mode}"
        set_seed(args.seed)
        t0 = time.time()
        st = fit_pair_coupling(model, train_ds, pair, n_per_label=1000, epsilon=0.1, n_iters=500,
                               device=device)
        out["ot_seconds"][cond] = time.time() - t0
        priors = {"class": GaussianPrior.from_pair_coupling(st, 0.0, args.shrink),
                  "ot": GaussianPrior.from_pair_coupling(st, 1.0, args.shrink)}
        problems = make_problems(PairSampler(test_ds), [pair], args.n_examples, mask_mode=mode,
                                 keep_prob=0.5, sigma_obs=0.1, device=device, seed=args.seed + 1)
        torch.manual_seed(args.seed)
        z0 = priors["class"].sample(len(problems) * args.n_chains)

        def go(explore, target, n_steps, ref_mean=None):
            torch.manual_seed(args.seed + 7)
            r = run_scheduled(model, priors[explore], priors[target], problems, z0, n_steps,
                              n_keep=args.n_keep, device=device)
            m, mean = summarise(model, priors["class"], problems, r, args.n_chains, ref_mean=ref_mean)
            return dict(metrics=m, seconds=r.seconds, acceptance=r.acceptance,
                        step_size=r.step_size.median().item()), mean

        ref, ref_mean = go("class", "class", args.ref_steps)
        out["ref"][cond] = dict(ref, post_mean=ref_mean.half())
        print(f"{cond:<12s} reference {args.ref_steps} steps  mse {ref['metrics']['mse_truth'].mean():.4f}"
              f"  R̂>1.1 {np.mean(ref['metrics']['rhat'] > 1.1):.0%}  [{ref['seconds']:.0f}s]", flush=True)
        for name, (explore, target) in METHODS.items():
            for n in args.budgets:
                res, _ = go(explore, target, n, ref_mean)
                out["runs"][(cond, name, n)] = res
                m = res["metrics"]
                print(f"{cond:<12s} {name:<16s} N={n:<5d} mse {m['mse_truth'].mean():.4f}"
                      f"  dist_ref {m['dist_ref'].mean():.4f}  logp {np.mean(m['class_logp']):9.1f}"
                      f"  ess {np.nanmedian(m['ess']):4.0f}  modes {m['n_modes'].mean():.1f}"
                      f"  acc {res['acceptance']:.2f}  h {res['step_size']:.1e}  [{res['seconds']:.0f}s]",
                      flush=True)
            save_result(out, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", nargs="?", default="run", choices=["run", "figures"])
    p.add_argument("--model", default="vae")
    p.add_argument("--n-examples", type=int, default=20)
    p.add_argument("--n-chains", type=int, default=8)
    p.add_argument("--budgets", type=int, nargs="+", default=[500, 1000, 2000, 4000, 8000])
    p.add_argument("--ref-steps", type=int, default=32000)
    p.add_argument("--n-keep", type=int, default=100)
    p.add_argument("--shrink", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.study == "run":
        run(args)
    else:
        from warmstart_figures import make_figures
        make_figures(args)


if __name__ == "__main__":
    main()
