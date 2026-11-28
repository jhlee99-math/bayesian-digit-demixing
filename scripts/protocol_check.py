"""Is the OT gain a property of the posterior or of the sampler setup?

Re-runs A (class only) vs B (class + OT) on the 100 problems of the main table
under four sampler protocols, with common random numbers for A and B:

    init  N(0, I)  or  class-prior samples
    step  fixed 3e-3 (main table)  or  per-chain adaptive (warm-start study)

    python scripts/protocol_check.py --pair 5 6 --mask random
"""

import argparse
import sys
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



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", type=int, nargs=2, default=[5, 6])
    p.add_argument("--mask", default="random")
    p.add_argument("--n-examples", type=int, default=100)
    p.add_argument("--n-chains", type=int, default=8)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = p.parse_args()

    device = get_device()
    set_seed(0)
    model, train_ds, test_ds = prepare_mnist_model("vae", device=device)
    pair = tuple(args.pair)
    st = fit_pair_coupling(model, train_ds, pair, n_per_label=1000, epsilon=0.1, n_iters=500, device=device)
    priors = {"A class only": GaussianPrior.from_pair_coupling(st, 0.0, 0.1),
              "B class + OT": GaussianPrior.from_pair_coupling(st, 1.0, 0.1)}
    problems = make_problems(PairSampler(test_ds), [pair], args.n_examples, mask_mode=args.mask,
                             keep_prob=0.5, sigma_obs=0.1, device=device, seed=0)
    E, C = len(problems), args.n_chains

    out = {}
    for init in ["N(0,I)", "class prior"]:
        for step in ["fixed 3e-3", "adaptive"]:
            for seed in args.seeds:
                torch.manual_seed(seed)
                z0 = (torch.randn(E * C, 2 * model.latent_dim, device=device) if init == "N(0,I)"
                      else priors["A class only"].sample(E * C))
                mse = {}
                for name, prior in priors.items():
                    torch.manual_seed(seed + 7)
                    r = run_scheduled(model, prior, prior, problems, z0, args.steps, h0=3e-3,
                                      adapt_rate=0.0 if step.startswith("fixed") else 0.05,
                                      device=device)
                    m, _ = summarise(model, priors["A class only"], problems, r, C)
                    mse[name] = m["mse_truth"]
                out[(init, step, seed)] = mse
                d = mse["B class + OT"] - mse["A class only"]
                print(f"init {init:<12s} step {step:<10s} seed {seed}  A {mse['A class only'].mean():.4f}"
                      f"  B {mse['B class + OT'].mean():.4f}  B−A {d.mean():+.4f} ± "
                      f"{d.std(ddof=1) / np.sqrt(len(d)):.4f}  ({100 * d.mean() / mse['A class only'].mean():+.1f}%)",
                      flush=True)
    path = RESULTS_DIR / f"protocol_check_vae_{pair[0]}{pair[1]}_{args.mask}.pt"
    save_result(dict(args=vars(args), runs=out), path)


if __name__ == "__main__":
    main()
