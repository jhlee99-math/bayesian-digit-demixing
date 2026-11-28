"""Reproduce the demixing benchmark tables from the command line.

Examples
--------
python scripts/run_benchmark.py --model vae --pair 2 7
python scripts/run_benchmark.py --model ae --regime sum9_only --n-examples 50 --steps 200
python scripts/run_benchmark.py --model ae_cls --pair 2 7 --priors baseline ot ot_independent
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from demix import get_device, set_seed  # noqa: E402
from demix.data import MASK_MODES, PairSampler  # noqa: E402
from demix.experiment import results_table, sweep  # noqa: E402
from demix.ot import PAIR_REGIMES, build_label_pairs, fit_displacement_prior  # noqa: E402
from demix.posterior import DisplacementMixturePrior, StandardNormalPrior  # noqa: E402
from demix.train import MODEL_KINDS, prepare_mnist_model  # noqa: E402

PRIOR_CHOICES = ("baseline", "ot", "ot_independent", "ot_normalized")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODEL_KINDS), default="vae")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--pair", type=int, nargs=2, metavar=("A", "B"), default=None)
    group.add_argument("--regime", choices=PAIR_REGIMES, default=None)
    p.add_argument("--priors", nargs="+", choices=PRIOR_CHOICES, default=["baseline", "ot"])
    p.add_argument("--masks", nargs="+", choices=MASK_MODES, default=list(MASK_MODES))
    p.add_argument("--n-examples", type=int, default=100)
    p.add_argument("--n-chains", type=int, default=4)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--step-size", type=float, default=1e-3)
    p.add_argument("--strength", type=float, default=100.0)
    p.add_argument("--var-floor", type=float, default=None,
                   help="default: 0.05 for a single pair, 0.01 for a regime")
    p.add_argument("--epsilon", type=float, default=None,
                   help="Sinkhorn epsilon; default: 0.1 for a single pair, 0.01 for a regime")
    p.add_argument("--sigma-obs", type=float, default=0.1)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    if args.regime:
        label_pairs, pair_probs = build_label_pairs(args.regime)
        var_floor = args.var_floor or 0.01
        epsilon = args.epsilon or 0.01
    else:
        label_pairs, pair_probs = [tuple(args.pair or (2, 7))], None
        var_floor = args.var_floor or 0.05
        epsilon = args.epsilon or 0.1

    model, train_ds, test_ds = prepare_mnist_model(
        args.model, latent_dim=args.latent_dim, epochs=args.epochs, device=device
    )

    def displacement(coupling):
        return fit_displacement_prior(model, train_ds, label_pairs, pair_probs,
                                      epsilon=epsilon, n_iters=200, coupling=coupling,
                                      device=device)

    priors = {}
    for name in args.priors:
        if name == "baseline":
            priors[name] = StandardNormalPrior()
        else:
            stats = displacement("independent" if name == "ot_independent" else "ot")
            priors[name] = DisplacementMixturePrior(stats, strength=args.strength,
                                                    var_floor=var_floor,
                                                    normalized=(name == "ot_normalized"))

    sampler = PairSampler(test_ds, generator=torch.Generator().manual_seed(args.seed))
    results = sweep(model, priors, sampler, label_pairs, pair_probs, mask_modes=args.masks,
                    n_examples=args.n_examples, n_chains=args.n_chains, n_steps=args.steps,
                    step_size=args.step_size, sigma_obs=args.sigma_obs, device=device)
    print()
    print(results_table(results))


if __name__ == "__main__":
    main()
