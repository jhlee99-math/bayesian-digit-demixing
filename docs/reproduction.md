# Reproduce the experiments

[Project overview](../README.md) · [Model and sampler](method.md) · [Experiments](experiments.md)

## Install and run a small check

Run the commands from the repository root. The first run downloads MNIST to `data/` and trains a VAE if a matching cached model is unavailable. Models are cached in `checkpoints/`. The code uses CUDA, Apple MPS or CPU as available.

```bash
python -m pip install -r requirements.txt
python scripts/coupling_study.py table --pair 2 7 --core --adapt-rate 0.05 \
  --n-examples 3 --n-chains 2 --anneal 40 --warmup 20 --keep 40 --thin 2 \
  --output results/smoke.pt
```

This check runs three priors with each of the four masks under a short sampling budget. It writes one tensor file containing per-example metrics and posterior summaries. This check exercises the pipeline. The reported benchmark uses 100 mixtures per pair and mask, eight chains per mixture, and 4,000 steps per chain. The default schedule spends 2,000 steps annealing, 1,000 warming up, and 1,000 sampling.

## Reproduce the main results

Run this block in Bash. The table command saves the data needed for the main figures. The observation-rate sweep saves a second data file for the 2+7 pair.

```bash
for pair in "0 1" "1 7" "2 7" "3 8" "4 9" "5 6"; do
  read -r a b <<< "$pair"
  python scripts/coupling_study.py table --pair "$a" "$b" --core --adapt-rate 0.05
done
python scripts/coupling_study.py rho --pair 2 7 --core --adapt-rate 0.05
python scripts/readme_figures.py --pair 2 7
```

The compute stages write `results/table_core_adapt_vae_<pair>.pt` and `results/rho_core_adapt_vae_27.pt`. Figure generation reads those files. It writes PNGs under `results/figures/` and updates the pair summary when several pair results are available. For the main figures, the script uses the 2 + 7 random mask and the upper median case by posterior-mean MSE among the benchmark mixtures. Raw run files and trained checkpoints are generated locally.

## Reproduce the sampler controls

```bash
python scripts/protocol_check.py --pair 5 6 --mask random
python scripts/warmstart_study.py
python scripts/warmstart_study.py figures
```

The first command compares fixed and adaptive steps with two initialization distributions. The second runs the matched-budget study. The figure command reads their saved results and rebuilds the protocol and warm-start tables and PNGs.

## Repository layout

| Path | Role |
| --- | --- |
| [demix/](../demix/) | Models, data, priors, MALA and diagnostics |
| [scripts/](../scripts/) | Benchmark and figure commands |
| [demixing.ipynb](../demixing.ipynb) | Interactive training and inference walkthrough |
| [results/](../results/) | Checked-in tables and selected figures |
