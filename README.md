# A Unified Information-Theoretic Framework for Meta-Learning Generalization

Code for the synthetic, MNIST, CIFAR-10, Omniglot, and FC100 experiments in **“A Unified Information-Theoretic Framework for Meta-Learning Generalization.”**

## Layout

| Path | Contents |
| --- | --- |
| `main_experiments/` | Synthetic, MNIST, and CIFAR-10 training, bound estimation, and plotting |
| `revision_experiments/experiments/` | Omniglot/FC100 and Gaussian experiments |
| `revision_experiments/scripts/` | Data preparation, smoke tests, and GPU launchers |

## Setup

```bash
conda env create -f environment.yml
conda activate unified-meta-generalization
python -m pip install -e ./revision_experiments
```

## Run

Minimal synthetic training and plotting example:

```bash
cd main_experiments
python train_synthetic.py --exp_name synthetic-MLP --n 20 --seed 0 --S_seed 0 --epochs 200 --save_iter 200
python fcmi_parse_results.py --exp_name synthetic-MLP --results_dir results
PMLR_RESULTS_ROOT=results PMLR_FIGURES_ROOT=figures python pairwise_plots.py --figure synthetic --task-count 5
```

Revision experiments:

```bash
# Quick CPU check
bash revision_experiments/scripts/run_smoke.sh

# Omniglot training and summary plots
python revision_experiments/scripts/prepare_omniglot.py
GPU_LIST=0,1 bash revision_experiments/scripts/run_omniglot_revision_matrix.sh
PYTHONPATH=revision_experiments/src python revision_experiments/experiments/summarize_omniglot_matrix.py \
  --input-root revision_experiments/runs/omniglot-revision-matrix \
  --output-dir revision_experiments/runs/omniglot-revision-summary
```

The remaining FC100 and loss-bound sweep launchers are in `revision_experiments/scripts/`.
