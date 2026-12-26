# OSP-RDW-Exact-Reproduction

This repository contains the current working snapshot of our reproduction and
extension of:

> Sang-Bin Jeon et al. **Dynamic Optimal Space Partitioning for Redirected
> Walking in Multi-User Environment.** ACM TOG / SIGGRAPH 2022.

The snapshot includes the OSP environment and SAC training pipeline, evaluation
utilities, controllers, and the later prediction/partition experiments developed
in this workspace. It intentionally excludes checkpoints, logs, evaluation
outputs, caches, and other generated artifacts.

## Layout

```text
.
├── main_train.py                 # SAC training entry point
├── main_eval.py                  # experiment/evaluation entry point
├── plot_training_progress.py     # training-curve plotting
├── demo_visualize*.py            # partition visualizations
├── config/                       # constants and experiment configurations
├── envs/                         # physical/virtual spaces, users, controllers
├── partitioning/                 # Voronoi, power-diagram, uniform partitions
├── prediction/                   # prediction helpers used by experiments
├── rl/                           # OSP Gym environment and SAC implementation
├── training/                     # trainer and curriculum scheduler
├── evaluation/                   # simulation drivers and metrics
└── tests/                        # standalone regression tests
```

## Quick start

Use Python 3.10+ and install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the regression tests:

```bash
python tests/run_all.py
```

Train on CPU:

```bash
python main_train.py \
  --num-users 2 \
  --room-size 10 \
  --total-episodes 10 \
  --episode-steps 5400 \
  --device cpu \
  --checkpoint-dir ./checkpoints_smoke
```

Train on a CUDA device:

```bash
python main_train.py \
  --num-users 2 \
  --room-size 10 \
  --total-episodes 200 \
  --device cuda \
  --checkpoint-dir ./checkpoints
```

Resume an interrupted run:

```bash
python main_train.py \
  --num-users 2 \
  --room-size 10 \
  --total-episodes 200 \
  --device cuda \
  --resume \
  --checkpoint-dir ./checkpoints
```

Run the original evaluation interface:

```bash
python main_eval.py --experiment E1 --runs 10
```

## Notes

- The OSP policy is trained for the chosen user count, room, and local
  controller; keep those settings consistent between training and evaluation.
- `R2MPE`, APF-SC, and prediction-related modules are research extensions kept
  in this snapshot. They are separate from the original OSP baseline.
- Keep model weights and large evaluation outputs outside normal Git history.
  Publish them as release assets or store them in object storage.
