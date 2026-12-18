#!/usr/bin/env bash
# 64x64 Mouse and Locks (EXP-0007). Run from the repo root on a GPU (about 3 h on one RTX 4090 for all arms).
set -e
cd mouse_locks
python -m pytest -q tests_env.py
python gen_data.py --out data/train --levels 30000 --steps 400 --seed 1 --workers 24
python gen_data.py --out data/test --levels 2000 --steps 200 --seed 900000 --workers 24

for nz in 0 1; do
  # pixel world model (imagines through decoded frames)
  python wm64.py train --arm pixel --noise $nz --seed 0 --coord 1 --event-frac 0.25 --out ../runs/pixel_n$nz
  python wm64.py eval --out ../runs/pixel_n$nz --test data/test.npz --n-eval 20
  # JEPA: stage 0 masked pretraining, then frozen encoder + action predictor (best setting: lr 2e-4, longer stage 1)
  python wm64.py train --arm jepa --noise $nz --seed 0 --coord 1 --event-frac 0.25 --lr 2e-4 --steps1 20000 --out ../runs/jepa_n$nz
  python wm64.py eval --out ../runs/jepa_n$nz --test data/test.npz --n-eval 20
done
