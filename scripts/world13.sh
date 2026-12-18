#!/usr/bin/env bash
# 13x13 world. Run from the repo root on a GPU. Each block is one experiment; outputs go to runs/.
set -e
cd world13

# EXP-0003/0005 recipe: train from scratch (stage 1 step model, stage 2 jump/reach/probes) + oracle-route diagnostics
python lhj.py train --out ../runs/w13_s9 --seed 9 --steps 12000 --steps2 10000 --lr 5e-4 --lr2 5e-4
python diag.py --out ../runs/w13_s9
# exam: flat BFS vs hierarchical on the same 100 levels per depth, then the paired McNemar test
python lhj.py eval --out ../runs/w13_s9 --kinds flat_bfs,hier --depths 2,3 --n-eval 100
python analyze_pairs.py ../runs

# EXP-0006 recipe: masked pretraining without actions -> frozen encoder -> action predictor
python lhj.py train --out ../runs/w13_pt_s10 --seed 10 --pretrain mask --steps0 12000 --steps 12000 --steps2 10000 --lr 5e-4 --lr2 5e-4
python diag.py --out ../runs/w13_pt_s10
python lhj.py eval --out ../runs/w13_pt_s10 --kinds flat_bfs,hier --depths 3 --n-eval 20 --eval-seed 6

# all planners on one model (EXP-0003 table): oracle, gcbc, flat_cem, flat_bfs, hier; --shard/--nshards to split
python lhj.py eval --out ../runs/w13_s9
python merge_eval.py ../runs/w13_s9
