# Mouse and Locks: does a JEPA world model find subgoals?

A small research project on LeCun-style world models. A mouse must reach cheese that is locked behind colored
doors. A door opens only when the mouse steps on the button of the same color, and the button of door *i* lies
behind door *i − 1*. Nobody tells the agent these rules: it learns a world model from random play and then plans
in its own imagination. To win it has to discover the subgoal "press the button first", sometimes three levels deep.

Questions we test:

1. Can a JEPA world model (prediction in latent space, no pixels) learn rare causal events like "this button opens
   that far-away door" from random play alone?
2. Does planning in the learned latent space find subgoals? Is gradient-free goal-image optimisation (CEM, as in
   DINO-WM / V-JEPA 2-AC) enough, or do we need search?
3. LeCun's hierarchy claim: with long chains of subgoals, does a two-level planner (strategy over landmarks +
   step-by-step tactics) beat flat search?
4. LLM-like recipe: pretrain the encoder by masking on observation-only clips, then learn actions on top
   (V-JEPA 2-AC style). Does that make learning more stable?
5. LeCun's argument against pixel prediction: with unpredictable noise in the picture, does a JEPA beat a model
   that predicts pixels?

The short answers are in [RESULTS.md](RESULTS.md), including the hypotheses that failed.

## Two worlds

**World 13×13** ([`world13/`](world13)). A top-down grid of 3×3 rooms joined by a random spanning tree, with
0–3 doors on the path to the cheese. The observation is an 11-channel one-hot image. Every level is new.
This is where the subgoal and hierarchy results come from.

**Mouse and Locks on the ARC-AGI-3 engine** ([`mouse_locks/`](mouse_locks)). The same idea as a real game on
the official [ARCEngine](https://pypi.org/project/arcengine/): 64×64 frames, the 16-color ARC palette,
ACTION1–4. Extras:

- 4-px walls that flicker every step (TV-like noise that carries no information);
- toggle buttons (stepping on a button again closes its door);
- a step budget shown as a 1-px bar;
- lives equal to the number of doors, shown as pixels;
- a cross on death and an eating animation on a win.

A rule-based generator validates every level: it is solvable, every button is reachable before its door, and the
doors are really needed. An oracle gives the optimal path. Humans can play it in the browser, and every game
is recorded in the ARC-AGI-3-Training-Data layout.

## Quick start

Python 3.12.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# play the game yourself
cd mouse_locks && python play_server.py            # http://127.0.0.1:8770
python -m pytest -q tests_env.py                   # rules, engine parity, renderer parity

# watch the trained JEPA plan in the 13x13 world (models: see models/README.md)
cd ../world13 && python serve_live.py              # http://127.0.0.1:8765
```

Training needs a GPU. Every number in RESULTS.md was computed on rented RTX 3060 / 4090 machines on vast.ai,
about $3 in total. [`scripts/`](scripts) has the exact commands.

## Layout

| path | what |
|---|---|
| `world13/locks_env.py` | 13×13 world: level generator, rules, oracle, random walks, GPU batch env |
| `world13/lhj.py` | JEPA world model (stage 0 masked pretraining, stage 1 action predictor, stage 2 jump / reach / probes) and all planners (CEM, flat BFS in imagination, hierarchical, goal-conditioned BC) |
| `world13/diag.py`, `hprobe.py` | diagnostics: replay the oracle route in imagination; where the strategy layer goes wrong |
| `world13/analyze_pairs.py`, `merge_eval.py` | paired exact McNemar test, merging sharded evals |
| `world13/serve_live.py` | live demo: the mouse thinks with the trained model (PyTorch, CPU), the browser only draws |
| `mouse_locks/rules.py` | rules, generator, validator (R1–R5), oracle, step budget and lives |
| `mouse_locks/game.py` | the game on ARCEngine |
| `mouse_locks/fastrender.py`, `torch_render.py` | numpy and GPU renderers, pixel-identical to the engine (tested) |
| `mouse_locks/gen_data.py` | gameplay generation: explore / expert / mixed episodes, export to the official JSON layout |
| `mouse_locks/play_server.py`, `play.html` | play in the browser, recordings |
| `mouse_locks/wm64.py` | 64×64 world models: JEPA vs pixel prediction, with and without wall noise |

## License

MIT, see [LICENSE](LICENSE). ARCEngine is a separate MIT-licensed package.
