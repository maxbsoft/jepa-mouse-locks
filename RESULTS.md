# Results

Every experiment was preregistered (hypothesis plus the condition that refutes it) before it was run. Test
levels are never seen in training. Small numbers of seeds: read these as exploration unless a statistical test
is quoted.

Metrics used below:

- **success**: share of new levels where the mouse reached the cheese within the step limit;
- **imagination**: median number of world-model predictions per episode;
- **press_ok**: after the mouse steps on a button, the predicted latent is closer to "door toggled" than to the
  counterfactual "nothing happened". This shows whether the model learned the button at all;
- **route ok**: replay the oracle's route in imagination, decode where the mouse ends up, compare with reality.

## World 13×13

### EXP-0003: subgoals in a learned JEPA world model

The model is trained on random walks only. Results are on 50 new levels per depth; depth is the number of doors.

| planner | d0 | d1 | d2 | d3 |
|---|---|---|---|---|
| oracle | 100% | 100% | 100% | 100% |
| goal-conditioned BC (no model) | 28% | 0% | 2% | 2% |
| CEM to the goal image | 48% | 16% | 14% | 6% |
| flat BFS in imagination | 100% | **94%** | **70%** | **48%** |
| hierarchical (landmarks + BFS tactics) | 100% | 66% | 52% | 40% |

- **CEM does not find subgoals.** On the same model where search reaches 94/70/48%, CEM reaches 16/14/6% and
  spends 100–300× more predictions. Minimising distance to the goal image never rewards "walk away to a button".
- **The world model matters more than the planner.** With a step model that has not learned doors, flat BFS
  reaches only 28/4/2%.
- **Pitfalls on the way:**
  - partial collapse: the latent encoded walls but not the mouse, so prediction was "perfect" because nothing
    moved;
  - the button was ignored because it is a rare one-tile event;
  - **fixes:** a per-tile separation loss, an inverse-dynamics head that sees both latents, and *event replay*
    (25% of windows around surprising events).
- The cost of flat search explodes with depth: 203 → 628 → 1 780 → 29 376 predictions.

### EXP-0004: diverse starts (refuted)

The idea was to start some walks with the first k doors already open, so that late-chain states appear more
often. It did not help: route ok got worse, and press_ok fell to 0 in 2 of 3 seeds because the first button was
pressed half as often. The main problem was seed instability, not coverage.

### EXP-0005: hierarchy beats flat search on long chains (confirmed at depth 3)

Setup:

- 5 seeds; 3 learned the button (press_ok ≥ 0.5, selected on the training distribution before the exam);
- 100 new levels per depth, the same levels for both planners;
- fixed budgets: flat 6000 states per thought; strategy 60 expansions, tactics 800 states.

| depth | pairs | hierarchical | flat BFS | exact McNemar p | median imagination, hier / flat |
|---|---|---|---|---|---|
| 2 | 300 | 46% | 40% | 0.10 | 3 577 / 25 652 |
| **3** | **300** | **43%** | **26%** | **≈ 2·10⁻⁷** | **6 768 / 107 282** |

Hierarchy wins on every model at depth 3, and it uses 16× less imagination. This is the shape of LeCun's
argument: the longer the chain of subgoals, the more a two-level planner pays off.

### EXP-0006: pretrain without actions, then learn actions (confirmed)

Stage 0 is masked pretraining on 4-frame clips without actions:

- about 40% of tiles hidden in 4×4 blocks;
- an EMA teacher (0.996) and a light VICReg term.

Then the encoder is frozen and an action-conditioned predictor is trained on top, as in V-JEPA 2-AC. Seeds and
everything else match EXP-0005.

| | button learned | route ok, median d2 / d3 | flat BFS at d3 (20 levels, median) |
|---|---|---|---|
| trained from scratch | 3 / 5 seeds | 42% / 18% | 35% |
| **masked pretraining, frozen** | **5 / 5 seeds** | **75% / 73%** | **80%** |

The two seeds that never learned the button from scratch (press_ok 0) became the best models after pretraining
(0.97–0.98). None of the anti-collapse tricks were needed at the action stage.

Caveat for EXP-0005: with this better step model, flat search beats the hierarchy again at depth 3 (80% vs 55%).
The jump predictor learns worse on the frozen encoder. The hierarchy result needs a retest in a world where
flat search runs out of budget.

## Mouse and Locks, 64×64 ARC frames

### EXP-0007: JEPA vs pixel prediction under TV noise (refuted in our implementation)

The design is 2 × 2: model {JEPA, pixel} × wall noise {off, on}, with 2 seeds each.

- **Data:** 30 000 levels × 400 steps = 12 M transitions. 60% random walks, 10% expert, 30% mixed.
- **Encoder:** 64×64 → 16×16×32 latent grid.
- **JEPA:** masked pretraining without actions, then a frozen encoder and an action predictor.
- **Pixel model:** encoder + predictor + decoder trained with cross-entropy on future frames. It imagines
  through pictures: predict, decode, re-encode.
- **Exam:** 20 new levels per depth, BFS in imagination, real step budget and lives.

| model | press_ok | exam d1 / d2 / d3 |
|---|---|---|
| **pixel, no noise** (2 seeds) | 96%, 82% | **100/90/80%**, 100/70/75% |
| **pixel, wall noise** (2 seeds) | 48%, 45% | **0/0/0%**, 0/0/0% |
| best JEPA (lr 2e-4), no noise | 59% | 5% at d1, search blows up |
| best JEPA (lr 2e-4), wall noise | 3% | 15/0/0% |
| JEPA without VICReg, or trained end to end | 0% | 0%: collapse, the latent loses the mouse |

- **Half of the argument is confirmed.** Without noise the pixel model is nearly perfect, because snapping every
  imagined step back to a drawn frame removes drift. With flickering walls it drops to 0%: its pictures never
  match the noisy reality, so "expected vs observed" breaks at every step.
- **The other half is not.** Our small JEPA did not learn to ignore the noise. We found a dilemma:
  - with VICReg (variance per latent cell), the encoder encodes the noise, because noise is free variance;
  - without VICReg, the latent collapses and loses the mouse.
- **Why the action predictor plateaued without noise:**
  - learning rate too high;
  - "teleport" transitions (losing a life or RESET jumps the mouse to the start) that teach the model to hedge
    everywhere, now masked out of the loss;
  - 5-px game cells versus 4-px encoder patches, fixed with CoordConv;
  - HUD rows leaking into latent distances.

Next ideas: VICReg over channels instead of cells, so that noise stops being free; masked prediction of future
frames (closer to V-JEPA); comparing states through the location and door probes instead of the full latent.
