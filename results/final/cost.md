# Cost: cheap metrics, playing, and the engine speed-up

All times are CPU time on the lab server (128 cores, 4 A100 GPUs) unless marked as wall clock, and every number is
measured except where the table says "extrapolated".

## What one network costs to evaluate

| Way of evaluating | One-time cost | Cost per additional network | Source |
|---|---|---|---|
| Held-out metrics (log-loss, AUC, ... on four held-out sets, about 640,000 positions) | none | about 1 GPU-second (forward pass at about 620,000 positions per second) | `cost_timing.json` |
| Per-move regret (20,000 decision points) | rebuild the decision points with the player's own procedure and score them with the reference networks: 16 processes × 37 minutes, about 10 core-hours (this run scored all 55 networks at once) | score the network's candidates (about 450,000 positions): about 1 core-minute on one CPU core (7,600 positions per second), under 1 second on a GPU | lab run log of the decision-point rebuild; `cost_timing.json` |
| Playing: one comparison of two networks, 2,000 games | none | about 31 core-hours (55 CPU-seconds per game between two value networks) | `strength_scale.md` |
| Playing: the whole strength scale, 67,500 games, 50 networks | none | 862 core-hours in all, about 17 core-hours per network | `strength_scale.md` |

So the per-network cost of either cheap metric is about a minute or less, against about 31 core-hours for a
2,000-game comparison: roughly 2,000 times cheaper for per-move regret, and more for the held-out metrics.

## Engine speed-up

| Quantity | Before | After | Source |
|---|---|---|---|
| CPU seconds per game, 15 recorded value-player games replayed on both engines in the same period | 289 | 27 (10.9× faster) | `../engine/README.md` |
| Game results | - | identical step for step on every check (3,998 recorded games replayed; 2,000 heuristic games and 2,800 data-generation games on both engines; ts-env test suite) | `../engine/README.md` |
| Wall clock of the 67,500-game scale on one machine with 110 processes | about 3.6 days (extrapolated: 478 minutes × 10.9; not measured) | 478 minutes, 10:33-18:31 (measured) | `strength_scale.md`, lab run log |

The speed-up comes from three engine commits that make copying a game state cheap (the player copies the game
about 22 times per decision); they change no rule and no random draw. They are in ts-env `544e59a`, the commit the
submodule `third_party/ts-env` is pinned to.
