# Slide outline: Same AUC, Different Player (presentation 2026-12-03)

**Superseded in part.** This outline was written before the follow-up (README, evidence v and vi). Slide 8's
answer, slide 13's range table and slide 14's "in progress" items are replaced by the README's final Answer and
its range table: accuracy metrics cannot pick the strongest network; per-move regret can,
provided its judge is the game played out rather than other networks. The rest of the outline stands.

One point per slide. "Shows" lists the figure or table and the numbers on it; every number is in `results/final/`.
14 slides for a talk of about 12 minutes.

| # | Point (the slide's title as a sentence) | Shows |
|---|---|---|
| 1 | Same AUC, different player: can cheap metrics pick the best value network? | title, team |
| 2 | A value network predicts who wins; it plays by scoring every candidate one move ahead and taking the best | diagram: position → candidates → resulting positions → network scores → pick the highest; one line on *Twilight Struggle* (hidden cards, dice, ten turns) |
| 3 | We train many networks and must keep the best player, but playing is expensive | 2,000 games between two networks = about 31 CPU core-hours; a cheap metric = a minute or less per network. The question in bold |
| 4 | We compare 50 networks that differ in where their training data come from and in size | table of the 8 data recipes (weak heuristic / strong heuristic / self-play; 0.58 M to 3.49 M positions); 5 seeds each at 512×2; plus 128×2, 64×2, 32×2, residual 1024×4 |
| 5 | True strength: a pre-registered 67,500-game tournament, summarised as Elo | Elo meaning (0 = even, +100 ≈ 64%, +200 ≈ 76%); strong heuristic player = 0; brackets = 95% intervals over games and training seeds; recipe Elo table (658 down to 352) |
| 6 | Two kinds of cheap metrics: are the predictions accurate, and are the chosen moves right? | kind 1: log-loss / AUC on a held-out set, and the held-out set must be chosen; kind 2: per-move regret against an ensemble of 15 strong networks on 20,000 decisions (0.004 to 0.012 win probability per decision); cost: about 1 GPU-second and about 1 core-minute per network |
| 7 | We judge a metric by whether it ranks networks as Elo does, between recipes and within a recipe | Spearman: +1 / 0 / −1; the two levels; noise ceiling 1.00 and 0.96 |
| 8 | Answer: no. Each kind works only within a range, fails outside it, and both underestimate the gaps | the answer alone, in large type |
| 9 | Evidence (i): the held-out set decides the verdict | Figure 1; log-loss on strong heuristic games +0.98 [+0.90, +1.00], on weak heuristic games −0.95 [−0.98, −0.88] |
| 10 | Evidence (ii)/(iii): within a recipe only per-move regret follows strength | Figure 2; seeds differ by 16 to 51 Elo (sd); log-loss +0.11 [−0.32, +0.41] vs per-move regret +0.57 [+0.12, +0.82]; "Strong full": AUC 0.9040 to 0.9045, Elo 615 to 659 |
| 11 | Evidence (iv): change the network size and per-move regret predicts the wrong direction | Figure 3; table: 128×2 +12 / −1 vs +24 [+2, +46]; 64×2 +12 / −4 vs +42 [+18, +66]; 32×2 +8 / −19 vs +46 [+23, +69]; residual −21 / −15 vs +25 [−1, +52]; predictions hashed before the games were analysed |
| 12 | Why: accuracy on average is not the order of near-ties, and agreement with a reference is not truth | two sentences; mark as interpretation |
| 13 | Where to go: when no cheap metric is valid, evaluation speed is the bottleneck | (a) engine 289 → 27 CPU-seconds per game, identical games, tournament 8 h on one machine (about 3.6 days before, extrapolated); (b) the range table (recipes of one size / one recipe / different sizes); (c) ranking loss |
| 14 | Open questions | move-level accuracy against real outcomes and why sizes differ (in progress); ranking loss; choosing a held-out set; evaluation noise; where the decisions come from; other players and games; a compiled engine; stronger players (one line) |

Backup slides: the player's five steps (`README`, "How true strength is measured"); the pre-registration timeline
(`results/final/prereg/README.md`); the full metric table (`results/final/metric_validity.md`).
