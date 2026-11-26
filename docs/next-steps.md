# Next steps: what is done, what is left

Revised 2026-11-26, after round 2. The project asks one question (README): **how does the generator's strength
carry over, through one step of policy improvement, to the value player, and does repeating the loop keep
improving or saturate?** Rounds 1 and 2 have answered it as far as this course will take it. What is left is one
open diagnosis (to be decided), the slides and the report.

Nobody is assigned. Put your name next to a package in the team chat before you start, and open a branch per
package.

## Dates

| Date | What |
|---|---|
| 2026-11-25 | Question fixed; round 1 done; round 2 started |
| 2026-11-26 | Round 2, the search opponent and the fast engine done; round 3 dropped |
| **2026-11-28/29** | Experiments close: nothing new is launched after this |
| **2026-12-03** | Presentation |
| **2026-12-07** | Report |

## Where the five hypotheses stand

| Hypothesis | Status | Evidence (README conclusion) |
|---|---|---|
| **Transfer**: a stronger generator gives a stronger value player | **supported** for two scripted generators | pool Nm's V beats pool S's by +15.5 / +9.7 / +4.5 in conditions a / b / c and 57.6% head to head (1 to 3) |
| **Iteration**: the improvement continues for another round | **not supported**: no gain after one step, and the generator's data is worse than the same amount of SafeGreedy-family data | head to head against the first-generation value player: 49.6 (normal look-ahead generator) vs 56.3 for the control, −6.6 (−11.0 .. −2.3); no second-generation model beats the retrained first generation (52.8) (9, 10) |
| **Label noise** (mechanism) | **not supported** | pool S without immediate-loss games: +1.7 (−4.6 .. +8.2), no fewer own immediate losses (11) |
| **Coverage** (mechanism) | **supported** | pool Nm turns 1 to 4 only: −11.7 (−15.8 .. −7.5), against −2.4 for a random cut of similar size (11) |
| **Data volume** (control) | **answered**: not the main cause of the round-1 gap | V_Na −2.4 against V_N (−6.2 .. 1.3); in round 2, cutting pool Nm to 0.58 M positions costs 8.5 points head to head (2, `results/round2/`) |

Two measurement results support these: one strength scale holds on seven players (conclusion 12), and a search
player is not a stronger opponent than the one-step value player (conclusion 13).

## Done

| Package | Result | Where |
|---|---|---|
| Round 1 (two pools, 5 seeds, conditions a / b / c, d, e partly, f) | done | README, `results/round1/` |
| M1: round 2, the value player's self-play, second generation | done | `results/round2/` sections 1, 2, 4 |
| M2: label noise and coverage | done | `results/round2/` section 3 |
| M3: round 3 (a further generation) | **dropped** (2026-11-26): the first iteration gave no gain, so there is nothing to saturate from; the commands exist (not in this repository) | — |
| M4: offline metrics of the main-line models | data done (round-1 and round-2 models on pools S, Nm and both self-play pools); the AUC-vs-score figure is part of R1 | `results/round1/offline_r1.*`, `results/round2/offline_*.csv` |
| Cross-play table (7 players, Bradley–Terry) | done | `results/round2/` section 6 |
| Search-based evaluation opponent | done | `results/search_opponent/` |
| Fast engine, merged into ts-env main (`544e59a`), equivalence checked | done | `results/engine/` |

## Open

### D1. Mechanism of the Iteration result (to be decided)

Why does the generator's data make V weaker *against the generator itself*, while it helps a little against
SafeGreedy without the mask? One possible mechanism (inferred, not tested): self-play positions concentrate where
two copies of the same value player go, and what V learns there does not help against that player.

- **Proposed test:** play the five full-generator models (with the mask) head to head against the
  same-generation baseline (first-generation seeds 1 to 4) instead of seed 0. If the deficit appears only against
  seed 0, the negative result is about "playing against one's own generator", not about the data being worse.
- **Cost on the fast engine:** about 1 CPU-minute per head-to-head game; 5 models × 400 games is about 33
  core-hours (well under an hour on 64 cores).
- **Status:** not decided. It must start before the experiments close (11-28/29); otherwise the report states the
  mechanism as open and proposes this test.

### R1. Report and slides

Structure (both): **main line + one methods section + appendix.**

1. **Main line.** The loop and the question; Transfer (round 1, conclusions 1 to 3); V beats its generator
   (4); Iteration (round 2, 9 and 10); mechanisms: coverage, not label noise (11); why it is hard to see: offline
   metrics (6, 10); limitations; proposed next steps (D1 if not run, hybrid player, ranking losses).
2. **Methods section** (one section, not part of the argument): the game and the fair look-ahead with its leak
   test; the rules-fixed engine `dd93090` and the fast engine `544e59a` with its equivalence checks
   (`results/engine/`); the opponents and why SafeGreedy, then head to head (7); one strength scale on seven
   players (12); the search opponent as an independent reference (13); 5 training seeds, the two-level bootstrap
   and the four meanings of "seed" (5, guide section 7); machines and the cross-machine rule.
3. **Appendix:** per-model tables, endings, the variance decomposition (8), the search player's scan and
   diagnostics, cost.

- **Slides for 2026-12-03** (10 to 12 minutes), same order. Figures: a / b / c bars with model dots and V_Na
  next to a; the a / b ending decomposition; round-2 head to head per configuration with model dots and the 50%
  and baseline lines; mechanism bars against their parents; AUC vs score scatter; the cross-play Elo ladder.
- **Report for 2026-12-07** (course template), same structure.
- **Must state:** the engines (`dd93090` rules fix; `544e59a` identical and faster; the switch in the middle of
  round 2); that older numbers (proposal, ts-eval) are on the pre-fix engine; fair look-ahead and the leak test; 5
  training seeds and the two-level bootstrap; that the framing was settled after round 1; that generator strength
  has three points and one iteration step; that the second generation mixes the generator's positions into pool
  Nm; that the head-to-head opponent is the generator itself; that round 2 ran on three machines and
  cross-machine comparisons are unpaired; that the value player prunes and completes with SafeGreedy; that the
  search player is our own implementation, used only for evaluation; reused code (ts-env, ts-eval, MIT, written
  before the course); hardware.
- **Keep apart:** verified results, inferences and the parts that were not audited step by step
  (`results/round2/` section 7).
- **Acceptance:** every number in the slides and report traces to a file under `results/`.
- **Advisor's question on LLM post-training** ("will you be exploring that aspect much?"): not decided yet. The
  draft answer is that this project studies value functions and the data that trains them, LLM post-training
  stays with ts-eval (old engine), and the ranking losses (S1) are our take on the suggested ranking-based
  approach. Agree on the answer as a team before the presentation.

## Shared rules (for D1 or any re-run)

- Engine: the pinned `third_party/ts-env` (`544e59a`); any engine containing `dd93090` gives the same games. Fair
  look-ahead; never `--oracle-peek` for a reported number.
- Held-out split by game (seed % 10 == 0); never train on held-out games.
- 5 training seeds per configuration, model as the unit, two-level bootstrap (`pipeline/analysis/analyze_r1.py`,
  `analyze_r2_final.py`).
- Games: 200 game seeds × both sides = 400 per model, seed 7000, salt `a`, `--prune 10 --k 4`. Same seeds for every
  model, so comparisons are paired, but only between games played on the same machine (`results/round2/`,
  section 8).
- Result tables (md / csv / json) under `results/<package>/`, never game logs or position data. Do not quote a
  number from a run that is still going.

## Secondary (only if cores are free; otherwise reported as not done)

### S1. Ranking losses vs pointwise BCE (the advisor's suggestion)

The value player only ever compares sibling options of one decision. BCE trains V to tell games apart; a ranking
loss trains it to order siblings. Does that make a stronger player at similar AUC? Not part of the core question.

- **Input:** decision sets with sibling options from `pipeline/datagen/gen_decisions2.py` (written, dry-run
  tested, never run at full size), `run_full.sh decisions` and `replay`; teacher values from the 5 pool-Nm round-1
  models (two are in `checkpoints/`, the others from M0 + `run_round1_train.sh main`).
- **Work:** four students with the same network and data, changing only the loss (pointwise, RankNet, ListNet,
  optionally LambdaRank), 5 seeds each, condition a.
- **Compute:** decision sets about 64 core-hours on the old engine (less now); games about 20 × 400 games in
  condition a, roughly 40 core-hours on the fast engine.
- **Status:** not started. Too late to start a full version before 11-29; a labelled pilot is possible.

### S2. Model zoo (optional, not planned)

The point it was meant to make (offline metrics vs strength) is carried by M4 on the main-line models.

### M0. Regenerate the round-1 pools (support)

Only needed by someone who wants to retrain on pools S or Nm on another machine: `pipeline/run_full.sh` blocks
`posS` and `posN` (`NPOOL=Nm`), seeds 5,000,000 to 5,099,999, `--p 0.04`. The stats must match
`results/round1/{S,Nm}_stats.json` exactly; generation is deterministic (and identical on the fast engine).

## Outside the MVP

### X1. Hybrid player: rules + V (proposal only)

Condition b already is one hybrid (safety mask + V) and adds 26 to 32 points over condition a in round 1. Finding
which rules carry that is an optimisation of the player, not part of the question about generators. The report
proposes it as future work (split `--rules safe` into its parts and evaluate each alone). No runs are planned.

## Old package numbers

| Old | Topic | Now |
|---|---|---|
| WP0 | Regenerate the two training pools | M0 (support) |
| WP1 | Ranking losses (Q4) | S1, secondary |
| WP2 | Hybrid rules + V (Q5) | X1, outside the MVP, proposal only |
| WP3 | Model zoo and the offline-metric study (Q1) | M4 (done) for the main-line models; the zoo itself is S2, optional |
| WP4 | Decision sets and decision-level metrics | first step of S1 |
| WP5 | On-policy data, round 2 | replaced by M1 (self-play of the value player), done |
| WP6 | V vs V and opponent dependence (Q2) | round 1 f and round 2 head to head (done); the 7-player cross-play table (done) |
| WP7 | Report and slides | R1 |
