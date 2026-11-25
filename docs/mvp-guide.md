# MVP guide: what round 1 is, how the pipeline works, what you need to know

Written for the team, 2026-11-25. It assumes you have not followed any of the work since the proposal. Read
sections 1 and 2 first (ten minutes); the rest is reference for whoever picks up a work package in
[`next-steps.md`](next-steps.md). The game itself is explained at more length in
[`project-intro.md`](project-intro.md), section 1; its numbers come from the pre-fix engine.

---

## 1. What changed since the proposal

| Proposal (October) | Now (round 1) | Why |
|---|---|---|
| Engine ts-env `6791b34` | ts-env `dd93090` (rules fix, 2026-11-25) | An audit found rules bugs that change games, scoring and who loses at DEFCON 1 (section 9). Old games do not replay on the new engine |
| Opponent: greedy | Opponent: SafeGreedy (`safe_greedy_static`); greedy kept as a second opponent | Greedy loses most of its games by triggering DEFCON 1 itself, so "beats greedy" mostly measured "waits for greedy to blow up" (section 5) |
| V2 / V3 from ts-eval | New networks trained on new-engine data | V2 / V3 were trained on the old rules |
| One model per configuration | 5 training seeds per configuration | Seed-to-seed spread of win rate (up to 12.5 points) is larger than many effects we want to measure (section 7) |
| Look-ahead saw the real dice | Fair look-ahead, checked by a leak test | The player must not use information a human player would not have (section 8) |
| Questions H1 to H3, Parts A to C | Questions Q1 to Q5 (README) | Q3 (training pool) turned out to be the first large effect; Q4 is the advisor's ranking-loss suggestion |

What did not change: the model (MLP 512 × 2, GELU, dropout 0.3, weight decay 1e-3, BCE on the game result), the
3,081-dimensional observation, the held-out split by game (seed % 10 == 0), and the idea of testing every model
twice, offline and in full games.

---

## 2. The project in one page

1. **Generate games** between scripted players and record positions. A row is one position seen from one side:
   `X` = the 3,081 numbers that side can see, `y` = how the game ended for that side (1 / 0.5 / 0).
2. **Train V** on those rows like any binary classifier. Offline metrics (AUC, log-loss, ECE, Brier) come from
   held-out games.
3. **Turn V into a player** (value-greedy): at each decision, simulate each option, score the resulting position
   with V, pick the highest.
4. **Play full games** against a fixed opponent. Win rate is the "real" strength.
5. **Compare** offline metrics with win rate across many models (Q1), across opponents (Q2), across training
   pools (Q3), and later across training losses (Q4).

The surprising part, so far: models that look the same offline (AUC equal to the third decimal) play very
differently, and the training pool matters more than anything we varied inside it.

---

## 3. The game, in the minimum you need

Two players, USSR and USA, alternate playing cards for 10 turns. Each card is played either for its event or for
its operations value (1 to 4), spent on placing influence, a coup (dice), realignment (dice) or the space race.
Score is a single victory-point track; 20 VP wins at once. A second track, **DEFCON**, starts at 5; coups in
battleground countries lower it, and **the phasing player (whose action round it is) loses immediately if it
reaches 1**. A scoring card still in hand at the end of a turn also loses the game.

Games end by 20 VP, DEFCON 1, a held scoring card, Europe control, Wargames, or final scoring after turn 10.
Hidden information: each side sees its own hand but not the opponent's hand, the deck order, or (usually) the
opponent's headline before it is revealed. Dice decide coups and realignments.

Why this matters for us: one bad decision (a coup at DEFCON 2) ends the game, so a player's strength is
dominated by a few rare decisions, while most positions in the training data are ordinary.

---

## 4. Observation, actions, and how the value player decides

**Atomic decisions.** The engine asks one small question at a time ("which card?", "which use?", "which
country?") and each answer is one of 237 fixed action keys (`card:Duck and Cover`, `use:coup`,
`country:Iran`, `pass`, ...). A game has a few hundred decisions.

**Observation.** `flatten(encode(observe(state, side, decision)))` gives 3,081 float32 numbers: 84 countries ×
27 features, 153 global features (turn, VP, DEFCON, military ops, space race, ...), and six 110-card blocks
(own hand, discard, removed, active effects, unseen cards, opponent cards revealed by events). It contains only
what `side` may see; the leak test checks this.

**The value player** (`pipeline/agent/value_agent2.py`, class `ValueGreedyAgent2`). At a decision with more than
one option:

1. Rank the legal options with SafeGreedy's static score and keep the top 10 (`--prune 10`).
2. For each kept option: clone the game, **re-deal everything the mover cannot see** (opponent's unknown hand,
   deck order, a hidden opponent headline) from the mover's point of view and **reseed the dice**, apply the
   option, let SafeGreedy finish the mover's remaining clicks of the same card (at most 12), then read V of the
   resulting position. If the game ended inside the simulation, use the exact result instead of V.
3. If that simulation used dice or hidden cards, repeat it with 4 different samples (`--k 4`) and average. The
   samples are the same for every option (common random numbers), so options are compared on equal luck.
4. Pick the option with the highest value.

Two settings of the safety layer:

| `--rules` | What it adds | Used in |
|---|---|---|
| `none` | nothing: pure V | conditions a, c |
| `safe` | (i) must play a scoring card when holding more of them than rounds left; (ii) continue each simulation to the end of the action round with an opponent that takes any DEFCON-lowering option, and mask options that lose there or that SafeGreedy's static rules call self-losing | condition b |

`safe` is a hand-written safety net on top of V; Q5 asks how much such rules are worth.

---

## 5. The opponents, and why we stopped relying on greedy

| Agent (name in `AGENTS`) | What it is |
|---|---|
| `greedy` | ts-env's hand-written positional heuristic |
| `safe_random` | random, minus the two instantly losing moves |
| `safe_greedy_static` (**SafeGreedy**) | greedy with its self-inflicted losses removed: never takes an option that, from what it can see, makes itself lose on the spot (DEFCON 1 blamed on it, a coup into the opponent's Cuban Missile Crisis, a losing Wargames, handing the opponent 20 VP, a held scoring card). Takes DEFCON-1 wins the opponent hands it. Static rules only, about greedy's speed. Code: `pipeline/safe_greedy/` |
| `safe_greedy` | the same plus a clone check (slower; used in the leak test) |
| `eps10`, `eps30`, `sg_eps10_m`, ... | mixtures: with probability 0.1 / 0.3 a random move (data generation only) |

Why greedy is a poor yardstick (all on the fixed engine):

| Fact | Number | Source |
|---|---|---|
| Pool S games (greedy family) that end by DEFCON 1 | 62.1% of 100,000 | `results/round1/S_stats.json` |
| greedy's losses to `safe_random` that greedy caused itself | 87 of 87 | `results/round1/safe_greedy_validation/summary.txt` |
| SafeGreedy vs greedy | 96.0% (400 games) | same |
| SafeGreedy vs SafeGreedy: games ending by DEFCON | 1.7% of 1,000 | same |
| Value players vs greedy (condition c): games greedy loses by its own DEFCON 1 | about 250 of 400 per model; mean game ends on turn 3.2 | `results/round1/games_summary.md` |

So against greedy every model scores 88 to 97% mostly because greedy blows itself up early, and models barely
separate. Against SafeGreedy the games last to turn 6 to 8 on average and the same models spread from 48% to 96%.

---

## 6. Data: the two training pools

Both pools use the same seat mix and the same seeds (5,000,000 to 5,099,999), so game *i* of pool S and game *i*
of pool Nm draw the same seats; only the agents behind the seats differ. A position is recorded at each decision
with probability 0.04 (both perspectives), plus both terminal positions (dropped from training).

| | Pool S | Pool Nm |
|---|---|---|
| Seats (weights) | greedy .40, eps10 .25, eps30 .20, safe_random .15 | safe_greedy_static .40, sg_eps10_m .25, sg_eps30_m .20, safe_random_m .15 |
| Random moves | unrestricted | restricted to options SafeGreedy judges safe (`_m`) |
| Games ending by DEFCON | 62.1% | 2.8% |
| Mean final turn | 4.5 | 7.5 |
| Training positions (non-terminal, 90% of games) | 1,645,330 from 89,065 games | 2,906,414 from 89,953 games |
| Held-out positions (seed % 10 == 0) | 184,950 from 9,896 games | 324,222 from 9,993 games |
| Generation cost | 0.39 CPU-s per game | 0.78 CPU-s per game |

Shard format (`gen_positions2.py`): `pos_<first seed>.npz` with `X` float32 (n × 3081), `y` float32, `meta`
int32 (n × 8: seed, step, turn, perspective 0 USSR / 1 USA, side to move (−1 terminal), USSR seat, USA seat,
is_terminal), plus a `.games.jsonl` per shard (seats, result, ending, full action history). Each shard directory
has a `run.json` with argv, engine commit and code hashes. About 440 bytes per position; a 100,000-game pool is
about 0.9 GB (S) to 1.5 GB (Nm). None of this is in the repository; regenerate it (next-steps WP0).

---

## 7. Training, and why 5 seeds per configuration

`pipeline/train/train_value2.py`: the ts-eval recipe (512 × 2 GELU MLP, dropout 0.3, AdamW with weight decay
1e-3, OneCycle, lr 1e-3, batch 2,048, 3 epochs, best epoch by held-out log-loss; inputs standardised with
training-set mean and std). The best epoch is 1 or 2, i.e. it overfits quickly. About a minute per model on one
A100.

Three random sources are seeded separately: `--subset-seed` (which training games, when subsampling),
`--init-seed` (weights), `--order-seed` (minibatch order and dropout). `--seed s` sets all three.

Why five: in condition a the five V_S models score 60.4, 47.9, 55.0, 52.0, 51.0. The spread (sd 4.7) is about
twice what game noise alone would give with 400 games (2.5), so a model's win rate is a property of the trained
model, not only of the recipe. With one model per configuration, V_S s0 vs V_N s1 would say "+6.6", and V_S s1 vs
V_N s3 would say "+25". Comparisons in this project are therefore between configurations, with the model as the
unit (two-level bootstrap: resample models, then game seeds inside each model; `analysis/analyze_r1.py`).

Offline metrics do not see this spread: the five seeds of a configuration agree on held-out AUC to 0.0015.

---

## 8. The fair look-ahead and the leak test

The look-ahead clones the real game, and a clone contains the real hidden state: the opponent's hand, the deck
order and the random-number generator that will roll future dice. A player that simulates on that clone plays
with perfect foresight. The fair player (default) re-deals all hidden cards from the mover's unseen pool and
reseeds the dice inside every clone, with seeds that depend only on (game seed, step, sample), never on the
hidden state.

`pipeline/tests/test_no_leak.py` checks this empirically. It collects real positions from scripted games,
stratified over the risky cases (hidden opponent headline, revealed hands, DEFCON ≤ 2, Cuban Missile Crisis,
turn-end discards, ...), builds several "worlds" per position in which everything the mover cannot see is
rerandomized by independent code, and requires:

1. the fair agent's evaluated options, every value (bit for bit), its safety mask and its choice are identical in
   every world;
2. the observation vector is identical in every world, for both sides;
3. controls with power: with `--oracle-peek` (sees the truth), and with each protection switched off alone (real
   dice only, real hidden cards only), the agent's output must change somewhere.

Acceptance run on `dd93090` (`results/round1/leak_test_summary.json`): 320 positions × 5 worlds, 0 failures of
(1) and (2); the peeking agent differed on 209 positions (dice alone 191, hidden cards alone 88); 7 tests passed in
21 minutes on 12 cores. Re-run the small version (README step 5) after any change to the player or the engine.

Every number in the README is from fair play.

---

## 9. The engine rules fix (ts-env `dd93090`)

An audit of the engine against the Deluxe rulebook, the designer-approved FAQ and the card texts found about
forty deviations. All were fixed and merged on 2026-11-25; the test suite has 816 tests (816 pass, 4 skipped),
and 2,000 fuzzed games run without invariant violations (before the fix, 449 of the same games violated one,
e.g. decisions after the game had ended, or VP reaching ±20 without ending the game).

What matters for this project:

| Area | Before | After |
|---|---|---|
| DEFCON 1 | the side that made the coup lost | the **phasing player** loses, whoever moved the marker (rule 8.1.3); an opponent's event coup in your round can now kill you |
| Game end | some VP sources could pass ±20 without ending; play continued after the end | any source reaching ±20 ends the game at once; no decision after the end |
| Turn end | held scoring card checked before military operations | military operations first (can win at once), then held scoring cards |
| Final scoring | stopped at 20 VP region by region | all regions and the China Card counted, then compared |
| Several free / "as if N ops" actions (CIA Created, Lone Gunman, ...) | inconsistent | regular actions: modifiers apply, they count for military ops, DEFCON blame on the phasing player |
| Shuttle Diplomacy, Formosan Resolution, Wargames, Flower Power, We Will Bury You, Missile Envy, Bear Trap / Quagmire, North Sea Oil, space box 6 | various wrong timings or scopes | per card text / FAQ |

Frozen interfaces: **no new action keys and the observation is still 3,081-dimensional**, but some features
changed meaning (`can_realign`, `can_place`, the `unseen` and `effects` blocks), a few existing keys appear in new
places (`pass` on PLAY_CARD, new CHOOSE_OPTION uses), and scoring logic changed in the cases above.

Consequences: games recorded on `6791b34` (tag `pre-rules-fix-6791b34`) do not replay on `dd93090`; V2 / V3, the
ts-eval decision dataset and every older win rate (including the proposal's table) belong to the old rules. The
remaining known deviations are listed in `third_party/ts-env/docs/known_gaps.md` (mostly missing optional "may / up to" passes and rulings taken where the rulebook is silent).

---

## 10. File map and cost

| File | What it does |
|---|---|
| `pipeline/tsenv2.py` | Import first: selects the engine (`$TS_ENV_DIR`), checks it contains `dd93090`, registers SafeGreedy and the mixtures in `twilight.baselines.AGENTS` |
| `pipeline/common.py` | `load_model(name_or_path)` for any value function (MLP, ensemble, LightGBM, sklearn, linear); `.predict(X)` → P(win). Add new model kinds here |
| `pipeline/agent/value_agent2.py` | The value player and a one-model game runner (`--value M --opponent X --games N`) |
| `pipeline/agent/run_games_r1.py`, `agent/mkplan.py` | Batch runner for many (model, rules, opponent) groups in one worker pool, and its plan builder; round 1 used these |
| `pipeline/agent/players.py`, `features2.py` | Mixture players and the two pools; the observation vector |
| `pipeline/safe_greedy/` | SafeGreedy, its unit tests, and the matches that validated it (`run_validation.sh`) |
| `pipeline/datagen/gen_positions2.py` | Position shards from a pool (or on-policy from a value player) |
| `pipeline/datagen/gen_decisions2.py`, `merge2.py`, `check_replay2.py`, `rules_audit.py` | Decision sets with every sibling option's after-state and V values (input for Q4 and decision-level metrics); replay consistency checks. Written and dry-run tested, not yet run at full size |
| `pipeline/train/train_value2.py`, `eval_offline_r1.py` | Training; offline metrics of many checkpoints on held-out pools (overall and by turn band) |
| `pipeline/tests/test_no_leak.py` | The leak test (section 8) |
| `pipeline/analysis/analyze_r1.py` | Game tables, configuration comparisons (two-level bootstrap, Welch), Q1 / Q2 correlations |
| `pipeline/run_full.sh`, `run_round1_train.sh` | Full-scale commands (pools, 5-seed training, decision sets, replay gates, games) |

Environment variables: `TS_ENV_DIR` (engine, default `third_party/ts-env`), `APPML_CKPT` (where bare checkpoint
names such as `r1_N_s0` are looked up, default `checkpoints/`), `APPML_DATA` / `APPML_CKPT_OUT` (outputs of the
shell scripts, default `runs/`), `LEAK_DIR` / `LEAK_VALUE` (leak test), `APPML_DEVICE` (torch device for
inference, default cpu). Worker pools use the `spawn` start method; keep it (fork deadlocks with torch).

Cost of the round-1 steps (CPU numbers on a loaded 128-core server):

| Step | Cost |
|---|---|
| One pool, 100,000 games | about 11 (S) to 22 (Nm) core-hours |
| Training one model | about 1 minute on one A100 |
| Offline metrics, 28 models × 2 pools | minutes on one GPU |
| One game, condition c (vs greedy, no mask) | about 1 CPU-minute |
| One game, condition a (vs SafeGreedy, no mask) | about 3.5 CPU-minutes |
| One game, condition b (vs SafeGreedy, safety mask) | about 5.5 CPU-minutes |
| 400 games per model in a + b + c | about 67 core-hours per model; round 1 (10 models) about 6 hours on 120 workers |
| Leak test, full | about 4 core-hours (21 min on 12 cores) |

Quick-start measurements (README, steps 1 to 5; 4 workers):

Measured on 2026-11-25 from a fresh clone (submodule initialised from GitHub), Python 3.12.14, torch 2.13, numpy
2.3.4, 4 workers, on the shared server while another job used about 120 cores:

| Step | Command | Wall time | Result |
|---|---|---|---|
| 0 | `git clone` + `git submodule update --init third_party/ts-env` | a few seconds | engine `dd93090` |
| 1 | `python pipeline/common.py` | 5 s | both checkpoints load and score 174 positions |
| 2 | SafeGreedy unit tests | 2 s | 26 passed |
| 3 | `mkplan.py` + `run_games_r1.py` (4 games) + `analyze_r1.py` | 4 min | 4 games, identical to round 1 |
| 4 | `gen_positions2.py` (200 games) / `train_value2.py` (CPU, 2 epochs) / `eval_offline_r1.py` | 64 s / 11 s / 6 s | 6,892 positions; held-out AUC 0.729 (small model) vs 0.904 (r1_N_s0) on the same 676 positions |
| 5 | `test_no_leak.py --positions 12 --rerand 2` | 105 s | fair_fail 0, feat_fail 0, peek_differs 10 |

---

## 11. Glossary (additions to project-intro section 8)

| Term | Meaning |
|---|---|
| Condition a / b / c | a: rules none vs SafeGreedy; b: rules safe vs SafeGreedy; c: rules none vs greedy |
| Configuration | a training recipe + pool; V_S (pool S), V_N (pool Nm), V_Na (pool Nm subsampled to S's size) |
| Fair look-ahead | simulations that re-deal hidden cards and reseed dice (section 8) |
| Phasing player | the side whose action round it is; loses if DEFCON reaches 1 during it |
| Pool S / N / Nm | training-game seat mixes (section 6); N = Nm without the restriction on random moves |
| SafeGreedy | `safe_greedy_static`, the evaluation opponent (section 5) |
| Score | win 1, draw 0.5, loss 0; "win rate" in this repo means mean score |
