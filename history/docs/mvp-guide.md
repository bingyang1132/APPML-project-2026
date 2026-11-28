# MVP guide: what rounds 1 and 2 are, how the pipeline works, what you need to know

Written for the team, 2026-11-25; updated 2026-11-26 after round 2. It assumes you have not followed any of the
work since the proposal. Read sections 1 and 2 first (ten minutes); the rest is reference for whoever picks up a
work package in [`next-steps.md`](next-steps.md). Round-2 results: [`results/round2/`](../results/round2/). The game itself is explained at more length in
[`project-intro.md`](project-intro.md), section 1; its numbers come from the pre-fix engine.

---

## 1. What changed since the proposal

| Proposal (October) | Now (round 1) | Why |
|---|---|---|
| Engine ts-env `6791b34` | ts-env `dd93090` (rules fix, 2026-11-25); since 2026-11-26 pinned at `544e59a` (same rules, fast clone) | An audit found rules bugs that change games, scoring and who loses at DEFCON 1 (section 9). Old games do not replay on the new engine. `544e59a` gives identical games about 11 times faster (section 9) |
| Opponent: greedy | Opponent: SafeGreedy (`safe_greedy_static`); greedy kept as a second opponent | Greedy loses most of its games by triggering DEFCON 1 itself, so "beats greedy" mostly measured "waits for greedy to blow up" (section 5) |
| V2 / V3 from ts-eval | New networks trained on new-engine data | V2 / V3 were trained on the old rules |
| One model per configuration | 5 training seeds per configuration | On pool S the seed-to-seed spread of win rate (up to 12.5 points) is larger than many effects we want to measure; it turned out to be a symptom of that pool's data (section 7) |
| Look-ahead saw the real dice | Fair look-ahead, checked by a leak test | The player must not use information a human player would not have (section 8) |
| Questions H1 to H3, Parts A to C | One core question: how the generator's strength carries over to V, and whether repeating the loop saturates (section 2, README) | The training pool (old Q3) turned out to be the first large effect; the offline-metric question (old Q1) became the reason the effect is hard to see; ranking losses (old Q4) are a secondary add-on |

What did not change: the model (MLP 512 × 2, GELU, dropout 0.3, weight decay 1e-3, BCE on the game result), the
3,081-dimensional observation, the held-out split by game (seed % 10 == 0), and the idea of testing every model
twice, offline and in full games.

---

## 2. The project in one page: what we ask

The pipeline has four steps:

1. **Generate games** with a *generator* (a fixed mix of scripted seats playing each other) and record positions.
   A row is one position seen from one side: `X` = the 3,081 numbers that side can see, `y` = how the game ended
   for that side (1 / 0.5 / 0).
2. **Train V** on those rows like any binary classifier. Offline metrics (AUC, log-loss, ECE, Brier) come from
   held-out games.
3. **Turn V into a player** (value-greedy): at each decision, simulate each option, score the resulting position
   with V, pick the highest.
4. **Play full games** against a fixed opponent. Win rate is the "real" strength.

V learns how positions turn out under the generator's play; choosing the option V likes best is one step of policy
improvement, so the value player is usually stronger than its generator. The project asks one question about this:

> **How does the generator's strength carry over, through that one improvement step, to the value player? If the
> value player generates the next pool and we repeat, does strength keep growing or saturate?**

We treat it as a small research project: find the step of the real pipeline that does badly, turn it into a
question, state hypotheses, test them. The MVP stops when the hypotheses are tested; fixes are proposed, not built.

| | Round 1 (done) | Round 2 (done) | Round 3 |
|---|---|---|---|
| Generator | greedy family (pool S); SafeGreedy family (pool Nm) | V_N s0 with the safety mask, playing itself, with a cheap and with the normal look-ahead (the light and the full self-play pool, about 20,000 games each) | not run: round 2 gave no gain |
| V trained | V_S, V_N, V_Na (5 seeds each) | second generation: pool Nm + 579k positions from the light pool, from the full pool, or from more SafeGreedy-family games (the control); and two small-data models (579k generator positions alone, 579k pool-Nm positions) | — |
| Main measure | conditions a / b / c (vs SafeGreedy / greedy); d (V_Na) and f (V_S vs V_N head to head) | head to head against V_N s0 with the mask (SafeGreedy is nearly beaten: b is 93 to 98%); conditions a and b as secondary columns | — |

Round 2 also tested two mechanisms for why pool S makes a weaker V; the control for data volume was already run in
round 1 (group d):

| Hypothesis | Intervention | If it holds | Result |
|---|---|---|---|
| Label noise | train on pool S without the games that end by an immediate loss (63.2% of its games, almost all DEFCON 1; `self_inflicted_pct` in `S_stats.json`) | much of the gap to V_N closes | **did not hold:** +1.7 (−4.6 .. +8.2) in condition a |
| Coverage | train on pool Nm positions from turns 1 to 4 only (pool S's games end on turn 4.5 on average; 64.5% of its positions are from turns 1 to 3) | much of V_N's advantage is lost | **held:** −11.7 (−15.8 .. −7.5) in condition a |
| Data volume (control) | V_Na: pool Nm subsampled to pool S's number of positions (1.65 M) | V_Na stays close to V_N | **held (round 1):** V_Na 66.3, V_Na − V_N = −2.4 (−6.2 .. 1.3); volume explains at most about 6 points |

What round 1 found (numbers in the README): the stronger generator gave the stronger V in all three conditions,
and V_S loses to V_N head to head (42.4%); the gap is not a data-volume effect (V_Na, trained on as many positions
as V_S, is within noise of V_N), so it comes from what pool S contains; in condition a most of it (about 13 of
15.5 points) is fewer self-inflicted immediate losses, but with the safety mask V_N is still 9.7 points ahead; V
already beats its generator by a wide margin; the large training-seed spread appears only on pool S, so it is a
symptom of bad data rather than a separate problem; and V_S looks like a normal classifier offline (AUC 0.736 to
0.738, ECE 0.014 to 0.017 on its own held-out games) while playing worst, which is why the problem is easy to miss.
Offline metrics computed on pool-Nm held-out positions do rank the four training recipes correctly; on pool-S
held-out positions they rank them backwards; inside a recipe no offline metric predicts strength.

What round 2 found (numbers in `results/round2/`): the value player's own self-play data did **not** make a
stronger V. Head to head against the first-generation value player, the model whose extra data came from the
generator with the normal look-ahead scores 49.6, 6.6 points below the model whose extra data came from more
SafeGreedy-family games (56.3; −11.0 .. −2.3), and no second-generation model beats the first generation
retrained with another seed (52.8). Against SafeGreedy without the mask the generator data helps a little (+3.8);
with the mask everything is at about 96%. Of the two mechanisms, coverage holds (turns 1 to 4 only: −11.7) and
label noise does not (+1.7). A 7-player cross-play table fits a single strength scale, and a two-ply search
player is not stronger than the one-step value player (0.525 [0.477, 0.571]).

Secondary and out of scope: ranking losses (pointwise vs RankNet / ListNet / LambdaRank, the advisor's "time
permitting" suggestion) are an add-on if time is left; hybrid rules + V players are an optimisation and outside the
MVP. The old question numbers Q1 to Q5, still used in `results/round1/` and `analyze_r1.py`, are mapped to their
new place in the README ("Old question numbers"). Note that pool V1 and V2 / V3 here are this project's
generations, not the ts-eval networks V1 to V3 of the proposal.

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

`safe` is a hand-written safety net on top of V. In this project it is part of the measurement (condition b) and
of the round-2 generator (V_N s0 plays itself with `--rules safe`). Studying which rules carry its effect (the old
Q5, a hybrid player) is an optimisation and outside the MVP.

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

So against greedy every model scores 88 to 97% mostly because greedy blows itself up early (61 to 71% of each
model's wins are greedy's own DEFCON 1), and models barely separate: V_N − V_S is +4.5 against greedy and +15.5
against SafeGreedy, same sign. Against SafeGreedy the games last to turn 6 to 8 on average and the same models
spread from 48% to 96%. This is a measurement-validity point, not a research question of its own: the opponent
must not hide the differences we want to measure. In round 2 SafeGreedy reaches its own ceiling (V_N with the
mask scores 93 to 96%), so the main measure becomes head to head against the previous generation.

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
about 0.9 GB (S) to 1.5 GB (Nm). None of this is in the repository; regenerate it (next-steps M0).

---

## 7. Training, and the four meanings of "seed"

`pipeline/train/train_value2.py`: the ts-eval recipe (512 × 2 GELU MLP, dropout 0.3, AdamW with weight decay
1e-3, OneCycle, lr 1e-3, batch 2,048, 3 epochs, best epoch by held-out log-loss; inputs standardised with
training-set mean and std). The best epoch is 1 or 2, i.e. it overfits quickly. About a minute per model on one
A100.

### Four things called "seed"

"Seed" means four different things in this project. When someone says "5 seeds" they mean the third.

| Kind | What it fixes | In round 1 | How much it moves a win rate |
|---|---|---|---|
| **Game seed** | the deal, the deck order and the real dice of one game (the opponent's own tie-breaks use game seed + 9999) | 200 seeds (7000 to 7199) × both sides = 400 games per model; the same seeds for every model, so model comparisons are paired | together with the next row: the "game noise", sd 2.3 to 2.5 points per model in condition a |
| **Look-ahead samples** | inside the value player's simulations: the re-dealt hidden cards (opponent's hand, deck order, a hidden headline) and the reseeded dice; an option is evaluated on k = 4 samples and averaged, an estimate of the expectation over cards and dice (section 4) | derived from (salt `a`, game seed, step, sample), so fixed by the game seed; not a separate source in the analysis | counted in the game noise above |
| **Training seed** | weight initialisation (`--init-seed`) and minibatch order plus dropout (`--order-seed`); when subsampling, also which training games (`--subset-seed`). `--seed s` sets all three | 5 per configuration (s0 to s4) | pool S: sd 4.7 against 2.5 game noise (condition a), significant in a, b and c; pool Nm: V_N 2.4 and V_Na 1.9 against 2.3, not significant (section below) |
| **Data set** | which games are in the pool | each pool was generated once (seeds 5,000,000 to 5,099,999, section 6); partly probed by 5 models trained on random 80% subsets of pool Nm (`N_sub0` to `N_sub4`, only the subset seed varies) | AUC on Nm 0.9021 to 0.9028 against 0.9040 to 0.9045 for the full pool; only `N_sub0` and `N_sub1` were played (65.4 and 70.9 in condition a, 400 and 375 games): a 5.5-point difference, not conclusive (p = 0.11) |

The variance decomposition (e) also trains models that vary only the init seed (`N_init1` to `N_init4`) or only
the order seed (`N_order1` to `N_order4`); their offline metrics are in `results/round1/offline_r1.md`. e was
stopped after 5 of its 13 groups (1,775 games): of the init and order models only `N_init1` (68.5, 400 games), `N_init2` (73.0,
200 games) and `N_order1` (71.0, 400 games) were played, next to V_N s0 (68.5). Together with V_N s0 to s4 they
make 8 models of the V_N recipe whose spread (sd 2.5) matches game noise (2.4; Cochran's Q p = 0.45), so inside
this recipe the init and order seeds have no measurable effect. How much each of the three training-seed sources
contributes was not answered (README, conclusion 8).

### Why 5 training seeds, and what the spread means

In condition a the five V_S models score 60.4, 47.9, 55.0, 52.0, 51.0. The spread (sd 4.7) is about twice what
game noise alone would give with 400 games (2.5). With one model per configuration, V_S s0 vs V_N s1 would say
"+6.6", and V_S s1 vs V_N s3 would say "+25". Comparisons in this project are therefore between configurations,
with the model as the unit (two-level bootstrap: resample models, then game seeds inside each model;
`analysis/analyze_r1.py`).

The five V_N models, by contrast, spread no more than game noise (sd 2.4 against 2.3 in a; 1.2 against 1.1 in b).
Cochran's Q test of "all models equally strong" (`results/round1/heterogeneity.json`) rejects it for V_S in all
three conditions (p = 0.004, 0.002, 0.019) and not for V_N (p = 0.33, 0.36, 0.056) or V_Na (p = 0.60). So the
large seed-to-seed spread is not a general property of training V; it appears with the bad pool and is one more
symptom of that pool's data. Five seeds stay the rule, because a new pool can behave like either. For a recipe
like V_N, at 400 games per model, more games help more than more seeds.

Offline metrics do not see this spread: the five seeds of a configuration agree on held-out AUC to 0.0015, and
over the 20 round-1 models that were played in condition a, d or e, after removing each recipe's mean, no offline
metric correlates significantly with the score (smallest permutation p = 0.06).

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
21 minutes on 12 cores. The small version (README step 5) gives the same result on `544e59a`. Re-run it after any
change to the player or the engine. The search player has its own reduced leak test (122 positions × 2 worlds, 0
failures; `results/search_opponent/`).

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

### The fast engine (ts-env `544e59a`)

On `dd93090`, `Game.clone()` replayed the whole game, and that replay was 84% of the value player's CPU time.
Three later commits let a clone restart from the latest turn or action-round checkpoint and speed up observe /
encode without changing their arithmetic. Value-player games are about 11 times faster, and no difference in any
game has been found: 3,998 recorded games replayed, 2,000 SafeGreedy games on both engines, 2,800 data-generation
games with byte-identical shards, a 300-game clone differential test, 300 games of observation digests, and the
ts-env tests (822 passed). Round 2 switched engines between games on 2026-11-25 at 23:18; every game row records
its engine. Merged into ts-env main on 2026-11-26; the submodule is pinned there. Details:
[`results/engine/`](../../results/engine/). Wall-clock times are not comparable across the switch.

---

## 10. File map and cost

| File | What it does |
|---|---|
| `pipeline/tsenv2.py` | Import first: selects the engine (`$TS_ENV_DIR`), checks it contains `dd93090` (the pinned `544e59a` does), registers SafeGreedy and the mixtures in `twilight.baselines.AGENTS` |
| `pipeline/common.py` | `load_model(name_or_path)` for any value function (MLP, ensemble, LightGBM, sklearn, linear); `.predict(X)` → P(win). Add new model kinds here |
| `pipeline/agent/value_agent2.py` | The value player and a one-model game runner (`--value M --opponent X --games N`) |
| `pipeline/agent/run_games_r1.py`, `agent/mkplan.py` | Batch runner for many (model, rules, opponent) groups in one worker pool, and its plan builder; round 1 used these |
| `pipeline/agent/players.py`, `features2.py` | Mixture players and the two pools; the observation vector |
| `pipeline/safe_greedy/` | SafeGreedy, its unit tests, and the matches that validated it (`run_validation.sh`) |
| `pipeline/datagen/gen_positions2.py` | Position shards from a pool (or on-policy from a value player) |
| `pipeline/datagen/gen_decisions2.py`, `merge2.py`, `check_replay2.py`, `rules_audit.py` | Decision sets with every sibling option's after-state and V values (input for the ranking-loss add-on and decision-level metrics); replay consistency checks. Written and dry-run tested, not yet run at full size |
| `pipeline/train/train_value2.py`, `eval_offline_r1.py` | Training; offline metrics of many checkpoints on held-out pools (overall and by turn band) |
| `pipeline/tests/test_no_leak.py` | The leak test (section 8) |
| `pipeline/analysis/analyze_r1.py` | Game tables, configuration comparisons (two-level bootstrap, Welch), seed spread against game noise (Cochran's Q), the e and f tables, offline-metric and cross-opponent correlations (labelled Q1 / Q2 in its output, the old numbering) |
| `pipeline/analysis/endings_r1.py` | How the games end per configuration (own and opponent immediate losses, other losses, wins by VP); `results/round1/endings.md` |
| `pipeline/run_full.sh`, `run_round1_train.sh` | Full-scale commands (pools, 5-seed training, decision sets, replay gates, games) |
| `pipeline/datagen/gen_positions2.py --pool selfplay` | Round 2's self-play pools: the value player in every seat of the pool-Nm seat mix (`--mix Vm`) |
| `pipeline/datagen/r2_v1f_cut.py`, `r2_nplus.py`, `r2_subsets.py` | Round 2's data selections: the cut of the full self-play pool, the extra SafeGreedy positions, the mechanism and small-data subsets |
| `pipeline/train/train_value2.py` | also `--shard-list`, `--train-positions`, `--include-seeds`, `--max-turn` (round 2's selections) |
| `pipeline/agent/mkplan_r2.py`, `agent/run_queue.py` | Round 2's game plans, and a priority queue over several plans in one worker pool (resizable while it runs; every row records its engine) |
| `pipeline/agent/audit_engine.py`, `agent/audit_remote.py` | In-run engine audits: replay games on the reference engine `dd93090` (`TS_ENV_REF_DIR`) and compare step by step |
| `pipeline/analysis/analyze_r2_final.py`, `analysis/cross_r2.py` | Every round-2 table (`results/round2/r2_final.*`) and the cross-play / Bradley–Terry table (`cross.*`); `analyze_r2.py` holds shared statistics |
| `pipeline/run_round2_train.sh`, `run_round2_v1f.sh`, `run_round2_fast.sh` | Round 2's training, the full self-play pool and its models, and the game queue on the fast engine |
| `pipeline/search/` | The search-based evaluation opponent: player, linear evaluation, runner, analysis, tests (`results/search_opponent/`) |
| `pipeline/remote/` | Scripts that ran round 2's games on two CPU nodes (sync, launch, collect, cross-machine checks). Syntax-checked in this layout, not re-run |

Environment variables: `TS_ENV_DIR` (engine, default `third_party/ts-env`), `APPML_CKPT` (where bare checkpoint
names such as `r1_N_s0` are looked up, default `checkpoints/`), `APPML_DATA` / `APPML_CKPT_OUT` (outputs of the
shell scripts, default `runs/`), `LEAK_DIR` / `LEAK_VALUE` (leak test), `APPML_DEVICE` (torch device for
inference, default cpu), `TS_ENV_REF_DIR` (a ts-env checkout at `dd93090`, only for the engine audits),
`APPML_NODE_DIR` (working directory on a CPU node, `pipeline/remote/`). Worker pools use the `spawn` start method;
keep it (fork deadlocks with torch).

Cost of the round-1 steps (CPU numbers on a loaded 128-core server, old engine `dd93090`; the fast engine
`544e59a` makes value-player games about 11 times cheaper, see the second table):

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

On the fast engine (mean CPU seconds per game, measured 2026-11-26):

| Game | CPU per game |
|---|---|
| Condition c / a / b | 8 to 9 / 16 to 17 / 27 to 29 s |
| Value player against value player, both with the mask (head to head) | 52 to 63 s |
| Self-play game for a pool, normal look-ahead | 25 to 42 s |
| Search player (two-ply) against the value player | about 3.4 minutes |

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

Re-run on 2026-11-26 with the submodule at `544e59a` (same machine, 4 workers): step 1 2 s, step 2 26 passed,
step 3 12 s with all 4 games identical action for action to the stored round-1 games, step 5 15 s with the same
summary (fair_fail 0, feat_fail 0, peek_differs 10). Step 4 was not re-run; its shards are covered by the
data-generation check in `results/engine/`.

---

## 11. Glossary (additions to project-intro section 8)

| Term | Meaning |
|---|---|
| Condition a / b / c | a: rules none vs SafeGreedy; b: rules safe vs SafeGreedy; c: rules none vs greedy. Round-1 groups d (V_Na) and e (variance decomposition) use condition a; f is V_S vs V_N, both rules none |
| Configuration | a training recipe + pool; V_S (pool S), V_N (pool Nm), V_Na (pool Nm subsampled to S's size), N_sub (80% of pool Nm's games) |
| Fair look-ahead | simulations that re-deal hidden cards and reseed dice (section 8) |
| Game noise | the standard error of one model's score from its own 400 games (seed pairs as units), averaged over models; the sd across models expected if all were equally strong |
| First-generation value player | V_N s0 with the safety mask: the generator of round 2 and its head-to-head opponent |
| Generator | the player (seat mix) whose games make a training pool; greedy family for S, SafeGreedy family for Nm, the first-generation value player for the two self-play pools |
| Head to head | round 2's main measure: a model with the mask against the first-generation value player with the mask, 400 games |
| Phasing player | the side whose action round it is; loses if DEFCON reaches 1 during it |
| Policy improvement | choosing, at each decision, the option the value of the current policy rates best; here, the value player built on V of its generator's games |
| Pool S / N / Nm | training-game seat mixes (section 6); N = Nm without the restriction on random moves |
| Pool V1 / V2, V2 / V3 | round 2 / 3: pool V1 is generated by V_N s0 with the safety mask playing itself; V2 is the V trained on it (second generation), which generates pool V2 for V3. Not the ts-eval V1 to V3 of the proposal. Round 2 made two such pools (light and full look-ahead, `results/round2/` names table); round 3 was not run |
| Same-generation baseline | V_N s1 to s4 with the mask: the first generation retrained with other seeds, the reference for "is the second generation stronger" |
| Search player | our own two-ply search with V or a hand-written linear evaluation at the leaves; evaluation only (`results/search_opponent/`) |
| Seed | game seed, look-ahead samples, training seed or data set (section 7); "5 seeds" = 5 training seeds |
| SafeGreedy | `safe_greedy_static`, the evaluation opponent (section 5) |
| Score | win 1, draw 0.5, loss 0; "win rate" in this repo means mean score |
