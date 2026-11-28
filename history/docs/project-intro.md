# Project intro: the game, the prior work, and what we are testing

Written for the team, 2026-10-26. Read sections 1 and 4 first if you only have twenty minutes. Section 2 explains
how the game becomes a matrix `X` and a label `y`, section 3 is what already exists, and section 5 is the method
with the pitfalls the earlier work ran into.

You do not need to learn to play the game well. You need to know what a "position" and a "decision" are, why the
label is noisy, and why a held-out split must be by game.

---

## 1. Twilight Struggle in ten minutes

[Twilight Struggle](https://en.wikipedia.org/wiki/Twilight_Struggle) (GMT Games, 2005; we use the Deluxe edition)
is a two-player board game about the Cold War. One player is the USSR, the other the USA. It is regularly ranked
among the best strategy board games, and it is hard: hidden hands, dice, and a long game where one careless move
can lose on the spot.

### The board and the score

The map has 84 countries grouped into regions (Europe, Asia, Middle East, Africa, Central America, South America,
plus Southeast Asia as a sub-region of Asia). Each country has a **stability** number (1 to 5) and some are
**battlegrounds**, which matter most for scoring. Both sides place **influence** markers on countries. You
**control** a country when your influence is at least its stability plus the opponent's influence there.

The score is a single **victory point (VP)** track. One side is ahead by some number of points; reaching 20 wins
immediately.

**DEFCON** is a second track, from 5 (peace) down to 1 (nuclear war). Some actions lower it. Whoever brings it to 1
on their own turn **loses immediately**. DEFCON also closes regions: at DEFCON 4 no coups in Europe, at 3 also
none in Asia, at 2 also none in the Middle East.

### Cards and what you do with them

There are 110 cards. Each card has an **operations value** (1 to 4) and an **event**. An event belongs to the USSR,
the USA, or neither. On your turn you play one card and choose one use:

- **Event:** do what the card text says.
- **Operations:** spend the ops value on one of
  - placing influence (one point per op, near countries you already have influence in),
  - a **coup** in one country (roll a die, add ops, compare against twice the stability; success removes
    opponent influence and adds yours; a coup in a battleground lowers DEFCON by one),
  - **realignment** rolls (each side rolls, the loser loses influence),
  - the **space race** (a separate track that gives VP and small abilities).

The twist: if you play a card whose event belongs to your opponent for its operations, **the opponent's event
still happens**. Most turns are about choosing which bad card to get rid of and when.

**Scoring cards** are special. Each one scores one region at the moment it is played (more VP for presence,
domination or control, plus battleground bonuses). You must play every scoring card in your hand before the turn
ends; holding one at the end of a turn loses the game.

Each turn each side must also do a minimum amount of **military operations** (coups and realignments) or the
opponent gets VP for the shortfall.

### Turn structure

A game is up to 10 turns: Early War (turns 1 to 3), Mid War (4 to 7) and Late War (8 to 10). Each turn both sides
are dealt cards, choose a **headline** card (played as an event at the start of the turn), then alternate
**action rounds**: 6 per side in the Early War, 7 later. After turn 10 every region is scored once more and the
higher VP wins.

### How a game ends

- 20 VP reached during play.
- DEFCON 1: the side that caused it loses.
- A scoring card held at the end of a turn: that side loses.
- Control of Europe when Europe is scored: that side wins outright.
- Final scoring after turn 10.

Many games end early. In the generated training games the mean final turn is about 4.5, and close to 60% of
the round-1 games ended on DEFCON, because weak players blunder into it.

### Why this game is hard for ML

- **Hidden information.** You see your own hand, not the opponent's, and not the deck order. Discard piles are
  public, so card counting is possible and is part of the encoding.
- **Dice.** Coups, realignments and the space race are random. Two fixed players need hundreds of games before
  their win rates separate.
- **Long horizon of small decisions.** A game is a stream of about 360 small decisions on average (about 590 in a
  game that reaches turn 10). Most of them move the win probability by a few hundredths; one coup at the wrong
  DEFCON ends the game.
- **First-player advantage.** In symmetric pairings the USSR wins 8 to 16 points more often, so every evaluation
  plays both sides.

---

## 2. The game as an ML object

All of this comes from [ts-env](https://github.com/bingyang1132/ts-env) (`third_party/ts-env`).

### Units of play

The words "turn" and "move" are ambiguous, so the prior work fixes four units. We should use the same ones.

| Unit | Meaning | Size |
|---|---|---|
| Game | up to 10 turns, then final scoring | about 360 decisions on average |
| Turn | deal, headlines, 6 or 7 action rounds per side | about 55 decisions |
| Action round | one side plays one card: pick the card, pick its use, pick each target | about 3 decisions (median 3, max 10) |
| Atomic decision | one question from the engine with a menu of legal options; roughly one mouse click | 1 |

A "decision" or "step" in this project always means one atomic decision. The menu usually has 5 to 200 options.

### Actions

The engine never asks "what is your whole move?". It asks one small question at a time, and every answer comes
from a closed, ordered vocabulary of 237 actions, so index *i* means the same thing in every game.

| Family | Example | Count |
|---|---|---|
| pick a card | `card:Duck and Cover` | 110 |
| pick how to use it | `use:coup` | 6 |
| pick a country | `country:West Germany` | 84 |
| pick a region | `region:Middle East` | 9 |
| pick a number | `number:3` | 13 |
| event-specific option | `option:1` | 12 |
| yes / no / pass | `pass` | 3 |

Each decision comes with a 237-dimensional boolean **legal-action mask**.

### Features (the `X` of our study)

`observe(state, side)` hides what that side cannot see. `encode(...)` turns the observation into arrays, and
`flatten(...)` concatenates them into one 3,081-dimensional vector:

| Block | Shape | What it holds |
|---|---|---|
| `countries` | 84 × 27 | per-country influence, control, stability, battleground flag, region, ... |
| `global` | 153 | turn, action round, VP, DEFCON, military ops, space race, hand sizes, ... |
| `hand`, `discard`, `removed`, `effects` | 110 each | card indicator vectors |
| `unseen` | 110 | cards not yet seen, weighted by the chance they are still in the deck |
| `opponent_hand` | 110 | opponent cards revealed by events |

84 × 27 + 153 + 6 × 110 = 3,081. The 153 global features alone are a useful small-input baseline (a logistic
regression on them already reaches AUC 0.741).

### Label (the `y`)

A row is one non-terminal position seen from one side. The label is how that game ended for that side: 1 win,
0.5 draw, 0 loss. Every position from one game gets the same label, which is the root of the leakage problem in
section 5.

### Agents that already exist

| Agent | What it does | Strength |
|---|---|---|
| `random` | uniform over legal options | loses on turn 1 or 2, mostly by DEFCON |
| `safe_random` | random, but never takes the two instantly losing moves | the most informative weak baseline |
| `greedy` | hand-written positional heuristic with safety rules | beats `safe_random` 81.5% |
| value-greedy (V) | one-step look-ahead scored by a value network V | V2: 76.0% vs greedy; V3: 89.5% |
| value-greedy + rules | the same behind two expert hard rules (B1, B2) | V2: 87.5%; V3: 93.0% |

`greedy` is the opponent in our downstream test. Value-greedy is the player we plug every model into.

---

## 3. What the prior repositories did

Both repositories are public, MIT licensed, and written by Bingyang. They are git submodules of this repo under
`third_party/`. We reuse them and must say so in the report (course policy on code reuse).

### ts-env: the game engine (`third_party/ts-env`, commit `6791b34`)

A rules engine for the Deluxe edition, built so that RL policies and language models can play.

- All 110 cards are implemented; board and card data are extracted from the game's own data files rather than
  typed in by hand. 278 tests, including an audit of every card's DEFCON effect.
- Two views of the same observation: the numeric encoding above, and a deterministic text view with a numbered
  menu for language models. Both come from one `observe()` call, so they cannot leak different information.
- The game is one Python generator, and card events `yield` decisions. The cost: a running game cannot be
  deep-copied, so `Game.clone()` replays the whole action history. This makes look-ahead slow (section 5).
- Tools: a terminal player (`tools/play.py`), an HTML replay viewer (`tools/viz.py`), the three baseline agents
  (`twilight.baselines`), and an LLM agent loop (`examples/llm_agent.py`).

The fastest way to see the game is to watch two agents play and step through the replay:

```bash
cd third_party/ts-env
python tools/viz.py --open --agents greedy safe_random
```

### ts-eval: oracles, value networks and LLM training (`third_party/ts-eval`)

ts-eval asks how to make this game *evaluable*: how to score a single decision when no ground truth exists, and
how to train a language model on that score. The full story is in the technical report,
[`third_party/ts-eval/report/ts_eval_report.md`](../../third_party/ts-eval/report/ts_eval_report.md). The parts
that matter for us:

**Three oracles, two rejected.** To score a decision you need a value for every legal option.

1. *Rollouts to game end* (play each option out many times with weak players). Too noisy: labelling the same
   decisions twice gave a within-decision correlation of 0.22.
2. *One-turn rollouts* scored by greedy's heuristic. Reliable (correlation 0.77), but it measured the wrong thing.
   A language model trained on it became the best single-decision player in the table and **won only 20.5% of
   full games against greedy**. Many of its losses came from holding scoring cards, a loss type that training
   itself had created.
3. *A learned value network* V(s) = P(win | position), the one in use now.

**The value network V.** A 512 × 2 MLP on the 3,081-dimensional encoding (dropout 0.3, weight decay 1e-3),
trained on positions from generated games with the final result as the label, held-out split by game. Three rounds:

| Round | Training games | Positions | Held-out AUC | Log-loss | Value-greedy vs greedy |
|---|---|---|---|---|---|
| V1 | 100,000 | 2.42 M | 0.759 | 0.583 | 74.5% (older engine) |
| V2 | about 109,000 | 2.82 M | 0.761 | 0.583 | 76.0% |
| V3 | 118,865 | 3.33 M | 0.774 | 0.574 | 89.5% |

On the same 327,370 held-out positions V2 and V3 score AUC 0.770 and 0.774. As players they differ by 13.5
points (paired by seed, sign test p = 0.0004). **This gap between offline fit and play strength is the starting
point of our project.**

Other findings we inherit:

- **Overfitting comes before capacity.** On 3,000 games a larger MLP was worse than a constant predictor, and even
  at 100,000 games the best epoch is the first.
- **Terminal states are excluded from training.** The encoding does not record who triggered DEFCON 1, so those
  rows are label noise. At play time the rules give the exact result.
- **Expert knowledge helps as rules, not as features.** Adding 26 hand-crafted features changed AUC from 0.7607 to
  0.7604. Two hard rules (B1: play scoring cards in time; B2: at DEFCON 2 or lower, no battleground coups and no
  DEFCON-lowering events) raised value-greedy from 76.0% to 87.5%.
- **The LLM side.** Qwen3.5-4B fine-tuned with SFT and then GRPO on V2's labels beats greedy 69.7% over three
  seeds. This is the larger part of ts-eval, but it is not our project; it only matters for the stretch goal.

What ts-eval ships: the V2 checkpoint (`oracle/value.pt`), the position generator (`oracle/gen_positions.py`), the
trainer (`oracle/train_value.py`), the value-greedy agent (`oracle/value_agent.py`), a decision dataset where
every legal option is labelled by V2 (`data/`), and the full-game script against greedy (`eval/play_vs_greedy.py`).

The V3 checkpoint and the 3.33 M position shards are not in the public repo. Bingyang has them, and new shards can
be generated with `gen_positions.py` (100,000 games take about 16 minutes on 56 workers).

There is also a private working repo, `ts-lab`, with experiment logs and notes. Nothing in it is needed for this
project.

---

## 4. The research question

**When we train a value function V(s) = P(win | position), how well do standard offline metrics predict the
strength of the player built on it, and which offline metric predicts it best?**

The motivation is section 3: two networks with nearly the same AUC play very differently, and a model that was
best on per-decision scores lost most of its games. "Good validation metric, bad downstream behavior" is a general
ML problem (recommenders, reward models for LLMs, benchmark leaderboards). Here both sides can be measured
cheaply and on the same model.

### Hypothesis

AUC and log-loss reward telling **games** apart: across many positions, is this side ahead? A player never needs
that. At each decision it compares a handful of options *inside one position* ("coup here or there?") and picks
the best. Those options lead to positions that are nearly identical, so a model can rank games well and still rank
siblings badly.

So we expect:

1. AUC and log-loss to correlate only weakly with win rate across a zoo of models.
2. A **within-decision ranking metric** to correlate better.
3. A **pairwise ranking loss** over sibling options to train a stronger player than plain binary cross-entropy at
   similar AUC.

If AUC turns out to predict win rate well, that is still a result, and a useful one.

### Sub-questions

1. Across model families, data sizes and regularization, what is the rank correlation between each offline metric
   and win rate?
2. Does a within-decision ranking metric beat AUC as a predictor?
3. Does a ranking loss, or a mixture of experts gated by game phase, change win rate at equal AUC?

---

## 5. Method

Every model goes through the same two tests: offline metrics on held-out positions, then 200 games.

### Step 1: a model zoo of 20 to 30 value functions

Same game-split data, one factor changed at a time.

| Factor | Settings |
|---|---|
| Model family | logistic regression (153 global features / all 3,081), LightGBM, MLP in 3 sizes |
| Training size | 3K, 10K, 30K, 100K games (learning curve) |
| Regularization | dropout, weight decay, early stopping |
| Structure | MLP ensemble; mixture of experts gated by game phase (early / mid / late war) |
| Loss | pointwise binary cross-entropy vs pairwise ranking loss over sibling options |

### Step 2: offline metrics on held-out games

AUC, log-loss, expected calibration error, AUC by turn, and the proposed **decision-level agreement**: on held-out
decisions, how often the model picks the same option as a strong reference player (V3 + rules, 93% against
greedy).

### Step 3: downstream test

Plug each V into the same value-greedy player and play 200 games against greedy, 100 per side. Report the win rate
with a 95% Wilson interval, split by side and by cause of loss.

The value-greedy player is a little more than "score each option and take the max". For each legal option it
clones the game, applies the option, lets greedy finish the mover's remaining clicks of the same card (up to 12),
and only then reads V. Without this, V would score half-played moves: after `use:coup` at DEFCON 2 the network
once rated the state 0.69 although every remaining target was a battleground and the next click lost the game.
In play the options are pruned to greedy's top 10.

### Step 4: analysis

Scatter each offline metric against win rate, compute Spearman correlations, and look closely at the models that
score well offline and play badly.

### Pitfalls the earlier work hit (please read)

- **Split by game, never by row.** Positions from one game share a label, and their card vectors fingerprint the
  game. A row-level split leaks, and the offline numbers will look great.
- **Drop terminal positions** from training (`train_value.py` does this unless `--keep-terminal`).
- **Expect the best epoch to be early.** Use early stopping on a game-split validation set.
- **Wilson intervals, both sides.** At 200 games the half-width near 50% is about 7 points, so "beats greedy"
  needs about 115 wins. Small differences between two models need a paired comparison on the same seeds.
- **Do not cap games by wall-clock time.** Aborted games count as losses; a 600-second cap on a loaded machine
  once cost 12 to 13 points. Use `--max-seconds 3600` or larger.
- **Look-ahead is slow.** `Game.clone()` replays the history, so one value-greedy game takes about 2.5
  CPU-minutes. 30 models × 200 games is about 250 core-hours, roughly 5 hours on 56 workers.
- **Worker pools that touch torch must use the `spawn` start method**, or they deadlock.
- **Two engine commits.** Full games run on ts-env `6791b34` (the submodule here). The existing decision
  dataset in `ts-eval/data/` was generated on the older commit `515622c`, and its stored action histories only
  replay on that commit. ts-eval's `oracle/tsenv.py` picks the right one automatically (see setup below).
- **Dice in the look-ahead.** By default `value_agent.py`'s look-ahead sees the real dice; the fair variant
  averages over reseeded samples. Against greedy the two are within a point, but we should pick one setting and
  keep it fixed for every model.

### Open design points

- **Where the decision-level metric gets its decisions.** It needs held-out decisions with every sibling option's
  after-state encoded. The existing ts-eval decisions can be rebuilt only on the legacy engine `515622c`; generating
  a fresh set on `6791b34` is cleaner. To decide before Member 4 starts.
- **The ranking loss needs sibling options in the training data**, which the position shards do not have (they
  record one position per sampled decision). Same data question as above.

---

## 6. Team split

Nobody except the pipeline owner needs to learn the game. Everyone else gets `X`, `y`, a game id for splitting,
and one function `evaluate(model) -> win rate`.

| Member | Owns |
|---|---|
| Bingyang | environment, data generation, evaluation harness, reference player; keeps the pipeline running |
| Member 2 | linear models and LightGBM; learning curves over training size |
| Member 3 | MLPs: regularization sweep, ensembles, phase-gated MoE |
| Member 4 | ranking loss and decision-level metric; final correlation analysis and figures |

---

## 7. Setup

```bash
git clone --recursive https://github.com/bingyang1132/APPML-project-2026.git
```

Already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

`--recursive` matters: ts-eval has its own `third_party/` with two ts-env checkouts (`6791b34` for games,
`515622c` for rebuilding its stored decisions), and its scripts look for them there.

| Path | What it is |
|---|---|
| `third_party/ts-env` | the game engine at `6791b34`; `pip install -e third_party/ts-env` to import `twilight` anywhere |
| `third_party/ts-eval` | value network, agents, decision data, report |
| `docs/proposal/` | the project outline drafts |

Things worth running once:

```bash
python third_party/ts-env/tools/play.py --side none --pause    # watch greedy play itself in the terminal
python third_party/ts-env/tools/demo_views.py                  # the numeric and text views of one position
python -m twilight.baselines --games 40 --ussr greedy --usa safe_random
```

---

## 8. Glossary

| Term | Meaning |
|---|---|
| Action round | one side plays one card (several atomic decisions) |
| Atomic decision / step | one question from the engine, one pick from a menu |
| Battleground | a country that counts extra in region scoring; coups there lower DEFCON |
| B1, B2 | the two expert hard rules (play scoring cards in time; DEFCON safety at DEFCON 2 or lower) |
| DEFCON | nuclear-tension track, 5 to 1; whoever brings it to 1 loses |
| Greedy | ts-env's scripted baseline; our evaluation opponent |
| Headline | the card each side plays as an event at the start of a turn |
| Influence / control | markers on a country; control means your influence ≥ stability + opponent's influence |
| Ops | a card's operations value, 1 to 4 |
| Oracle | whatever assigns a value to every legal option of a decision |
| V, V1/V2/V3 | the learned value network P(win \| position) and its three training rounds |
| Value-greedy | the one-step look-ahead player that picks the option with the highest V |
| VP | victory points; 20 wins |
