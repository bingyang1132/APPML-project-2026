# Extra info: a plain-English guide to the project, the new code, and how to finish the slides and report

Written 2026-11-28 for the team (starting from the point of view of someone who has not read the new code).
It is a companion to `report-draft.md` and `slides-outline.md` in this folder. It does **not** replace them: they are the
text that goes into the report and slides, this file explains what is behind them and what to do next.

Deadlines: **presentation 2026-12-03**, **report, code link and peer assessment 2026-12-07 (midnight, Canvas)**.

How to read this file: **Part 0 lists what the professor requires and where we stand: read it first.** Part 1 takes five
minutes and is enough to talk about the project. Parts 2 to 4 are reference. Parts 6 and 7 are the to-do lists for the
slides and the report.

Scope note: the team will build the slides and report on the **final pipeline from Bingyang's push** (the code under
`pipeline/`, results under `results/final/`). The logistic-regression pilot that Nicholas ran earlier is **not part of
the project story** and is not used here.

Contents
0. What the professor requires (read first)
1. The project in five minutes
2. What changed since the proposal
3. What the new code does, step by step
4. Analysis: does it answer our question, and where is it weak?
5. Numbers to remember (cheat sheet)
6. How to make the slides
7. How to make the report
8. Who does what, and a timeline
9. Glossary
10. Where to find things

---

## 0. What the professor requires (read first)

Source: the "Term Project guidelines" and "Term Project Report (Blog) Guidelines" the professor provided. Our project
is **Type II** (based on a type of analysis), as the proposal says.

### 0.1 Deliverables and rules

| Deliverable | Requirement | Where we stand |
|---|---|---|
| **In-class presentation** | **about 15 to 20 minutes** per group, late Nov / early Dec. Check the Canvas schedule for our slot | `slides-outline.md` is built for **about 12 minutes** (14 slides). **We have 3 to 8 minutes more**: see 0.3 |
| **Written report** | one PDF or Word file per team on Canvas, **ICML format** (Overleaf or the .docx on Canvas), **up to 6 pages** excluding references; optional **supplement up to 4 pages** in the same format | `report-draft.md` is a long markdown file (roughly 10+ pages once typeset). **It must be cut and moved into ICML.** See Part 7 |
| **Link to code** | the report must hyperlink the code repository and its documentation | the GitHub repo: https://github.com/bingyang1132/APPML-project-2026 (README, `results/final/`, `docs/report/`) |
| **Reused code declaration** | say what was reused vs written by the team, with links. Software checks for copied code and **undeclared sources can be heavily penalized** | README has a "Reused code" paragraph (ts-env, ts-eval: public, MIT licence, written by Bingyang before the course). It must be expanded, see 0.2 |
| **LLM-use statement** | "If you used an LLM related software to generate much of the code, you need to briefly describe (one or two paragraphs) which parts were obtained in this way vs. what was your original contribution" | **Not written yet.** Every member who used an LLM should say honestly which parts. The team writes this, not me |
| **Peer assessment** | a one-page document (Word/PDF) with each member's main contributions, submitted with the report; plus a short peer evaluation of every member (yourself included) on Canvas | **Not started.** Due 12-07 |
| **Data size** | the project should involve a large dataset (rows x columns > 100K) | satisfied by a wide margin: millions of positions x 3,081 features (pool "Strong full" alone has 2.91 M training positions) |

Grading is **one shared score for the whole team**, adjusted only if the peer assessments are highly imbalanced. Practical
advice: each person should keep a short list of what they actually did (code, analysis, slides, writing), because
you will need it for the one-page peer assessment.

### 0.2 What to say about reused code and LLM use (so nobody is surprised)
- **Reused (declare, with links):** the game engine `ts-env` and the earlier project `ts-eval`
  (https://github.com/bingyang1132/ts-eval) written by Bingyang before this course; several pipeline files are ports of
  ts-eval scripts (their docstrings name the origin). Libraries: numpy, torch, scipy, matplotlib.
- **New in this course (our contribution):** the rules-fixed and then faster engine, the data recipes, the 50
  networks, the fair look-ahead player and its leak test, the 67,500-game pre-registered tournament, the Elo and
  bootstrap analysis, the two kinds of cheap metrics (especially per-move regret), and the network-size test.
- **Per-person split:** use what each member really did. The proposal's planned split was: Bingyang = engine, data,
  evaluation harness; Aditi = linear models and LightGBM; Daniel = MLPs and distillation; Nicholas = metric code,
  correlation analysis and figures. The project changed a lot since then, so rewrite it to match reality. Instructors
  compare it with the proposal and the repo history.
- **LLM statement:** I can't tell which parts of Bingyang's code were LLM-assisted, so this has to come from the team.
  Each member writes one or two sentences, and one person merges them.

### 0.3 The talk is longer than our outline: what to add
15 to 20 minutes allows about 18 to 22 slides at one slide per minute. The professor's criteria reward things our
outline only covers lightly (data, pre-processing, modelling choices, overfitting vs underfitting, lessons learned).
Suggested additions, about 4 to 6 slides, **keep the existing 14**:

| Add after slide | New slide | Content (all from existing files) |
|---|---|---|
| 3 | **Data: where it comes from** | all data is generated by our own engine (no external dataset); three kinds of players make the pools; how positions are recorded (4% of decisions, both sides' views); held-out = games with seed divisible by 10; size (up to 3.49 M positions x 3,081 features) |
| 4 | **Pre-processing and features** | the 3,081-number position (84 countries x 27, 153 global, six 110-card blocks); terminal positions dropped; inputs standardised with training mean/std; split by game, never by row (otherwise leakage) |
| 4 | **Modelling choices and overfitting** | MLP 512x2, dropout 0.3, weight decay 1e-3, 3 epochs, keep the best epoch by held-out log-loss (training overfits fast); the other sizes (128x2, 64x2, 32x2, residual) double as an under/over-fitting check |
| 7 | **Pre-registration** (move from backup) | design and rules hashed before game 1; predictions hashed before the size games were analysed. This is a selling point |
| 13 | **Engine speed-up** (already inside slide 13, give it its own) | 289 to 27 CPU-seconds per game, identical games |
| 14 | **Lessons learned + what is reusable** | (a) never judge a model by one test set; (b) judge by the decision it feeds; (c) predictions in advance; (d) evaluation speed is a research bottleneck |

Then close with: summary, **links (GitHub)**, thanks. If time is tight, cut slide 12 (why) to one line first.

### 0.4 The professor's report outline vs our draft
This is the checklist the report will be judged against. "Gap" = missing or too thin in `report-draft.md`.

| Required ingredient | Where it is in the draft | Gap and fix |
|---|---|---|
| Title, team members | top of the draft | fine |
| **Abstract (1 to 2 paragraphs)** | none | **missing**: use the draft abstract in Part 7 |
| Introduction and background: problem and why it matters | 1.1 to 1.2 | fine; add one sentence on why model selection without games matters beyond games |
| **Related work** | one short paragraph in 1.2 (Lambert, Irpan, Paine) | thin: add 3 to 5 sentences (objective mismatch in model-based RL, offline policy selection, calibration/ranking metrics) |
| Outline of approach and rationale | end of 1.2, section 3 | add a 3-line overview figure of the pipeline |
| **Contributions / novelty** | scattered | **add an explicit list**: pre-registered design; per-move regret as a cheap move-level metric; showing the verdict depends on the held-out set; engine 10.9x faster with proof of identical games |
| **Data collection / description** (source, method of acquisition, characteristics) | section 2.1 (the recipes) | add: no external data, all generated by our engine; sizes; seat mix; recording rule |
| **Data pre-processing and exploration** (features, plots) | almost none | **gap**: add a short subsection and 1 to 2 plots (for example how games end per pool, positions per turn). Numbers are in `history/results/round1/*_stats.json` and `results/final/` |
| **Learning / modelling** (models and why, training and validation, parameter choice, design choices) | 2.2 | add why an MLP, why the best epoch by held-out log-loss, dropout/weight decay, and the **overfitting vs underfitting** discussion (the size study) |
| Results: key findings, comparisons, plots | section 6 | good; **embed the 3 figures** |
| Conclusion: summary, **lessons learned**, future work | sections 8 to 9 | add a short "Lessons learned" paragraph |
| References | end of the draft | fine; add any new related work |
| **Project links (GitHub with documentation)** | none | **add the repo hyperlink** (and the data note: pools/networks stay on the lab server, available on request) |
| LLM-use and reused-code statements | README only | add to the report (supplement is fine) |

### 0.5 The professor's evaluation criteria, and our position
| Criterion | Our position | Action |
|---|---|---|
| Clear project goals | strong: one question | keep the question in bold on slide 3 and in the abstract |
| Pre-processing, feature extraction, model choice and rationale | thin in the draft | see 0.4 |
| Selection and tuning, overfitting vs underfitting | we did not tune a model; we compare recipes and sizes | frame the size study and the best-epoch rule as the under/over-fitting analysis; **say clearly that our contribution is evaluating models, not tuning one** |
| Novelty | pre-registration, per-move regret, engine speed-up | list explicitly |
| Presentation and evaluation of results | strong numbers and intervals | embed figures, keep tables small |
| **Replicability** | the code and the commands are in the README, but the pools, networks and game records are **not** in the repo | **decide before 12-07**: say exactly how a reader gets them (on request from the lab server), and make sure the README's reproduce section is complete |
| Insights | strong | lessons-learned paragraph |
| Impact / actionable | "use kind 1 only within its range; otherwise play the games; make games cheaper" | state it in the conclusion |
| References | present | fine |
| Quality of writing | the draft is dense | have someone who did not write a section read it |
| **Visuals** | 3 figures only | add the player diagram, a pipeline overview, and 1 to 2 data plots |

---

## 1. The project in five minutes

**The game.** *Twilight Struggle*: two players (USSR, USA), hidden hands of cards, dice, ten turns. We have our own game
engine (`third_party/ts-env`), so we can play thousands of games on a computer.

**The thing we train.** A *value network* looks at a position and outputs "this side wins with probability p".
It is trained like any classifier: play many games, record positions, label every position with who won in the end.

**How it becomes a player.** At every decision it tries each legal option one move ahead, asks the network "how good
is the resulting position?", and plays the best one. So what finally matters is **whether the network wins games**,
not how good its predictions look on a test set.

**The problem.** Playing games to test a network is slow (2,000 games between two networks cost about 31 CPU
core-hours). Test-set metrics (AUC, log-loss) take about a second. We would love to just use the cheap metrics. But
earlier work saw networks with almost the same AUC that played very differently. That is the title: *Same AUC, Different Player*.

**Our question (the final one).** *Can cheap metrics, computed without playing, pick out the network that plays best?*

**What we did.** Trained **50 networks** (8 different "training data recipes" x 5 random seeds, plus 10 networks of other
sizes), then made them play a **67,500-game tournament** and turned the results into **Elo ratings** (the "true
strength"). Then we checked how well each cheap metric predicts that Elo.

**The answer.** **No.** Two kinds of cheap metric were tested:

| Kind | Example | Where it works | Where it fails |
|---|---|---|---|
| **1. Are the predictions accurate?** | log-loss, AUC on a held-out set | between data recipes, but only if the held-out set comes from the right games | can't separate the 5 seeds of one recipe; gives the exact opposite verdict (−0.95 instead of +0.98) on the wrong held-out set |
| **2. Are the chosen moves right?** | *per-move regret* against a reference of strong networks | between recipes AND within a recipe (ρ = +0.57) | gets the direction wrong when the network size changes |

And both kinds under-estimate how big the real strength gaps are. Practical consequence: **where no cheap metric is
valid you have to play the games, so making games cheaper is the real bottleneck** (the engine was made 10.9x faster).

---

## 2. What changed since the proposal

There have been three "eras" of this project. Only the last one is in the report.

| | Proposal (October) | Rounds 1 and 2 (Nov 25 to 26) | **Final (Nov 27 to 28, what we report)** |
|---|---|---|---|
| Question | Why do offline fit and playing strength disagree? Which offline metric predicts win rate best? | How does the strength of the data-generating player carry over to the value player? | **Can cheap metrics pick the best network?** |
| What is compared | ~12 model types (logistic regression, LightGBM, 3 MLP sizes, ensemble) plus 6 "swap" hybrids | Two training pools, 5 seeds each | **50 MLP-type networks**: 8 data recipes x 5 seeds + other sizes |
| Strength measure | 200 games vs the weak `greedy` player | 400 games vs SafeGreedy | **Elo from a 67,500-game pre-registered tournament** |
| Metrics | AUC, log-loss, ECE, decision agreement, stakes-weighted agreement | AUC etc. | **Held-out metrics (kind 1) vs per-move regret (kind 2)** |
| Proposed extra parts | Part A (swap experiments by decision type), Part C (pointwise vs RankNet distillation) | secondary / optional | **Not run.** Listed as future work. |

Two things to be ready to explain to the instructor, because the proposal promised them:
- The **model zoo** (logistic regression, LightGBM, ...) was dropped; all 50 networks are MLPs (one residual).
  Report appendix A already says so: "Changes from the proposal".
- **Part A and Part C** were not run. The ranking-loss idea (Part C) survives as an open question.

> The old docs (`mvp-guide.md`, `next-steps.md`, `project-intro.md`, round 1 and 2 results) moved to `history/`. The
> final README says not to cite them or compare their numbers with the final ones: they used earlier versions of
> the player and different opponents.

---

## 3. What the new code does, step by step

The code lives in `pipeline/`. It is large (about 150 new files) but it is one pipeline with six stages.
Master scripts that run each stage are named `pipeline/run_*.sh`.

```
 (1) engine  ->  (2) training data  ->  (3) train networks  ->  (4) the player  ->  (5) tournament + Elo  ->  (6) metrics vs Elo
```

### Stage 1: the game engine (`third_party/ts-env`, pinned at `544e59a`)
- The previous version replayed the entire game from the start every time the player copied the game state, and the
  player copies the state about 22 times per decision. That was 84% of its CPU time.
- Three engine changes now restart copies from a saved checkpoint. **No rule and no random draw changes.**
- Result: a game takes 27 CPU-seconds instead of 289 (**10.9x faster**), and every check found identical games
  (3,998 stored games replayed, 2,000 SafeGreedy games on both engines, ...). Details: `results/engine/README.md`.
- Why it matters: the whole tournament (67,500 games) took 8 hours instead of an estimated 3.6 days.

### Stage 2: generate training data (`pipeline/datagen/`)
- `gen_positions2.py` plays games and records positions (with probability 0.04 per decision, both sides' views).
- Three kinds of game-playing players supply the data ("pools"):
  - **weak heuristic** (`greedy`): often loses by its own blunders (DEFCON 1);
  - **strong heuristic** (`safe_greedy_static`, "SafeGreedy"): same rules but never makes a move that loses on the spot;
  - **self-play**: a trained network playing itself (full look-ahead, or a lighter one).
- `r2_nplus.py`, `r2_subsets.py`, `r2_v1f_cut.py` cut and combine pools into the **8 data recipes** (table in Part 5).
- Games whose seed is divisible by 10 are held out of training (never trained on).

### Stage 3: train the networks (`pipeline/train/`)
- `train_value2.py`: the standard network (MLP, two hidden layers of 512 units, dropout 0.3, binary cross-entropy,
  3 epochs, keep the best epoch). Five **training seeds** per recipe, giving 40 networks.
- `train_value_cap.py` (+ `cap_cache.py`, `cap_jobs_final.txt`): the same recipe but with a choice of architecture
  (plain MLP or residual network), used for the **other sizes** (128x2, 64x2, 32x2, residual 1024x4 = 10 networks).
- `eval_offline_cap.py`: offline metrics for these.

### Stage 4: turn a network into a player (`pipeline/agent/`)
The same procedure is used on both sides in every game; only the network changes. At each decision:
1. keep the 10 best-looking options (by SafeGreedy's quick score);
2. for each, copy the game, **re-deal everything the player can't see** (opponent's hand, deck order) and re-roll the
   dice, play the option out until the action round ends, and read the network;
3. repeat with 4 random samples and average;
4. throw away options that lose on the spot or leave too few safe cards;
5. play the highest-valued option.
The *leak test* (`pipeline/tests/test_no_leak.py`) checks the player never uses hidden information.
The new README also notes the leak test covers the look-ahead part but not the end-of-round continuation or the
second filter. Both run in the same re-dealt copy, so they see no more than the tested part.

### Stage 5: the tournament and Elo (`pipeline/analysis/final_scale/`, `pipeline/agent/run_*`)
- `mkplan_final.py` writes the game plan; `run_queue.py` and `run_games_r1.py` play it on many CPU cores.
  Remote helper machines are in `pipeline/remote/` (games on them are statistically equivalent but not
  step-identical to the main server).
- Design: each recipe plays every other recipe (5 networks vs 5 networks), plus everything vs SafeGreedy.
  Total 67,500 games, game seeds 7000 to 7249, each seed played from both sides.
- `analyze_final.py` fits a **Bradley-Terry / Elo model** and a **two-level bootstrap** (resamples game seeds and
  training seeds at the same time) to give 95% intervals.
- **Pre-registered:** the design, statistics and decision rules were written down and hashed *before* the first game
  (10:32:59 on 2026-11-27; first game 10:33). `results/final/prereg/README.md` has the English translation and hashes.

### Stage 6: the cheap metrics and how they are judged (`pipeline/analysis/metric_validity/`)
- `heldout_metrics.py`: **kind 1**, log-loss / AUC / Brier / ECE on four held-out sets (weak, strong, two self-play), ~640,000 positions.
- `decision_metrics.py` (+ `dec_lib.py` in `directions/`): **kind 2**. Takes 20,000 real decisions, evaluates every
  candidate with each network, and compares to a **reference** (the average of 15 strong networks).
  *Per-move regret* = how much win probability the network gives up per decision relative to the reference's best option.
- `validity.py` / `validity_final.py`: **Spearman correlation** of each metric with Elo, at two levels
  (between recipes, within a recipe), with bootstrap intervals and a "noise ceiling".
- `export_tables.py` copies results into `results/final/*.md|csv|json`; `make_figures.py` draws the 3 figures.

### Other code you will see (not needed for the story)
- `pipeline/search/`: a two-ply **search player** and a hand-written **linear position evaluator** (`linear_eval.py`,
  not a learned model). Used only as an evaluation opponent in round 2; results are in `history/`.
- `pipeline/analysis/settled_rescale/`, `directions/`: extra checks and the prediction code for the network-size test.

---

## 4. Analysis: how well does this answer our question?

*(This section is our reading of the work, not new results. Where it goes beyond the README, it says so.)*

### What the evidence really shows, in four steps (these map to the "Evidence" in the README)
1. **The held-out set decides the verdict.** Same metric, same networks: log-loss on the strong heuristic player's
   games correlates +0.98 with Elo between recipes; on the weak heuristic player's games it is **−0.95**.
   Networks trained on the weak player's games predict its games best, and play worst.
2. **Within one recipe, kind 1 is blind.** The five "Strong full" networks have AUC 0.9040 to 0.9045 (almost identical)
   yet Elo 615 to 659 (about 44 Elo apart, roughly a 56%/44% match). Log-loss orders same-recipe pairs correctly 53% of the
   time, a coin flip.
3. **Per-move regret works within a size.** ρ = +0.95 between recipes and +0.57 [+0.12, +0.82] within a recipe; it
   passed the pre-registered test against held-out metrics.
4. **But it fails across sizes.** Predictions were written down and hashed *before* analysing the other-size games.
   The three smaller networks turned out *stronger* (+24, +42, +46 Elo); regret predicted them weaker or equal (−1, −4, −19).

### What is strong about it (say these in the talk)
- **Pre-registration with hashes:** unusual for a course project and a real credibility point.
- **Honest uncertainty:** two-level bootstrap covers both game luck and training luck.
- **Predictions written before results** for the network-size test, so the "regret fails" result can't be accused of
  being cherry-picked.
- **Both levels reported** (between and within recipes) because they are two real decisions an ML engineer makes.
- **The metric noise ceiling** (1.00 between, 0.96 within) shows that failures are not just Elo measurement noise.

### Weaknesses to be upfront about (good for the limitations paragraph and for Q&A)
| Weakness | Why it matters | What the draft already says |
|---|---|---|
| Within-recipe result is noisy: ρ = +0.57 with interval [+0.12, +0.82] | "works within a recipe" is supported, but not strongly | the interval is printed |
| Only 5 seeds per recipe; 64x2 and 32x2 have **one** network each; residual has 3 | their intervals only contain game noise; they cannot show training-seed spread | stated under the table |
| One game, one player type (one-move look-ahead), MLP-type networks only | the answer "no" is for *this* setup | stated in Open Questions |
| Per-move regret uses a reference made of **standard-size** networks | likely (not proven) reason for failing across sizes. The README calls the explanation "our reading of the evidence" | stated in section 7 |
| The 20,000 decisions all come from strong networks' games | regret might change if decisions came from other players | listed as open |
| "Why" section is interpretation, not tested | do not present it as a finding | marked as interpretation |
| Only the strong heuristic held-out set gives the right answer, and we know this only in hindsight | a practitioner couldn't have known in advance | open question |
| Proposal items dropped (model zoo, Part A, Part C) | instructor may ask | appendix A |

### How this relates to the original proposal
The proposal's three hypotheses were H1 (state distribution), H2 (comparison granularity), H3 (decision stakes).
The final story supports **H1** (evidence 1: whose games decide the verdict) and **H2** (per-move regret, which is a
within-decision ranking metric, beats AUC). H3 (stakes-weighted decisions) is not tested separately. This is a nice
framing for the introduction: *"the proposal's guesses mostly turned out right, and we measured how right."* (This
mapping is our suggestion; the draft does not make it yet.)

### The earlier logistic-regression pilot is out of scope
Decision: it is **not used** in the slides or the report. It was run on the old engine and old player, so its numbers
cannot be put on the final Elo scale. The report only needs to say, as part of "Changes from the proposal", that the
model-family comparison (logistic regression, LightGBM) was replaced by the data-recipe and network-size comparison.
Its files are not part of this document's push.

---

## 5. Numbers to remember (cheat sheet)

### The 8 recipes and their Elo (higher is stronger; SafeGreedy = 0)
| Recipe | Training positions | Elo [95%] |
|---|---|---|
| Strong full + strong 579k | 3.49 M | **658** [623, 695] |
| Strong full | 2.91 M | 632 [602, 666] |
| Strong full + self-play 579k | 3.49 M | 614 [580, 650] |
| Strong 579k | 0.58 M | 580 [540, 623] |
| Self-play light 579k | 0.58 M | 508 [470, 549] |
| Self-play full 579k | 0.58 M | 503 [468, 543] |
| Weak full | 1.65 M | 444 [405, 491] |
| Weak 579k | 0.58 M | 352 [301, 406] |

**Reading Elo:** only differences matter. 0 = even match, **+100 ~ 64%**, **+200 ~ 76%**.
Seeds of one recipe differ by a standard deviation of 16 to 51 Elo, more than the game noise (13 to 15).
Takeaways: strong-player data beats weak-player data; more data helps; **self-play data did not beat strong-heuristic data** at the same size.

### The metrics (Spearman correlation with Elo; +1 perfect, 0 useless, −1 reversed)
| Metric | Between recipes | Within recipes |
|---|---|---|
| log-loss on strong held-out set | +0.98 [+0.90, +1.00] | +0.11 [−0.32, +0.41] (53% of pairs) |
| log-loss on weak held-out set | **−0.95** [−0.98, −0.88] | −0.06 [−0.34, +0.29] |
| log-loss, four sets equal weight | +0.33 [−0.07, +0.83] | −0.03 [−0.37, +0.24] |
| AUC, four sets equal weight | +0.93 [+0.83, +0.95] | +0.02 [−0.44, +0.35] |
| **per-move regret** | **+0.95** [+0.93, +1.00] | **+0.57** [+0.12, +0.82] (64% of pairs) |
| Noise ceiling (best possible) | 1.00 | 0.96 |

"Usable" = the lower end of the interval is above 0.

### Network size test (Elo difference to the standard 512x2; predictions fixed in advance)
| Network | Log-loss predicted | Regret predicted | **Measured** [95%] |
|---|---|---|---|
| 128x2 (5 seeds) | +12 | −1 | **+24** [+2, +46] |
| 64x2 (1 seed) | +12 | −4 | **+42** [+18, +66] |
| 32x2 (1 seed) | +8 | −19 | **+46** [+23, +69] |
| residual 1024x4 (3 seeds) | −21 | −15 | +25 [−1, +52] (undecided) |

### Other facts
- 67,500 games, 0 errors, 0 aborted, 478 minutes on 110 processes, one machine.
- Cost per network: held-out metric ~1 GPU-second; per-move regret ~1 CPU-minute (after ~10 core-hours one-time); 2,000 games ~31 core-hours (55 CPU-s per game). Regret is ~2,000x cheaper than playing.
- Engine speed-up: 289 s to 27 s per game (10.9x), identical games.
- Per-move regret ranges from 0.0039 (strongest recipe) to 0.0121 (weakest) win probability per decision.
- The model fits the games: Pearson goodness-of-fit p = 1.00 (recipe level) and 0.99 (network level).

---

## 6. How to make the slides

**Start from `slides-outline.md`.** It already has 14 slides, one point per slide, with the figure or
numbers each slide shows and where they come from. Don't redesign the story; build it. **But the professor asks for
about 15 to 20 minutes, and the outline is timed for about 12**, so add the 4 to 6 slides listed in Part 0.3
(data, pre-processing, modelling and overfitting, pre-registration, lessons learned) and aim for about 17 minutes
plus questions.

### Step by step
1. **Split the slides among the four of you** (Part 8). Each person builds their slides, then one person merges for a
   consistent look. Agree one template first (same fonts, one accent colour).
2. **Use the three ready figures** in `results/final/figures/`: `fig1_between_recipes.png` (slide 9),
   `fig2_within_recipes.png` (slide 10), `fig3_network_size.png` (slide 11). Check each is readable on a projector.
3. **Build the diagrams the outline asks for** (nothing is drawn yet):
   - slide 2: position, then candidates, then resulting positions, then network scores, then pick the highest;
   - slide 6: the two kinds of metric side by side;
   - optionally slide 5: an Elo ladder of the 8 recipes (use the table in Part 5).
4. **Copy numbers from `results/final/` only**, never from memory. Acceptance rule used by the team: every number
   traces to a file there. (`summary.json` has the key numbers in one place.)
5. **Rehearse with a timer.** Target 15 to 18 minutes (the limit is about 20). The heavy slides are 5 to 7 and 9 to 11.
   If you run long, cut slide 12 to one line and move slide 14 items to backup. End with a slide that shows the GitHub link.
6. **Backup slides** (already listed in the outline): the player's five steps, the pre-registration timeline, the full metric table.

### What each slide must make the audience understand (one sentence each)
| Slide | Make sure they leave with |
|---|---|
| 1 to 3 | a value network predicts win chance; a player picks the best-scoring move; testing by playing is slow, so we want a cheap metric |
| 4 to 5 | 50 networks, fair 67,500-game tournament, Elo scale and what 100 Elo means |
| 6 to 7 | the two kinds of metric and how we grade them (Spearman, between vs within) |
| 8 | the answer: **no** |
| 9 | held-out set choice flips the verdict (+0.98 vs −0.95) |
| 10 | within a recipe AUC is identical, strength is not; only regret sees it |
| 11 | regret fails when the network size changes (predictions made in advance) |
| 12 to 14 | why (flagged as interpretation), what to do (make games cheaper), what's open |

### Presentation tips
- Say "Elo difference of 100 is about a 64% win rate" once, early. Everything later depends on it.
- On slide 11, stress that the predictions were hashed **before** the games were analysed. That is the strongest credibility point.
- Don't over-claim: "for these 50 networks and this player, cheap metrics cannot reliably pick the best".
- Prepare answers for the likely questions: *Why did you drop the model zoo / Part A / Part C?* (Part 2), *Why is the 64x2 result trustworthy with one seed?* (it is less so; its interval only has game noise), *Isn't regret just agreement with a reference?* (yes, and that is the stated reason for the size failure), *How do you know the player doesn't cheat?* (leak test).

---

## 7. How to make the report

**Start from `report-draft.md`** (418 lines, already in the right shape: Introduction, What we compare, How true strength is
measured, Two kinds of metrics, How we judge a metric, Results, Discussion, Where to go, Open Questions, References,
Appendices). The final report is "the draft, polished", not a rewrite.

> The professor's requirements (Part 0): **ICML format, up to 6 pages of main text excluding references, optional
> 4-page supplement, one PDF/Word file per team on Canvas, hyperlink to the code.** The professor's suggested
> sections are in Part 0.4 (Abstract, Introduction and Background, Data, Pre-processing, Modelling, Results, Conclusion,
> References, project links). Use those headings so the grader can tick each box.

### How to fit 6 pages (the draft is much longer)
| Keep in the main 6 pages | Move to the 4-page supplement | Cut or link only |
|---|---|---|
| abstract, question, background (short) | the player's five steps in full | pre-registration timeline details (link to `results/final/prereg/`) |
| the 8 recipes (one table) and network sizes | the full metric table (all variants) | the remote-node details |
| Elo table (8 recipes) | bootstrap and Elo method details | the engine equivalence tables (link to `results/engine/`) |
| the two kinds of metric and how we judge | all reference variants and the choice-stability result | history of earlier rounds |
| results: figures 1 to 3 + the three small tables | the full size-test table and capacity notes | |
| discussion (short), limitations, lessons learned, future work, links | LLM-use and reused-code statements (if space is short) | |

Tip: write the 6-page version first as bullet points per section, then fill in. Each of the 3 figures should carry its message in
the caption so the text can be shorter.

### To-do list, in priority order
1. **Check every number against `results/final/`** (summary.json, the md/csv files). The draft states that all numbers
   come from there; verify that nothing drifted while editing.
2. **Insert the three figures** from `results/final/figures/` into section 6.2, 6.3 and 6.4 (the draft mentions them in
   text but does not embed them). Give each a caption that states the takeaway.
3. **Make it readable for a non-expert.** Section 3 (the player, the bootstrap, pre-registration) is dense. Add a short
   diagram of the player's five steps and a one-paragraph plain-language intro to Elo and Spearman. Move detail to an appendix if you hit the page limit.
4. **Fill in the team section.** The proposal listed per-person roles. The draft has no "who did what" paragraph. Write one
   honest paragraph with the real contributions.
5. **Reused code declaration (the course requires it).** Keep and extend the README's "Reused code" paragraph: `ts-env`
   and `ts-eval` (public, MIT licence, written by Bingyang before the course). Say that pipeline files ported from ts-eval name their origin in their docstrings.
6. **Keep Appendix A ("Changes from the proposal")** and add the one-line reason for each (time, and the question narrowed after round 1).
7. **Limitations paragraph** (new, short): use the weakness table in Part 4.
8. **Fit the professor's format** (Part 0): ICML template, **6 pages of main text** plus an optional 4-page supplement,
   references not counted. See "How to fit 6 pages" below.
9. **Report discipline:**
   - say "for the 50 networks and the player studied here";
   - keep the "Discussion/Why" section labelled as interpretation;
   - keep claims in section 6 tied to a table;
   - mention the pre-registration deviation (an interim reading was made while games ran and not used).
10. **Proofread, and check references** (Bradley-Terry 1952, Elo 1978, Efron-Tibshirani 1993, Lambert 2020, Irpan 2019, Paine 2020, Burges 2005 are in the draft).

### What the report's argument looks like in one paragraph (use as the abstract)
> We trained 50 value networks for *Twilight Struggle* that differ in where their training data come from and in size,
> and measured their true strength with a pre-registered 67,500-game tournament summarised as Elo. We then asked whether
> metrics that need no games can pick the strongest. Held-out log-loss and AUC rank training-data recipes almost
> perfectly or almost perfectly backwards depending on whose games make up the held-out set, and cannot separate
> networks of the same recipe. Per-move regret against a reference of strong networks works both between recipes
> (ρ = +0.95) and within a recipe (ρ = +0.57) but predicts the wrong direction when the network size changes. So no cheap metric
> we tested is reliable, and faster evaluation, such as the 10.9x faster engine we built, becomes the bottleneck.

---

## 8. Who does what, and a timeline

Suggested split (adjust to what each person actually did; the proposal's roles were Bingyang = engine/data/evaluation,
Aditi = linear models/LightGBM, Daniel = MLPs/distillation, Nicholas = metric code/correlation analysis/figures):

| Piece | Suggested owner | Notes |
|---|---|---|
| Slides 1 to 4 (game, value network, question, the 50 networks) | whoever has the least pipeline knowledge | uses only background and the recipe table |
| Slides 5, 6, 7 (tournament and Elo, two kinds of metric, judging) | Bingyang | knows the pipeline |
| Slides 8 to 11 (answer and evidence) | Nicholas | the metric analysis and figures |
| Slides 12 to 14 (why, where to go, open questions) | Aditi / Daniel | uses sections 7 to 9 of the draft |
| Report polish, figures in, number check | Nicholas + one reviewer | step 1 and 2 above |
| Team section, reused-code, **LLM-use statement** and proposal-changes text | everyone writes their own lines | required by the professor (Part 0) |
| **Peer assessment** (one page, each member's contributions) | everyone gives their contribution list; one person assembles | due 12-07 with the report, plus the Canvas peer evaluation |
| Move the report into the **ICML template** and cut to 6 pages | one person (Overleaf is easiest for sharing) | see "How to fit 6 pages" |
| Final read-through for consistency (slides vs report vs README) | one person who did not write it | |

| Date | Milestone |
|---|---|
| 11-28 to 11-29 | agree owners; check the Canvas presentation slot; build slides (with the Part 0.3 additions); check numbers |
| 11-30 | first full slide draft in one deck; dry run 1 (timed, aim 15 to 18 min) |
| 12-01 | fix slides from dry run; figures for the report; start the ICML version |
| 12-02 | dry run 2 with timer; backup slides ready |
| **12-03** | **presentation** |
| 12-04 to 12-06 | report: cut to 6 pages, supplement, limitations, lessons learned, links; LLM-use and reused-code text; peer-assessment page |
| **12-07 (midnight)** | **report PDF, code link and peer assessment on Canvas; Canvas peer evaluation** |

---

## 9. Glossary

| Term | Plain meaning |
|---|---|
| Value network (V) | a neural network that outputs P(this side wins) for a position |
| Candidate | one legal option at a decision |
| Look-ahead / value-greedy player | try every candidate one move ahead, score with V, play the best |
| Training recipe | where the data come from + how much + network size |
| Pool | all games played by one kind of player (weak, strong, self-play) |
| Weak / strong heuristic player | `greedy` / `safe_greedy_static` (SafeGreedy, never makes a move that loses on the spot) |
| Self-play | a network playing against itself to make new training games |
| Training seed | random number choice for network initial weights and data order |
| Game seed | fixes the deal and dice of one game; each is played from both sides |
| Held-out set | positions from games never used for training |
| AUC | chance a won position gets a higher prediction than a lost one (1 = perfect, 0.5 = random) |
| Log-loss | average "surprise" at the true result; lower = more accurate |
| ECE | gap between predicted and observed win rates |
| Kind 1 metric | prediction accuracy on a held-out set (log-loss, AUC, Brier, ECE) |
| Kind 2 metric | are the chosen moves right? (per-move regret, agreement with a reference) |
| Per-move regret | win probability given up per decision vs a reference's best candidate (lower is better) |
| Reference | average opinion of 15 strong networks (leaving out the tested one) |
| Elo | rating from games; only differences matter (+100 ~ 64%, +200 ~ 76%) |
| Bradley-Terry | the model that turns game results into Elo |
| Two-level bootstrap | resample game seeds and training seeds together to get honest 95% intervals |
| Spearman ρ | rank correlation between a metric and Elo: +1 same order, 0 unrelated, −1 reversed |
| Between / within recipes | ordering the 8 recipe averages / ordering the 5 seeds inside a recipe |
| Noise ceiling | the highest ρ a perfect metric could reach given Elo's own measurement noise |
| Pre-registration | design and decision rules written down and hashed before the first game |
| DEFCON 1 | nuclear-war track; the phasing player who brings it to 1 loses at once |

---

## 10. Where to find things

| I need... | Look here |
|---|---|
| The whole story in one page | top-level `README.md` |
| Full report text to polish | `docs/report/report-draft.md` |
| Slide-by-slide plan | `docs/report/slides-outline.md` |
| All final numbers | `results/final/` (start with `summary.json`, `README.md` index) |
| Elo of every recipe, all differences | `results/final/strength_scale.md`, `network_elo.csv` |
| Every metric vs Elo | `results/final/metric_validity.md`, `network_metrics.csv` |
| Network-size test | `results/final/capacity.md` |
| Cost numbers | `results/final/cost.md` |
| Figures | `results/final/figures/fig1..3_*.png` (redraw: `pipeline/analysis/final_scale/make_figures.py`) |
| Pre-registration | `results/final/prereg/README.md` |
| Engine speed-up and proof it's identical | `results/engine/README.md` |
| The proposal (what we promised) | `docs/proposal/proposal.md` |
| Old rounds (do not cite) | `history/` |
| The professor's requirements | Part 0 of this file (source: Canvas, Modules, Projects) |
| Run commands for the whole pipeline | README, section "Reproducing"; `pipeline/run_final_scale.sh` |

**Not in the repository** (on the lab server, available on request, per the README): the training pools, 50 trained networks
and the 67,500 game records. What you can reproduce from the repository alone: redraw the figures from the shipped tables
(`python pipeline/analysis/final_scale/make_figures.py`), run the SafeGreedy unit tests, and load the 5 shipped networks.
