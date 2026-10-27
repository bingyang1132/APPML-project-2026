# Term Project Pitch: Does a Better Value Function Make a Better Player?

Oct 21, 2026 · @Bingyang Liu

## Pitch in one line

We train 20 to 30 value functions for a strategy game and test whether their offline scores (AUC, log-loss) predict how well they actually play. Our bet: they mostly do not, and a ranking-style metric does better.

- **Why it fits the course:** a plain supervised classification problem with 3M+ rows, where leakage, bias-variance, calibration, ensembles and MoE all show up.
- **Why it is low-risk:** the game engine, data generator and evaluation harness already exist and run; we add the study on top.
- **Why it is interesting:** "good validation metric, bad downstream behavior" is a general ML problem (recommenders, reward models, LLM evals), and here we can measure both sides cheaply.

## Motivation: the offline score barely moves, the player changes a lot

&#91;embedded content: ts-eval technical report (2026-10-08), Tables 6 and 7 · value networks V2 and V3\]

Two value networks from the existing project score almost the same AUC, but the newer one wins 13.5 points more often (paired sign test p = 0.0004). The opposite failure also happened: a model that was best on per-move scores lost 80% of full games.

## Research question

**When we train a value function V(s) = P(win | position), how well do standard offline metrics predict the strength of the player built on it, and which offline metric predicts it best?**

Hypothesis: AUC rewards telling *games* apart ("this side is ahead"). A player only needs to rank the *few options inside one decision* ("coup here or there"). So a within-decision ranking metric should track win rate better than AUC or log-loss, and a pairwise ranking loss may train a stronger player than plain binary cross-entropy.

Sub-questions:

1. Across model families, data sizes and regularization, what is the rank correlation between each offline metric and win rate?
2. Does a within-decision ranking metric beat AUC as a predictor?
3. Does training with a ranking loss, or a phase-wise mixture of experts, change win rate at equal AUC?

## Data

The data is generated, not downloaded, so its size is up to us; the existing set is already 3.33 million rows by 3,081 features.

| Item | Value |
| --- | --- |
| Game | [Twilight Struggle](https://en.wikipedia.org/wiki/Twilight_Struggle): 2-player, hidden hands, dice, about 1,000 decisions per game |
| Row | one non-terminal position, seen from one side |
| Features | 3,081-dim encoding (board, hands, deck estimate, DEFCON, scores), plus a 237-dim legal-action mask |
| Label | final result for that side: win 1, draw 0.5, loss 0 |
| Existing set | 3.33 M positions from 118,865 self-play games |
| Generation cost | 100,000 games in 16 min on 56 CPU workers |
| Split | by game, never by row: positions from one game share a label |

The split matters: positions from one game share a label and their card vectors fingerprint the game, so a row-level split leaks. Even with a game-level split, a large MLP trained on 3,000 games was worse than a constant predictor.

## Method

Every model goes through the same two tests: an offline score on held-out positions, then 200 real games.

&#91;embedded content: study pipeline · 4 steps\]

**Step 1: a model zoo of 20 to 30 value functions,** trained on the same game-split data, changing one factor at a time.

| Factor | Settings |
| --- | --- |
| Model family | logistic regression (153 global features / all features), LightGBM, MLP of 3 sizes |
| Training size | 3K, 10K, 30K, 100K games (learning curve) |
| Regularization | dropout, weight decay, early stopping |
| Structure | ensemble of MLPs; mixture of experts gated by game phase (early / mid / late) |
| Loss | pointwise binary cross-entropy vs pairwise ranking loss over sibling options |

**Step 2: offline metrics** on held-out games: AUC, log-loss, calibration error (ECE), AUC by turn, and our proposed *decision-level agreement*: on held-out decisions, how often the model picks the same option as a strong reference player (the existing V3 + rules agent, 93% vs greedy).

**Step 3: downstream test.** Plug each V into the same one-step look-ahead player (try every legal option, score the result with V, pick the best). Play 200 games against the greedy baseline, 100 per side. Report win rate with a 95% Wilson interval and the cause of each loss.

**Step 4: analysis.** Scatter each offline metric against win rate, compute Spearman correlation, and study the models that score well offline but play badly.

## Course concepts covered

Nearly every lecture topic so far has a concrete place in the project.

| Course topic | Where it shows up |
| --- | --- |
| Regression / logistic regression | linear baselines on 153 global features and on all 3,081 features |
| Preprocessing, PCA | feature scaling; PCA on the 3,081-dim encoding as a reduced-input baseline |
| Classifier evaluation | AUC vs log-loss vs calibration vs decision-level agreement; Wilson intervals on win rate |
| Bias-variance, regularization | learning curves over 3K to 100K games; why the best epoch is the first |
| Ensembles and MoE | MLP ensembles; experts gated by game phase |
| Deep learning training | MLP sizes, dropout, weight decay, early stopping, SGD settings |
| Data leakage | game-level vs row-level split |

## Team split, compute and timeline

Nobody except the pipeline owner needs to learn the game: everyone else gets a matrix X, a label y, and one function `evaluate(model) -> win rate`.

| Member | Owns |
| --- | --- |
| Bingyang | environment, data generation, evaluation harness, reference player; keeps the pipeline running |
| Member 2 | linear models and LightGBM; learning curves over training size |
| Member 3 | MLPs: regularization sweep, ensembles, phase-gated MoE |
| Member 4 | ranking loss and decision-level metric; final correlation analysis and figures |

**Compute is not a bottleneck.** One game takes about 2.5 CPU-minutes, so 30 models × 200 games is about 250 core-hours, roughly 5 hours on 56 workers. Training runs on a lab machine with 4 × A6000.

&#91;embedded content: proposed schedule · course dates from the project guidelines and syllabus\]

All games finish before Exam 2 on Nov 19, so the last two weeks are only analysis, slides and the report.

## What exists, what is new, and the risks

The course requires us to declare reused code, so the outline will state this split explicitly.

| Already exists (Bingyang's prior project) | New in this course project |
| --- | --- |
| game engine, greedy baseline, data generator | the 20 to 30 model zoo and the controlled sweeps |
| one MLP value network (three rounds: V1 to V3) | the systematic offline-vs-downstream correlation study |
| one-step look-ahead player and 200-game test | decision-level agreement metric; pairwise ranking loss; phase-gated MoE |

Risks and answers:

- **Prior-work overlap.** Declare it in the outline and confirm with Prof. Ghosh before Oct 26.
- **AUC turns out to predict win rate well.** Still a finding; V2 vs V3 already suggests it will not.
- **Explaining the game in a 15-minute talk.** One slide; the ML problem is framed as positions in, win probability out.
- **Not an LLM project.** Stretch goal: train a small LLM (Qwen, 4B) on labels from weak and strong V and test whether a stronger V gives a stronger LLM player.

Backup topics if the team prefers something else:

- **B. LLM agent vs Bayesian optimization under expensive evaluations**, on pre-computed hyperparameter benchmarks such as [LCBench](https://github.com/automl/LCBench) and [YAHPO Gym](https://github.com/slds-lmu/yahpo_gym). Agentic, but more build work.
- **C. LLM routing as mixture-of-experts gating**, on [RouterBench](https://arxiv.org/abs/2403.12031): predict which model should answer a query. Easiest for everyone to grasp.

## Links and references

Code we build on:

- [ts-env](https://github.com/bingyang1132/ts-env): game engine and agent environment
- [ts-eval](https://github.com/bingyang1132/ts-eval): benchmark, value networks, technical report (source of the numbers above)

Methods:

- Jacobs, Jordan, Nowlan, Hinton. [Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79). Neural Computation, 1991.
- Burges et al. [Learning to Rank Using Gradient Descent](https://doi.org/10.1145/1102351.1102363) (RankNet). ICML 2005.
- Ke et al. [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). NeurIPS 2017.
- Guo et al. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). ICML 2017.
- Silver et al. [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815) (AlphaZero). 2017.

Backup topics: [LCBench](https://github.com/automl/LCBench), [YAHPO Gym](https://github.com/slds-lmu/yahpo_gym), [RouterBench](https://arxiv.org/abs/2403.12031).
