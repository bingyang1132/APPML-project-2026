# Q&A prep for `final.pptx` (APPML, ECE 381K.3)

How to use this: find the question, say the answer (2 to 4 short sentences), and go to the backup line only if
someone pushes. "S9" means slide 9 of `final.pptx` (the deck, not in this repository). File paths are relative to
the repository root unless they start with `ts-lab/` (the lab's private records, not in this repository). Answers
tagged **[not on slides]** use follow-up results that the deck does not show; in this repository they are evidence
(v) and (vi) of the README and `results/final/played_out_judge.md`, `training_length.md` and `reference_bias.md`.
Use them when asked, and say plainly that they are a follow-up.

**Note added when this file was archived in the repository.** The deck, and therefore answers such as Q1 and F5, stop at the main
study. The project's final answer includes the follow-up: accuracy metrics cannot pick the strongest network, and
per-move regret can, provided its judge is the game played out rather than other networks (README, Answer).

Three words to get right on stage:
- **recipe** = which games the training data came from, plus the data size (8 recipes, S8).
- **seed** = one training run of a recipe: same data, different random start and data order (5 per recipe).
- **Elo**: only differences mean anything. +100 Elo means the stronger side scores about 64%, +200 about 76%.

---

## Part 1. The ten most likely questions (Q9 and Q10 are the two hardest challenges)

**Q1. So, can you pick the strongest network without playing games?**
Partly, and each metric has a range of validity. Accuracy metrics like AUC and log-loss can rank *recipes*, but only
if the held-out set comes from the right games. They cannot tell apart the five seeds of one recipe. Per-move regret
can rank both recipes and seeds, but only among networks of the same size. Outside those ranges we still had to
play.
*Backup: S10, S11, S14. `README.md` "Where to go (b)"; `docs/report/report-draft.md` section 8(b).*

**Q2. Why doesn't a more accurate win predictor play better?**
Accuracy is averaged over many positions that differ a lot, mostly "who is ahead". When it plays, the network only
ranks a few candidate moves inside one position, and those are nearly tied. The strongest networks give up only about
0.004 win probability per decision against the reference. A network can be accurate on average and still order
those near-ties badly. Example: the five "Strong full" seeds all have AUC between 0.9040 and 0.9045, but their Elo
runs from 615 to 659.
*Backup: S9, S14. `README.md` "Why" and Evidence (ii); `results/final/network_metrics.csv`.*

**Q3. What exactly is per-move regret?**
We took 20,000 decisions from games between strong networks. At each one, a reference scores every candidate as a
win probability. The reference is the average reading of 15 networks from the three strongest recipes, with the
tested network left out. Regret is the reference's value of its own best move minus its value of the move our
network picks, averaged over decisions. It runs from about 0.004 per decision for the strongest recipes to about
0.012 for the weakest.
*Backup: S6 notes, S9 right panel. `README.md` "Two kinds of cheap metrics"; 19,681 of the 20,000 decisions have
at least two candidates (`results/final/README.md`).*

**Q4. How much does training-seed luck matter?**
A lot. The five seeds of one recipe differ by a standard deviation of 16 to 51 Elo. Each network's rating has only
13 to 15 Elo of game noise, so the seeds really do differ. For "Strong full" the seeds range from 615 to 659 Elo, a
44-Elo gap, which is roughly a 56% to 44% match by the Elo formula.
*Backup: S8, S9. `results/final/strength_scale.md` (sd over seeds; game-noise sd per network). The 56% is our
arithmetic from the Elo formula.*

**Q5. Your "between recipes" correlation uses only 8 points. Does +0.98 mean anything?**
It is 8 points, so we report a bootstrap interval with every number, and for AUC it is [+0.90, +1.00]. The more
informative test is the other bar: the same metric on the weak heuristic player's games gives −0.95. With 8 points,
the choice of held-out set matters more than the number of points does. Within recipes we use all 40 networks, with
each recipe's mean subtracted, and that level is the weak one: regret +0.57 [+0.12, +0.82].
*Backup: S9, S10, S12. `results/final/metric_validity.md`.*

**Q6. Why do the smaller networks play better than the standard one?**
On the slide that is what we measured: 128×2, 64×2 and 32×2 are +24, +42 and +46 Elo above 512×2 on the same data.
**[not on slides]** In a follow-up we found that the size isn't the cause; the standard network is over-trained. In
its third epoch, held-out log-loss goes back up. The same 512×2 trained for one epoch is +57 Elo [+39, +75] over the
standard network, and +40 [+19, +61] over the 128×2. Training the 128×2 for 6 epochs instead of 3 makes it 33 Elo
weaker [−62, −4].
*Backup: S11, S15. `results/final/capacity.md`; `ts-lab/pm/2026-11-28_appml_why_deeper.md`, section 4.1. If
someone challenges the sample size, go to Q9.*

**Q7. Is there any cheap metric that works across network sizes?**
**[not on slides]** Yes, if the judge is the game itself and not other networks. We kept per-move regret but
replaced the network reference with played-out results: each candidate at each of the 19,681 decisions is played to
the end 32 times by the strong heuristic player on both sides. With that judge, regret ranks recipes at +0.98 and
seeds at +0.58, and it gets all three smaller networks right, where the network reference got two of them backwards.
The catch: building it cost about 253 core-hours, once.
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md`, Conclusion and section 3. Within-recipe interval
[+0.03, +0.74] is weak.*

**Q8. How much compute do the cheap metrics actually save?**
Per network, a held-out metric takes about 1 GPU-second, and per-move regret about 1 CPU core-minute after a one-time
setup of about 10 core-hours. A 2,000-game comparison of two networks costs about 31 core-hours, roughly 2,000 times
more than regret. The whole 67,500-game tournament cost 862 core-hours, about 17 per network. The savings are real
only inside each metric's range of validity.
*Backup: S6. `results/final/cost.md`.*

### The two challenges we expect most

**Q9. "Smaller networks are stronger, and the metrics fail on them." Isn't that a few seeds and a lot of variance?**
That's a fair challenge, and only part of the claim survives it. The 128×2 has 5 seeds and measures +24 Elo
[+2, +46]: above zero, but only just. In head-to-head games against "Strong full", its five seeds score anywhere
from +1 to +38. The 64×2 and 32×2 are one network each.
Their +42 and +46 exclude zero only for game luck, and seed luck is not in those intervals. The strongest evidence
comes from a follow-up **[not on slides]**: the *same* 512×2, trained for 1 epoch instead of 3, with 3 seeds, is
+57 [+39, +75] (each seed +49 to +72). So "our standard recipe gets beaten" holds up, while "smaller is better" does
not: the difference comes from training length.

*Backup, for a follow-up question. What holds up, and what is only a hint:*

| Claim | Seeds | Evidence | Verdict |
|---|---|---|---|
| 128×2 beats standard 512×2 (same data) | 5 | +24 [+2, +46], two-level interval. Head-to-head against "Strong full" only: +17 [+5, +30] for games, **[−4, +38] two-level** | weak: barely above 0, and 0 is inside the interval on the head-to-head alone |
| 64×2 beats 512×2 | 1 | +42 [+18, +66], game noise only | one-seed hint |
| 32×2 beats 512×2 | 1 | +46 [+23, +69], game noise only | one-seed hint |
| residual 1024×4 vs 512×2 | 3 | +25 [−1, +52] | can't tell |
| Seed luck for comparison | 5 per recipe | sd over seeds 16 Elo for "Strong full" (same data as the size variants), 16 to 51 across recipes | +42 and +46 are about 2.6 to 2.9 times the 16-Elo seed sd: suggestive, not proof (our arithmetic) |
| Standard recipe is over-trained | 3 | 512×2, 1 epoch: +57 [+39, +75], two-level [+33, +83]; seeds +50 / +72 / +49; minus 128×2: +40 [+19, +61] | holds |
| Same, at a larger size | 3 (2 trained afterwards) | 2048×2, 1 epoch: +68 [+52, +86], two-level [+44, +94] | holds, partly post hoc |
| Longer training hurts a small network | 1 | 128×2 at 6 epochs minus 3 epochs: −33 [−62, −4] | one-seed hint |
| Pipeline check | 1 | a second standard 512×2: −8 [−36, +22] | no bias found |
| Network-reference regret gets the smaller networks wrong | | metric difference (10⁻³ win probability, + = predicted stronger), bootstrap over decisions clustered by game: 128×2 −0.03 [−0.11, +0.04]; 64×2 −0.18 [−0.31, −0.05]; 32×2 −0.77 [−0.91, −0.63]; as Elo: −1 / −4 / −19 | holds for 64×2 and 32×2. For 128×2 it is "no difference": calling −1 Elo "wrong" overstates it |
| Played-out-judge regret gets them right | | 128×2 +0.87 [+0.56, +1.19]; 64×2 +0.94 [+0.45, +1.44]; 32×2 +0.94 [+0.37, +1.47]; as Elo: +58 / +62 / +62 | holds, with three caveats. It overestimates the gap (+58 predicted against +24 measured). It was defined when we already knew which way the truth went, though before any metric was computed. Two of the three networks are single seeds |

*Sources: `results/final/capacity.md`; `results/final/strength_scale.md`; `ts-lab/pm/2026-11-28_appml_why_deeper.md`
sections 3.2, 4.1 and 4.2. The "1 epoch" Elo values come from new games against the five "Strong full" networks
(500 games per network). On that same statistic the size networks score +17 / +31 / +46, not +24 / +42 / +46, so
compare like with like.*

**Q10. Maybe the metrics fail because of a training–use mismatch, not because offline evaluation is hopeless?**
We agree, and that's close to our own reading. We never claim offline evaluation is hopeless: per-move regret with a
played-out judge is an offline metric, and it works. The network is trained to predict game outcomes for positions
from the data-generating player's games, but in play it ranks the near-tied positions that follow each candidate
move. Accuracy metrics measure the first job. What we haven't tested is whether changing the training objective,
for example a ranking loss or training on those follow-up positions, would make accuracy metrics valid again. That
is an open question.

*Backup: the evidence we have.*
- *Supports the mismatch reading:* accuracy measured on positions from the value players' own games (game-result
  log-loss at the 20,000 decision points) still fails: +0.14 [−0.05, +0.67] between recipes and −0.12
  [−0.45, +0.27] within. So a closer position distribution alone doesn't fix it.
- *Supports it:* even move-level accuracy fails **[not on slides]**. Predicting how much each move changes the win
  chance, checked against played-out truth, gives −0.02 [−0.19, +0.17] between recipes. The typical true gap between
  the top two moves (median 0.016) is far below the playout noise (standard error of that gap about 0.07, with
32 playouts). Only "did you pick the
  right move" tracks strength.
- *Limits the claim:* within one data pool, held-out log-loss did follow training length. The 1-epoch networks have
  better log-loss (0.383 against 0.390) and play stronger. Accuracy isn't useless; it fails across held-out sets and
  on near-ties.
- *Sources:* `results/final/metric_validity.md` (row "log-loss of the final game result at the decision-point
  positions"); `ts-lab/pm/2026-11-28_appml_why_deeper.md` section 3.1 (T2), Conclusion and section 3.2 (last
  bullet); `README.md` "Why".

---

## Part 2. By topic

### A. The game and the setup

**A1. Why Twilight Struggle?**
It is hard in the ways that matter for game AI: hidden hands, dice, and long games. A game is ten turns and a few
hundred small decisions. You can also lose outright, for example by triggering DEFCON 1. And we have our own
open-source engine for it, so we can run tens of thousands of games.
*Backup: S4. `docs/report/report-draft.md` 1.1.*

**A2. Is that screenshot on S4 your engine?**
No. That is the commercial digital edition, shown only to illustrate the board. Our engine, ts-env, has no graphics:
it is a Python rules engine that breaks every move into small decisions, such as which card, how to use it and which
country.
*Backup: S4. `README.md` Background.*

**A3. How do you know your engine plays by the rules?**
It has a full test suite, including card-by-card tests whose expectations are quoted from the card text, rulebook or
FAQ. A rules audit in November 2026 fixed every issue it found, and the remaining gaps are documented. For this
project we also checked that the faster engine plays identical games: we replayed 3,998 recorded games, and the
suite reports 822 passed and 4 skipped.
*Backup: `third_party/ts-env/docs/known_gaps.md`; `results/engine/README.md`.*

### B. How the AI plays

**B1. How does a win-probability network choose a move?**
It looks one move ahead. It keeps the 10 best candidates by the strong heuristic player's quick score, then tries
each one on a copy of the game until the current action round is over, and reads the network there. If dice or
hidden cards play a part, it repeats this with 4 samples and averages. It drops moves that lose on the spot, then
plays the highest value.
*Backup: S5. `README.md` "The player"; `docs/report/report-draft.md` 3.1.*

**B2. Doesn't the look-ahead peek at the opponent's hand?**
No. In every copy, everything the mover can't see is re-dealt, meaning the opponent's hand and the deck order, and
the dice are reseeded. A leak test on 320 positions confirmed that the values and choices don't change when the
hidden information is re-randomized, while an agent allowed to peek does change.
*Backup: S5. `docs/report/report-draft.md` 3.1 (leak test).*

**B3. What are the "gameplay safety rules" on S5?**
Two filters with no card names in them. First, drop a move if the look-ahead shows it loses the game on the spot.
Second, drop a move that leaves you with fewer safe cards than the action rounds you still have to play this turn.
That count uses the hand, the DEFCON level and the remaining rounds.
*Backup: S5. `docs/report/report-draft.md` 3.1 step 4.*

### C. The 50 networks and training

**C1. What is the heuristic player that generated the data?**
A hand-written player that scores moves with fixed heuristics. The weak version often loses outright through its
own blunders. The strong version, which we call SafeGreedy, uses the same heuristics but never plays a move that,
from what it can see, loses on the spot. Each heuristic pool has 100,000 games, mixed with noisier variants of the
player.
*Backup: S8. `docs/report/report-draft.md` 2.1.*

**C2. What are the 3,081 input features?**
One side's view of the position: 84 countries × 27 features, 153 global features, and six 110-card blocks, such
as hand, discard and removed cards. Only information that side can see is included.
*Backup: S5, S7. `docs/report/report-draft.md` 1.1.*

**C3. Why train on weak-player data at all?**
To have recipes that we expected to be clearly worse, so the strength scale covers a wide range. It worked: "Strong
579k" beats "Weak 579k" by 228 Elo [+177, +281] on the same amount of data. These recipes also produce the most
striking failure of accuracy metrics: networks trained on weak games predict weak games best and play worst.
*Backup: S8, S12. `results/final/strength_scale.md` (pre-registered differences).*

**C4. Self-play is supposed to be better. Why are the self-play recipes weaker?**
Ours was a single generation. A "Strong full" network played itself, and we trained on about 20,000 of those games.
At equal data size, self-play data gave networks 77 Elo weaker [−115, −39] than strong heuristic data. We have not
run the repeated self-play-and-retrain loop that self-play methods depend on.
*Backup: S8. `results/final/strength_scale.md`; self-play network = "Strong full" seed 0
(`docs/report/report-draft.md` 2.1).*

**C5. The standard network trains for 3 epochs and keeps the best epoch. Isn't that already guarding against
overfitting?**
Partly. We keep the epoch with the lowest held-out log-loss, usually the second. But the learning-rate schedule
depends on the total number of epochs, so "epoch 2 of a 3-epoch run" isn't the same as "a 1-epoch run". **[not on
slides]** A 1-epoch run has better held-out log-loss, 0.383 against 0.389–0.392, and plays 57 Elo stronger. So yes,
the standard recipe is over-trained, and that's an honest weakness of our setup.
*Backup: S7. `ts-lab/pm/2026-11-28_appml_why_deeper.md` section 4.1 (OneCycle schedule; per-epoch table).*

### D. Is the Elo scale trustworthy?

**D1. How was Elo measured?**
We ran a 67,500-game tournament: every recipe against every other, five seeds against five; every network against
the strong heuristic player; and the four other sizes against five recipes. Each game seed was played twice with
the sides swapped, and the same seeds were reused across all pairs. It ran with 0 errors and 0 aborted games. We fit
a Bradley–Terry model, with the strong heuristic player fixed at 0.
*Backup: S6, S16. `docs/report/report-draft.md` 3.2–3.3.*

**D2. Your networks are rated 350 to 660. Above what?**
Above the strong heuristic player, which is fixed at 0. Every network beats it easily; it scores only 1.7% to 14.1%
against the eight recipes. So we only interpret differences between networks, and the recipes span about 300 Elo.
*Backup: S9 x-axis. `results/final/strength_scale.md` score matrix.*

**D3. Does the Elo model actually fit the games?**
Mostly. With the two-level bootstrap variance as the error model, the pre-registered test gives X² = 11.2 on 28
degrees of freedom (p = 1.00). At network level the deviance is 612 on 700 degrees of freedom (p = 0.99). With pure
binomial variance, the recipe-level fit is worse (G² = 50.8 on 28 df, p = 0.005). That is extra variation from
seeds, which is exactly why our intervals resample seeds as well as games.
*Backup: `results/final/strength_scale.md` goodness of fit.*

**D4. Could you have tuned the analysis after seeing the results?**
We pre-registered it. The design, statistics and decision rules were frozen and hashed at 10:32:59 on 2026-11-27,
one minute before the first game. The predictions for the other-size networks were hashed before any of their games
was analysed. One deviation is documented: an interim look while games were running, and none of its numbers is
used.
*Backup: `results/final/prereg/README.md`; `docs/report/report-draft.md` 3.4.*

### E. The two kinds of metrics and why they fail

**E1. What's on S12, and why does log-loss flip sign?**
It's the same metric, log-loss, on four different held-out sets. On the strong heuristic player's games it ranks
recipes at +0.98. On the weak player's games it gives −0.95, almost exactly backwards. Networks trained on weak games
predict weak games best and play worst. Averaging all four sets gives +0.33, which is useless. We only knew which set
was "right" after playing.
*Backup: S12. `results/final/metric_validity.md`.*

**E2. "Own training-pool held-out" gives +1.00. Why not just use that?**
Each network is scored on held-out games from its own training pool, so it never needs a choice of set. It ranks
recipes perfectly, +1.00 [+0.86, +1.00], but within recipes it is +0.19 [−0.27, +0.52], no signal. It also compares
every recipe on a different test set, so it works only because better data pools here happened to be the harder
ones. We wouldn't trust that to carry over.
*Backup: S12, S13 (61% of pairs). `results/final/metric_validity.md`. The last sentence is our interpretation.*

**E3. Within one recipe, are accuracy metrics really no better than a coin flip?**
About. Log-loss orders the 80 same-recipe pairs correctly 53% of the time, and AUC 57%. Every held-out metric's
within-recipe interval contains 0. Per-move regret gets 64% right and has the only within-recipe signal,
+0.57 [+0.12, +0.82].
*Backup: S10, S13. `results/final/metric_validity.md` (last column; 8 recipes × 10 pairs = 80).*

**E4. What does S13 show?**
For every metric, the share of same-recipe pairs it orders correctly; 50% is chance. Accuracy metrics sit between
34% and 61%. The move-choice metrics, regret and agreement under different references, reach 64% to 75%. The best is
the candidate-order Kendall tau at 75%. So move-level metrics help, but even the best gets one pair in four wrong.
*Backup: S13. `results/final/metric_validity.md` last column. **Caution:** S13 shows two-seat consistency at 41%;
the source table says 0.59 (59%). Also, two-seat consistency, game-result log-loss and choice stability are
"other" metrics in the source, not move-choice metrics, although S13 colours them green.*

**E5. Isn't regret circular? The reference is made of networks you're also testing.**
The tested network is always left out of the reference, and the reference never shares a look-ahead sample with
it. We also tried four other references. Leaving out the whole recipe gives +0.95 / +0.57. Five 128×2 networks
give +0.98 / +0.59. A recipe not on the scale gives +0.98 / +0.63. All other recipes' networks give +1.00 / +0.64
(between / within). The result doesn't depend on which reference we used, as long as the networks are the standard
size.
*Backup: S13 (green rows). `results/final/metric_validity.md`.*

**E6. Is regret significantly better than the accuracy metrics, or just numerically?**
In the pre-registered test on the 30 networks outside the two weak-data recipes, regret's correlation beats
four-set log-loss by +0.96 [+0.47, +1.28] and four-set AUC by +0.26 [+0.06, +0.41]. Against the *best* held-out
metric, which we chose after the fact, it is level between recipes (−0.02) and ahead within recipes by only
+0.46 [+0.02, +0.78], just above zero.
*Backup: S10. `results/final/metric_validity.md` (confirmatory test; post hoc).*

**E7. Why does per-move regret get the smaller networks wrong (S11)?**
It measures agreement with a reference, not with the truth, and the reference is made entirely of standard 512×2
networks. **[not on slides]** On the roughly one decision in five where the 128×2 and the standard networks
disagree, the reference sides with the 128×2 only 37.7% of the time. Playing both moves out many times gives
51.8%, about even. The reference marks other sizes down for being different, not for being worse. A reference of
residual networks gets the direction right.
*Backup: S11, S14. `ts-lab/pm/2026-11-28_appml_why_deeper.md` section 4.2.*

**E8. Log-loss got the direction right on S11. Why not just use log-loss for size?**
It got the direction right but predicted about a third of the gap: +11 on average for the three smaller networks,
against +37 measured. For the residual network, both metrics predicted weaker, but it isn't: +25 [−1, +52]. So
log-loss tells you which way, not how much.
*Backup: S11. `results/final/capacity.md`; `README.md` Evidence (iv).*

### F. The played-out judge [not on slides]

**F1. What is the played-out judge?**
For each of the 19,681 decisions, every candidate move is played to the end of the game 32 times. The strong
heuristic player plays both sides, hidden cards are re-dealt, and the dice are reseeded. The candidate's average
result is its score. Per-move regret is computed exactly as before, with this score as the reference.
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md` sections 0.2, 1.*

**F2. That's over 4 million games. How is that "cheap"?**
It's 4,276,512 playouts, and it isn't cheap to build: about 253 core-hours, about what 16,000 tournament games cost.
But each playout is heuristic against heuristic, about 0.07–0.17 CPU-seconds, against 55 CPU-seconds for one game
between two value networks. And it's paid once. After that, scoring a new network takes under a minute. By our
arithmetic it pays for itself after about eight networks, compared with one 2,000-game comparison per network.
The difference from just playing is reuse. The playouts use no network, so they are built once and serve every
future network, while games have to be replayed for each new network.
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md` sections 0.2, 1; `results/final/cost.md` (31 core-hours per
2,000 games). "About eight" = 253 / 31, our arithmetic.*

**F3. Isn't it circular, since you judge with the same heuristic player that made the training data?**
It isn't circular with respect to Elo. Elo comes from games between value-network players, and the judge comes from
heuristic playouts that use no network. But the judge is biased toward that heuristic player. Its verdict is "your
win chance if SafeGreedy finishes the game for both sides". In one hand-checked case, the gap was inflated because
SafeGreedy lost by holding a scoring card. We did not test playouts by the value player, which cost 114–339
CPU-seconds each.
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md` sections 0.2, 2.2 (#8), "回答不了".*

**F4. With 32 playouts, isn't each decision mostly noise?**
Yes. In only 1.3% of decisions is the true gap between the top two moves more than twice its standard error. It
works only as an average over about 20,000 decisions. With 16 playouts instead of 32, the within-recipe interval
already includes 0: +0.49 [−0.20, +0.68].
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md` section 2.1.*

**F5. Then why isn't this on your slides as the answer?**
Say this honestly: it came as a follow-up, and it has limits we haven't closed. The judge is defined by the
heuristic player's playouts, the within-recipe signal is weak (lower bound +0.03), and the decisions all come from
games of standard-size networks. On the slides we stop at what the main, pre-registered study shows.
*Backup: `ts-lab/pm/2026-11-28_appml_why_deeper.md` Conclusion and section 5.*

### G. Statistics and sample size

**G1. What do your error bars contain?**
They are 95% two-level bootstrap intervals. Each replicate resamples games and training seeds at the same time, so
an interval covers both the luck of the games and the luck of training. For the correlations, the bootstrap also
resamples the metric's own measurement noise.
*Backup: S9–S11. `README.md` Intervals; `docs/report/report-draft.md` 3.3, 5.*

**G2. What's the best correlation any metric could reach?**
Elo is itself noisy, so even a perfect metric would not reach 1. We estimated the ceiling at 1.00 between recipes
and 0.96 within recipes. Regret's +0.57 within recipes is well below that ceiling.
*Backup: `results/final/metric_validity.md` (ceiling row).*

**G3. You compared about 20 metrics. Isn't something bound to look good by chance?**
The main metric, per-move regret with the strong-ensemble reference, and the controls, four-set log-loss and AUC,
were fixed in advance, and so was the decision rule. The other rows are reported for context and are not corrected
for multiple comparisons. Treat them as descriptive.
*Backup: S13. `results/final/metric_validity.md` ("pre-registered, main"; confirmatory test section).*

### H. Generality

**H1. You studied one game. Does this generalize?**
We don't know yet. We studied one game, one way of playing (one-move look-ahead) and 50 fully connected networks:
standard MLPs, three smaller ones and one residual MLP. S11 shows that a change of architecture is exactly where our
best metric broke, so we would check any cheap metric against games before using it on a new architecture. We expect
the mechanism to carry over: accuracy is averaged over positions, while play depends on ordering near-tied moves.
Similar gaps are known elsewhere, for example validation loss as a poor guide to control in model-based RL. But we
haven't tested any other game.
*Backup: S14, S17 (Lambert et al. 2020; Irpan et al. 2019; Paine et al. 2020). `README.md` Open Questions.*

**H2. Why not MCTS or AlphaZero-style self-play?**
Our question is about choosing among value networks, so we held the player fixed. We did look at deeper search
**[not on slides]**. We built our own two-ply search player, the same class of algorithm as the digital edition's
AI, and used it only for evaluation. Over 400 games against an earlier version of our one-move player it scored
0.525 [0.477, 0.571], not clearly stronger. Self-play we ran for only one generation (C4). A full AlphaZero loop is
future work.
*Backup: `ts-lab/pm/2026-11-26_search_opponent.md` Conclusion. Earlier player version, not the tournament
player.*

**H3. How strong is your AI against people?**
We don't have a real answer. We have exactly one complete game against a human player, with an earlier version of
the AI. The human played the US with a 2-influence handicap bonus and won by reaching 20 victory points in turn 7.
That's an anecdote, not a measurement.
*Backup: `ts-lab/pm/2026-11-27_appml_human_games.md` section 0.1.*

### I. Limitations and next steps

**I1. Your biggest limitation?**
Three things. Every metric has a range of validity that we found only by playing. Regret measures agreement with a
reference, not with the truth. And confirming any metric still needs expensive games. A smaller one: all 20,000
decisions come from games between strong standard-size networks.
*Backup: S15. `README.md` Open Questions.*

**I2. You say gameplay is still necessary. Then what's the contribution?**
Two things. First, a map of where each cheap metric can be trusted and where it fails, measured on 50 networks
against a pre-registered 67,500-game scale. Second, because playing stays necessary, we made it cheaper: the engine
speed-up made the full tournament an 8-hour run on one machine.
*Backup: S14–S16.*

**I3. How did you get the 10.9× speed-up, and does it change results?**
The player copies the game about 22 times per decision, and each copy used to replay the whole game from the start.
Now a copy resumes from a checkpoint. On 15 recorded games, a game took 289 CPU-seconds before and 27 after. No rule
and no random draw changed, and replayed games are identical step for step.
*Backup: S15. `results/engine/README.md`; `results/final/cost.md`.*

**I4. S15 says 27 CPU-seconds per game, but the tournament cost 55 per game. Which is it?**
Both. The 289-to-27 benchmark was measured on recorded games of an earlier, lighter version of the player. The
tournament player reads later and has an extra safety filter, and costs about 55 CPU-seconds per game between two
value networks. The 3.6 days is extrapolated from the 10.9× ratio, not measured.
*Backup: S15. `results/engine/README.md` (written 2026-11-26, before the final player);
`results/final/strength_scale.md` (55 s); `results/final/cost.md` ("extrapolated").*

**I5. What is "noise levels of evaluation" on S15?**
At many decisions the gap between the top candidates is about as small as the sampling error of the look-ahead
itself. How much playing strength we'd gain by reducing that noise hasn't been measured for the tournament player.
On an earlier version, averaging 5 seeds and using 8 samples instead of 4 raised the score by 12.3 points
[10.1, 14.5] over 4,000 games, without training anything.
*Backup: S15. `README.md` Open Questions; `ts-lab/pm/2026-11-26_appml_denoise.md` part 2 (earlier player).*

### J. Team and tools

**J1. Who did what?**
*Fill in before the talk; we could not verify this from the files.* One verified fact: the engine (ts-env) and an
earlier evaluation codebase were written by Bingyang before the course and are reused under the MIT licence.
*Backup: `README.md` "Reused code".*

**J2. How much did AI tools do?**
As disclosed on S17: ChatGPT, Claude and GitHub Copilot helped with code, data visualization and grammar. Every
reported number comes from our own runs, and the tables that feed the slides are in the repository.
*Backup: S17. `results/final/`.*

---

## Slide coverage check

| Slide | Questions |
|---|---|
| S1 title | Q2 (the title effect) |
| S3 overview | Q1 |
| S4 game | A1, A2, A3 |
| S5 value predictor | B1, B2, B3, C2 |
| S6 cheap vs simulation | Q3, Q8, D1 |
| S7 design and training | C2, C5 |
| S8 network table | C1, C3, C4, Q4 |
| S9 AUC vs regret | Q2, Q3, Q5, D2 |
| S10 correlation bars | Q5, E3, E6 |
| S11 network size | Q6, Q9, E7, E8 |
| S12 log-loss by held-out set | E1, E2 |
| S13 pair accuracy | E4, E5, G3 |
| S14 why they fail | Q2, Q10, E7, H1 |
| S15 limitations, next steps | I1, I3, I4, I5, Q6 |
| S16 summary | I2, Q1, Q7 |
| S17 references | H1, J2 |

## Could not verify

- The division of labour (J1). The proposal's planned roles (`docs/proposal/proposal.md` section 5) describe work
  that was mostly not run (its Parts A and C), so they are not used here.
- Who played the single human game (H4); the source says only that the human won.
