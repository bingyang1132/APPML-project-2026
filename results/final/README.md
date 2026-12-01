# Final results (the numbers of the README)

Everything here was measured with the player described in the README on both sides of every game (README, "How true
strength is measured"), on ts-env `544e59a`, in one run of 67,500 games on 2026-11-27 (10:33-18:31, 0 errors, 0
aborted games). The tables are exported from the lab's analysis outputs by
`pipeline/analysis/final_scale/export_tables.py`, which only copies and rounds; the figures are drawn from the
exported tables by `pipeline/analysis/final_scale/make_figures.py`.

| File | What it holds | README section |
|---|---|---|
| `strength_scale.md` | recipe-level Elo with intervals, the Elo of every seed, seed spread, all pre-registered differences between recipes, goodness of fit, the observed and fitted score of every pair | How true strength is measured |
| `network_elo.csv` | Elo of all 50 networks (network-level fit) | same |
| `metric_validity.md` | Spearman correlation of 21 cheap metrics with Elo at four levels, the noise ceiling, the pre-registered confirmatory test, the post-hoc comparison with the best held-out metric | Evidence (i) to (iii) |
| `network_metrics.csv` | every metric and the Elo of each of the 40 standard-size networks (the input of the correlations and the figures) | same |
| `capacity.md` | predictions for the networks of other sizes, written before their games were analysed, the measurements, the pre-registered verdicts, the direct scores | Evidence (iv) |
| `played_out_judge.md` | per-move regret and four other move-level metrics against the played-out judge: Spearman correlations at all levels, the network-size verdicts and Elo predictions, the training-length variants, the noise of the judge, and the same with 8 or 16 playouts | Evidence (v), Why |
| `played_out_judge_networks.csv` | every network's played-out-judge metrics and network-reference regret next to its Elo (73 networks: the 50, independent reference B and the follow-up networks; only differences in the played-out-judge regret are meaningful) | same |
| `training_length.md` | per-epoch train / held-out log-loss of the networks trained on the data of "Strong full", and the games of the training-length variants against "Strong full" | Evidence (vi) |
| `reference_bias.md` | per-move regret of the other-size networks under six references, the decisions where two ensembles choose differently, and how often two networks make the same choice | Why |
| `followup_summary.json` | the key numbers of the three follow-up tables in machine-readable form | Evidence (v), (vi) |
| `cost.md`, `cost_timing.json` | cost of each cheap metric and of playing; the engine speed-up | Two kinds of cheap metrics; Where to go (a) |
| `summary.json` | the key numbers in machine-readable form | all |
| `figures/` | Figures 1 to 3 | Evidence |
| `prereg/` | English translation of the pre-registered design, statistics, decision rules and predictions, with the times they were frozen and the SHA-256 fingerprints of the original records (kept on the lab server, available on request) | How true strength is measured |

**Names.** The tables use the README's names for the data recipes. In the code and in checkpoint names the
recipes have short codes: `Sm` / `cs_Smatch` = Weak 579k, `Nmt` / `r2_Nmatch` = Strong 579k, `Vf` / `cs_V1fonly` =
Self-play full 579k, `V1o` / `r2_V2only` = Self-play light 579k, `S` / `r1_S` = Weak full, `N` / `r1_N` = Strong
full, `Np` / `r2_Nplus` = Strong full + strong 579k, `Vx` / `r2_V2mixf` = Strong full + self-play 579k; the
network sizes are `Cb` / `cap_best` (128×2), `M64` / `cap_mlp64x2`, `M32` / `cap_mlp32x2`, `Rr` / `cap_res1024x4`.
The training pools are `S` (weak heuristic), `Nm` (strong heuristic), `V1` (light self-play) and `V1f` (full
self-play). The strong heuristic player is `safe_greedy_static` (SafeGreedy) in the code; the weak one is ts-env's
`greedy`.

**The training pools** (generated before the tournament; statistics in `history/results/`):

| Pool | Games | Training positions used | Source |
|---|---|---|---|
| weak heuristic (`S`) | 100,000 | 1,645,330 (all), or about 579,400 for "Weak 579k" | `history/results/round1/S_stats.json` |
| strong heuristic (`Nm`) | 100,000 | 2,906,414 (all), or 579,424 for "Strong 579k" | `history/results/round1/Nm_stats.json` |
| further strong heuristic games (`Nmp`) | 26,000 | 579,430, added in "Strong full + strong 579k" | `history/results/round2/Nmp_stats.json` |
| full self-play (`V1f`) | 20,606 used | 579,456 | `history/results/round2/V1f_cut.json` |
| light self-play (`V1`) | 20,025 | 579,400 | `history/results/round2/V1_stats.json` |

**The metric definitions.** Held-out metrics are computed on positions from games of each pool that were held out
of training (for the two heuristic pools, every game whose seed is divisible by 10), both sides' views, terminal
positions excluded. Per-move regret
uses 20,000 decisions sampled from recorded games in which networks of two of the strongest recipes played
networks of "Strong full"; only their positions are used, and every candidate was re-evaluated with the player's
procedure. A network's choice is the candidate with the highest mean
reading over look-ahead samples 0-3 (as in play); the reference reading is the mean over samples 8-23 and over the
reference networks, so the tested network and the reference never share a random sample. Only decisions with at
least two candidates count (19,681 of the 20,000).

**The follow-up** (2026-11-28; `played_out_judge.md`, `training_length.md`, `reference_bias.md`,
`played_out_judge_networks.csv`, `followup_summary.json`) was run after the tables above, with its analysis fixed in
advance (`prereg/`). Its tables are exported by `pipeline/analysis/why_deeper/export_followup.py` from the outputs
of the scripts next to it (`pipeline/run_why_deeper.sh` runs them in order). It adds new games only for the
training-length variants (4,000 games against "Strong full", 0 errors); the played-out judge uses the same 19,681
decisions as per-move regret, and Elo comes from the final scale.

**Strength numbers come from these games only.** The earlier rounds of the project (`history/`) used earlier
versions of the player and are not comparable.
