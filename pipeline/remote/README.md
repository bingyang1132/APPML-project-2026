# Remote CPU nodes for APPML v2 games (2026-11-25)

In round 2 part of the games ran on two extra CPU nodes (eda01, eda02, 20 threads each) next to the main server
(eda03, 128 threads). This directory holds the tools that did it. They were adapted from the lab layout to this
repository's layout (paths only) and syntax-checked, but not re-run on the nodes in this layout.

**Conclusion.** A node replays the main server's games **step-identically only 61–93 % of the time**: the value
net's float32 forward differs in the last bits between the AMD EPYC (main server) and the Intel CPUs, and no
node-side environment setting removes this. Remote games are **statistically equivalent, not step-identical**.
Each node is deterministic on its own (same games on any worker count and on either engine), and the fast engine
(`544e59a`) gives exactly the same games as `dd93090` on every machine. Defaults: the pinned fast engine, 20 workers
per node, nice 0. On the main workload (masked value player vs SafeGreedy) one node is worth about 35 (eda01) or 27
(eda02) fully loaded main-server cores.

## Layout (each node's local disk; node dir = `$APPML_NODE_DIR`, default `$HOME/appml-node`)

```
<node>/
  env/                       python 3.12.14 (conda-forge h5f976f7_3), numpy 2.3.4, torch 2.13.0+cpu, pytest 9.1.1
  bin/micromamba             installer only (package cache removed)
  repo/third_party/ts-env/   engine at the pinned commit (git, detached, clean)
  ts-env-ref/                optional reference engine (sync_node.sh --ref-commit dd93090), for same-node audits
  repo/pipeline/             code mirror (no data / results / train / analysis)
  repo/checkpoints/          the shipped checkpoints; repo/runs/checkpoints/ trained ones (r1_*, r2_*, --ckpt)
  run/<tag>/                 plan.json, launch.*.json, pid (= process group), runner.log, exit_code, stopped
  out/<tag>/                 runner output: <group>.jsonl, .log.jsonl, .jsonl.run.json, errors.jsonl, node*.json
```

`repo/` mirrors this repository. `remote_launch.sh` rewrites every `<repo>/` string in a plan to `<node>/repo/`, so
checkpoints named in a plan must live under the repository (`checkpoints/` or `runs/checkpoints/`). The runners
and the per-game logic are the main server's files, unchanged.

Python versions match the main server's game runs (python 3.12.14, numpy 2.3.4, torch 2.13.0+cu129 there). The
node env has `PYTHONNOUSERSITE=1`, so it never sees a per-user site-packages. The torch build is the CPU wheel of
the same commit (cf30153) with the same MKL 2024.2 / oneDNN 3.12.

## Usage (all from the main server, in `pipeline/`)

| step | command |
|---|---|
| sync code / engine / checkpoints (re-run after any change) | `remote/sync_node.sh eda01 [--ckpt 'r2_*'] [--all-ckpts] [--ref-commit dd93090] [--setup]` |
| start a plan (detached) | `remote/remote_launch.sh eda02 plan.json mytag [-- --interleave]` |
| options | `--resume`, `--workers N`, `--nice N`, `--engine pinned\|ref\|DIR` (or `APPML_ENGINE=`), `--runner r1\|search`, `--env VAR=VAL` |
| progress | `remote/remote_status.sh eda02 [mytag]` |
| pull results | `remote/remote_collect.sh eda02 mytag [dest] [--rows-only]` (default dest `$APPML_DATA/remote_in/eda02/mytag/`) |
| stop one tag | `remote/remote_stop.sh eda02 mytag` (then `remote_launch.sh ... mytag --resume` continues) |
| pool V1f on a node | `remote/gen_v1f_node.sh eda01 <first seed> <games> <workers>` (round 2; collect with `run_round2_v1f.sh collect`) |

* Plans use the `agent/run_games_r1.py` format (or `search/run_search.py` with `--runner search`). The runner
  defaults apply unless you pass arguments after `--` (prune 10, k 4, salt a, safe_greedy_static completer,
  scorer and mask opponent). Seeds, salts and row fields are those of the main server.
* `remote_launch.sh` refuses a tag that is running, and refuses an existing tag unless `--resume` is given. It
  checks after 8 s that the runner is alive and prints the tail of `runner.log` otherwise.
* `remote_stop.sh` signals only the process group recorded in `run/<tag>/pid`, after checking that the group
  leader's command line names this tag. It sends SIGTERM, then SIGKILL after 30 s. It never uses pkill patterns.
* `remote_collect.sh` only pulls and never deletes, so re-running it refreshes the copy. A destination inside
  `games_r1/` or `games_r2/` is refused before anything is created. It prints per-group counts and flags torn lines.
* Tested on 2026-11-25 (lab layout) with a 40-game plan, on both nodes and both engines: launch → status → stop
  mid-run (eda02 after 21/40 games, eda01 reference engine after 8/40) → relaunch without `--resume` refused →
  `--resume` → DONE 40/40 with no duplicate (seed, side) → collect. The runs survive the end of the ssh session.
* Disk: about 20 KB per game in `.log.jsonl`, plus less than 1 KB of row. Use `--rows-only` when the histories are
  not needed; the step-by-step check needs them.

Helpers: `node_run.py` (node entry point; writes `node.json` and `node_end.*.json` with the CPU seconds of the
whole process tree), `compare_games.py` (step-by-step comparison with recorded games), `diag_divergence.py`
(option values at the first divergent decision), `probe_value.py` (bitwise probe of the features and of the value
forward), `timing.py`, `setup_node.sh` (runs on the node). The same-node engine audit of round 2 is
`agent/audit_remote.py`.

## Cross-machine consistency (measured 2026-11-25)

Reference: the main server's recorded games (`games_r1/`, `games_r2/`). The consistency plan has 36 games: b_N_s0
(value player with mask vs SafeGreedy, 10 games), a_Nearly_s0 (no mask vs SafeGreedy, 10), f_S_s0_vs_N_s0
(value vs value, no mask, 10) and h_V2mix_s0 (value vs value, both masked, 6). All runs use seeds from 7000.
A divergence is the first history step where the actions differ. "Per step" divides the first divergences by the
atomic steps compared, counting both players and single-option steps, up to and including each game's first
divergence. "ref" is the rules-fix release `dd93090`, "fast" the fast engine `544e59a`.

| run | engine | games | step-identical | same result row | first divergences / steps |
|---|---|---|---|---|---|
| **main server control** b_N_s0 | ref | 10 | **10 (100 %)** | 10 | 0 / 3575 |
| **main server control** all 4 groups | fast | 36 | **36 (100 %)** | 36 | 0 / 10721 |
| eda01 | ref | 36 | 22 (61 %) | 31 | 14 / 8157 = 1.7e-3 |
| eda01 | fast | 36 | 22 (61 %), same games as ref | 31 | 14 / 8157 |
| eda01 b_N_s0 seeds 7000–7049 | fast | 100 | 70 (70 %) | 95 | 30 / 29543 = 1.0e-3 |
| eda02 | ref | 36 | 27 (75 %) | 34 | 9 / 9395 = 9.6e-4 |
| eda02 | fast | 36 | 27 (75 %), same games as ref | 34 | 9 / 9395 |
| eda02 b_N_s0 seeds 7000–7049 | fast | 100 | 93 (93 %) | 98 | 7 / 36470 = 1.9e-4 |
| eda02 tool test (b_S_s0, a_Nearly_s1) | fast | 40 | 33 (83 %) | 36 | 7 / 13728 |
| eda01 tool test (same plan) | fast | 40 | 25 (62 %) | 35 | 15 / 11046 |
| eda01 vs eda02 (ref) | | 36 | 21 (58 %) | 31 | 15 / 8322 |
| eda01 + `MKL_ENABLE_INSTRUCTIONS=SSE4_2` (requested as AVX) | ref | 36 | 30 (83 %) | 35 | 6 / 9638 |

By group (reference engine): masked vs SG 7/10 (eda01) and 9/10 (eda02) identical; unmasked vs SG 8/10 and 9/10;
value vs value (f) 4/10 and 6/10; both masked (h) 3/6 and 3/6. Divergences are more frequent when both seats
are value players.

Within one machine: reference vs fast engine is 36/36 identical on eda01 and on eda02. The 100-game runs at 10
and at 20 workers are 100/100 identical to each other. A run stopped after 8/40 games and resumed (eda01,
reference engine) is 40/40 identical to the uninterrupted fast run. The search-player smoke run (4 games, eda01,
fast) reproduced the main server's recorded results (same winner, reason, turn and steps).

Statistics agree: b_N_s0 seeds 7000–7049 score 0.96 on the main server, eda01 and eda02 (100 games each, no
self-end).

**Cause.** The features are bitwise identical across the three machines (826 positions × 3081 values,
`probe_value.py`). The value-net outputs are not: 20–45 % of rows differ by 1–2 float32 ulp (|Δ| ≤ 1.8e-7). The
main server's MKL takes its generic "Intel Architecture processors" path on the AMD EPYC. The nodes take the AVX2
path (i7-12700) or the AVX-512 path (i9-7900X) for SGEMM. The main server itself already gives different last bits
for the same row in batches of different size. `diag_divergence.py` replays each game to its first divergent
decision on both machines. All 23 divergences of the 36-game runs (14 on eda01, 9 on eda02, reference engine) are
value-player decisions with 2–11 options: confirm yes/no, remove / place influence, realign target. In each one,
the main server's top-2 gap is 0 (an exact tie of 2–8 options) or 5.96e-8 (one ulp at P≈0.5–1). The same options
differ by 1.5e-8 to 1.2e-7 between the machines. That moves an option into or out of the tie set (within 1e-9),
and ties are broken with the agent's RNG. Once one choice differs, the rest of the game is a different game. Each
machine reproduces its own choices on replay.

**Knobs tried** (on the nodes only; the main server unchanged): `MKL_CBWR` = COMPATIBLE / SSE2 / SSE4_2 / AVX /
AVX2 (± STRICT), `MKL_ENABLE_INSTRUCTIONS` = SSE4_2 / AVX / AVX2, `ATEN_CPU_CAPABILITY` = avx2 / default, and their
combinations. torch already runs with 1 thread and OMP/MKL = 1.
* None gives bitwise equality across batch sizes. The best, `MKL_ENABLE_INSTRUCTIONS=SSE4_2` on eda01, makes
  single-row forwards identical to the main server, but batches of 3 or more rows still differ.
* On eda02 nothing makes even single rows identical.
* A float64 forward would need a code change and would alter the main server's results, so it was not tried.
* Defaults therefore carry no knob. `--env MKL_ENABLE_INSTRUCTIONS=SSE4_2` on eda01 reduces divergences
  (30/36 identical instead of 22/36) but does not remove them, and uses slower kernels.

**Consequences for planning** (applied in round 2).
1. Within one comparison, either run every configuration on the same machine, or split each configuration's seeds
   evenly over the machines. Never run one configuration entirely on one machine and another entirely on another.
2. Seed pairing across machines holds only for the 60–90 % of games that stay identical. Paired-difference
   statistics must pair games that ran on the same machine.
3. Remote rows are not bit-for-bit replicas of main-server rows. Do not merge them into `games_r1/` / `games_r2/`
   as if they were. Keep them in `remote_in/` and carry the host, which is in `node.json` and in the run.json
   argv/engine.

## Speed and parallelism (measured 2026-11-25, main server at load ~150 on 128 cores)

Same 10 games (b_N_s0 seeds 7000–7004, both sides). CPU = getrusage of the whole process tree divided by games.
Wall = mean of the rows' `seconds`.

| machine | engine | workers | CPU s / game | wall s / game |
|---|---|---|---|---|
| main server (fully loaded, nice 10, 4 workers) | fast | 4 | 27.8 | 90.0 |
| main server (same) | ref | 4 | 248.9 | 520.6 (records at nice 0, 120 workers: 287) |
| eda01 | fast | 10 | 8.5 | 7.6 |
| eda01 | ref | 10 | 89.7 | 88.8 |
| eda02 | fast | 10 | 11.7 | 10.4 |
| eda02 | ref | 10 | 110.8 | 109.6 |

The fast engine needs about 9–10× less CPU than the reference engine on every machine.

Throughput sweep (fast engine, 100 games of b_N_s0, nice 0):

| node | workers | CPU s / game | run games / h | steady games / h (workers × 3600 / wall) |
|---|---|---|---|---|
| eda01 | 10 / 14 / 16 / 20 | 9.4 / 12.1 / 13.5 / 15.5 | 3662 / 3867 / 4036 / **4176** | 3876 / 4209 / 4338 / **4541** |
| eda02 | 10 / 14 / 18 / 20 | 11.6 / 15.5 / 19.1 / 20.7 | 2948 / 3003 / 3130 / **3235** | 3150 / 3290 / 3447 / **3524** |

Throughput still rises up to 20 workers on both nodes; the gain from 16 to 20 workers is about 5 %. **Default:
20 workers on each node, nice 0.**

In fully loaded main-server cores (main-server CPU s per game / 3600 × node games per hour):

| node | fast (27.8 CPU s per game on the main server) | ref (248.9 CPU s per game; eda01 at 16, eda02 at 18 workers) |
|---|---|---|
| eda01 | 4541 × 27.8 / 3600 ≈ **35 cores** | 445 / h → ≈ 31 cores |
| eda02 | 3524 × 27.8 / 3600 ≈ **27 cores** | 363 / h → ≈ 25 cores |

These ratios come from the b_N_s0 workload only. Other configurations (value vs value, search) have other
absolute costs, and the ratio between machines should be similar but was not measured. The main server's per-game
CPU depends on its load.

## Caveats

* The nodes get code by `sync_node.sh`. After editing code or adding checkpoints, re-sync before launching.
  `SYNCED` on the node records the engine commits and a hash of the synced `*.py`.
* Nothing of this setup should live on a small shared (NFS) home directory; point `APPML_NODE_DIR` at a local
  disk. pip and micromamba caches are removed after setup.
