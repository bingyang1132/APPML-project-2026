# Fast engine: about 11 times faster, same games

Written 2026-11-26. This is a method and validity note, not a result about the project's question. It explains
why round 2 could switch engines halfway and why that does not affect any number.

## Conclusion

- **What was slow.** The value player clones the game for every option it evaluates (about 22 clones per
  decision), and on the rules-fixed engine `dd93090` a clone replayed the whole game from the start. That replay
  was 84% of the value player's CPU time.
- **What changed.** Three engine commits make `Game.clone()` restart from a checkpoint (the latest start of a turn
  or action round) and replay only the last few steps, and speed up the observation and encoding code without
  changing its arithmetic. Nothing changes the order of random draws. The player code was not changed.
- **Speed.** Value-player games are **about 11 times faster** on CPU: 15 recorded games replayed on both engines in
  the same period took 4,331 s on the old engine and 398 s on the new one (10.9×; about 4× for 120-step games,
  about 15× for 600-step games).
- **Same results.** No difference caused by the engine was found anywhere (table below): 3,998 recorded games
  replayed, 2,000 SafeGreedy games on both engines, 2,800 regenerated data-generation games, a 300-game clone
  differential test and 300 games of observation digests. The ts-env test suite passes (822 passed, 4 skipped).
- **Status.** Merged into ts-env main on 2026-11-26 (`544e59a`); this repository's submodule
  `third_party/ts-env` is pinned to `544e59a`. The pipeline accepts any engine that contains the rules fix
  `dd93090`.

## What the three commits do

| Commit | Change | Why it gives the same results |
|---|---|---|
| `cf197d0` | `Game.clone()` resumes from replay checkpoints (a state copy at the start of every turn and action round) and replays only the tail; `replay_clone()` keeps the old definition | checkpoints are made only by replay, so they are replay results by construction; random-number state, history and configuration are carried over |
| `343c8d6` | observe / encode: one region status per region, shared immutable country views, cached map-only features | pure functions with identical arithmetic, checked by digests |
| `544e59a` | the board pass of `observe` and the reachability computation over precomputed tables | the same conditions in the same order, checked by digests and tests |

## Evidence of equivalence

| Check | Scope | Result |
|---|---|---|
| ts-env test suite | full suite (816 old tests + 6 new) | 822 passed, 4 skipped, 0 failed |
| Clone differential test (`tests/test_fast_clone.py` in ts-env) | 300 mixed-policy games; at every step the new clone against a full-replay clone on every state field (random state included), history, the pending decision, both observations, and 6 further steps | 300 / 300 pass |
| Observation digests, old vs new engine | 300 other games, 57,058 steps; a hash of the observation and of the encoded vector for both sides at every step | byte-identical |
| Replay of recorded games on the new engine | 3,998 games: round 1 (2,520, all conditions a to f), round 2 (1,334), search player (144) | every action history, result and per-decision value log identical. 6 old round-1 rows differ in two derived row fields written by an older runner (the same difference appears on the old engine); 144 search rows differ only by two log columns added later. None is an engine difference |
| SafeGreedy games on both engines | 1,000 SafeGreedy vs greedy, 1,000 SafeGreedy self-play (704,549 steps) | 2,000 / 2,000 identical at every step (observation, random state, action) |
| Data generation on both engines | pools S, Nm, the extra SafeGreedy pool and the light self-play pool: 2,800 games, 82,886 positions | position shards byte-identical |
| Negative control of the harness | 3 records with one action, one value or one VP field altered | 3 / 3 flagged |

Coverage: every decision type the engine asks, all 103 non-optional cards, every ending (including all 6 recorded
Cuban Missile Crisis games and all 51 recorded draws). Not covered: the 7 optional cards end to end (they were in
the clone differential test), handicap and strict-event settings (no pipeline uses them), and games aborted by a
step or time cap (none exist).

**In-run audits of round 2 and the search player** (games played on the fast engine, replayed on the old one, or
the reverse):

| Scope | Games | Identical step for step |
|---|---|---|
| Round 2, main server: head to head of two configurations, cross-play groups | 267 | 267 |
| Round 2, CPU nodes: old and new engine on the same node, 44 groups per node | 542 | 542 |
| Search player: 30 games from before the switch on the new engine, 64 from after it on the old one | 94 | 94 |

## What still must not be compared

Wall-clock times. Any timing (seconds per game, games per hour) belongs to one engine; the round-2 and search
pages give them separately.

## Files

`mass_equivalence_summary.md` (the per-category and coverage tables of the large replay check). The test harness
for this check lives with the lab's private experiment code and is not part of this repository; the clone
differential test is in ts-env (`tests/test_fast_clone.py`).
