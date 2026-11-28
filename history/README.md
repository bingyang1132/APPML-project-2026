# History: earlier rounds of the project (not part of the story)

This folder keeps the project's earlier work as it was written at the time. Nothing in the main README or the
report draft cites it. It is kept so that the project's record is complete.

**Do not compare its numbers with the main README.** They were measured with earlier versions of the value player
(and, for the proposal and the October intro, an earlier engine), against different opponents and on different
strength scales. All numbers of the story come from `results/final/`.

| Path | What it is | Written |
|---|---|---|
| `docs/readme-2026-11-26.md` | the previous README: rounds 1 and 2 of the earlier research question (how the strength of the data-generating player carries over to the value player) | 2026-11-26 |
| `docs/mvp-guide.md` | the guide to rounds 1 and 2: game, player, opponents, data, seeds, leak test | 2026-11-26 |
| `docs/next-steps.md` | the work plan of that time | 2026-11-26 |
| `docs/project-intro.md` | the October project intro (pre-fix engine) | 2026-10 |
| `results/round1/` | round-1 tables: two training pools, 5 seeds each, three evaluation conditions | 2026-11-25 |
| `results/round2/` | round-2 tables: second-generation value networks, cross-play table | 2026-11-26 |
| `results/search_opponent/` | a two-ply search player we implemented ourselves (the same class of algorithm as the digital edition's computer opponent), used only as an evaluation opponent | 2026-11-26 |

Paths written inside these files as `results/round1/...`, `results/round2/...` or `results/search_opponent/...`
now live under `history/results/`. The code that produced them is still in `pipeline/` (the round-1 and round-2
scripts, `pipeline/search/`, `pipeline/remote/`). The leak test of the look-ahead
(`pipeline/tests/test_no_leak.py`) is described in `docs/mvp-guide.md` section 8.
