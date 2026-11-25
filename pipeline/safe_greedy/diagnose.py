"""Opponent-quality diagnostics from run_matches.py rows (self-play, or one agent against another).

    python diagnose.py results/selfplay1000.jsonl [results/safe_greedy_vs_greedy.jsonl ...]

Prints: how games end (share of each category, by turn), side win rates, mean end turn, and per-side
frequencies of the behaviours we suspect are weak: realignment, headline choices, scoring results, space
race, military operations shortfalls, traps, Wargames, opponent events handed over, passes.
"""
from __future__ import annotations

import collections, json, sys

from summarize import wilson


def pct(k, n):
    return f"{k}/{n} ({100*k/max(1,n):.1f}%)"


def diagnose(path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    a, b = rows[0]["a"], rows[0]["b"]
    print(f"\n##### {path}: {a} (A) vs {b} (B), {n} games")
    side_w = collections.Counter()
    for r in rows:
        if r["winner"] in ("A", "B"):
            side_w[r["a_side"] if r["winner"] == "A" else ("USA" if r["a_side"] == "USSR" else "USSR")] += 1
    dr = sum(r["winner"] == "draw" for r in rows)
    for s in ("USSR", "USA"):
        lo, hi = wilson(side_w[s], n)
        print(f"  {s} wins {pct(side_w[s], n)} [95% {lo:.1%}-{hi:.1%}]")
    print(f"  draws {dr}; mean end turn {sum(r['final_turn'] for r in rows)/n:.2f}; "
          f"games reaching final scoring (turn 10 end) {pct(sum(r['reason'] in ('final_scoring','draw') or (r.get('end') or {}).get('category')=='europe_final' for r in rows), n)}")
    reasons = collections.Counter(r["reason"] for r in rows)
    print("  ending reasons: " + ", ".join(f"{k} {pct(v, n)}" for k, v in reasons.most_common()))
    cats = collections.Counter((r.get("end") or {}).get("category") for r in rows)
    print("  ending categories: " + ", ".join(f"{k} {pct(v, n)}" for k, v in cats.most_common()))
    by_turn = collections.defaultdict(collections.Counter)
    for r in rows:
        by_turn[r["final_turn"]][r["reason"]] += 1
    print("  endings by turn: " + "; ".join(f"T{t}: " + ",".join(f"{k[:8]} {v}" for k, v in c.most_common(3))
                                         for t, c in sorted(by_turn.items())))
    sl = [r for r in rows if (r.get("end") or {}).get("self_inflicted")]
    print(f"  self-inflicted endings: {pct(len(sl), n)}; dilemmas {sum(bool(r['end'].get('dilemma')) for r in sl)}: "
          + ", ".join(f"{k} {v}" for k, v in collections.Counter(
              (r['end']['category'], r['end'].get('dilemma', 'AVOIDABLE')[:40]) for r in sl).most_common()))
    wg = [r for r in rows if r["reason"] == "wargames"]
    if wg:
        print(f"  Wargames endings {pct(len(wg), n)}, mean turn {sum(r['final_turn'] for r in wg)/len(wg):.1f}, "
              f"mean |VP| at end {sum(abs(r['final_vp']) for r in wg)/len(wg):.1f}")
    for who in ("A", "B"):
        u = collections.Counter()
        for r in rows:
            u.update((r.get("usage") or {}).get(who, {}))
        ops = sum(u[k] for k in ("ops_influence", "ops_coup", "ops_realign"))
        plays = ops + u["event"] + u["space"] + u["scoring_played"]
        hl = u["headline"]
        print(f"  [{who}] per game: card plays {plays/n:.1f}; ops use influence {u['ops_influence']/max(1,ops):.0%} / coup "
              f"{u['ops_coup']/max(1,ops):.0%} / realign {u['ops_realign']/max(1,ops):.1%} (realign rolls {u['realign_roll']/n:.2f}); "
              f"events {u['event']/n:.1f}; opponent cards played for ops {u['opp_card_for_ops']/n:.1f}; space attempts "
              f"{u['space']/n:.2f} (success {u['space_success']/max(1,u['space']):.0%}); passes {u['pass']/n:.2f}")
        print(f"  [{who}] headlines: own event {u['headline_own']/max(1,hl):.0%}, neutral {u['headline_neutral']/max(1,hl):.0%}, "
              f"opponent event {u['headline_opp']/max(1,hl):.1%}, scoring {u['headline_scoring']/max(1,hl):.0%}; "
              f"scoring cards played {u['scoring_played']/n:.2f}/game, mean net VP per scoring card "
              f"{u['scoring_net_sum']/max(1,u['scoring_played']+u['headline_scoring']):+.2f}, "
              f"negative {u['scoring_neg']/max(1,u['scoring_played']+u['headline_scoring']):.0%}; "
              f"trap rounds {u['trap_round']/n:.2f}/game (escapes {u['trap_escape']/max(1,u['trap_round']):.0%} of trapped rounds)")
        turns = [t for r in rows for t in r.get("milops", [])]
        short = sum(t["short_" + who] > 0 for t in turns)
        pen = sum(t["penalty_" + who] for t in turns)
        d2 = sum(t["required"] == 2 for t in turns)
        print(f"  [{who}] military ops: short at {pct(short, len(turns))} turn ends, VP conceded {pen/max(1,len(turns)):.2f}/turn "
              f"({pen/n:.2f}/game); turn ends at DEFCON 2: {pct(d2, len(turns))}")
    for who in ("A", "B"):
        st = collections.Counter()
        for r in rows:
            for k, v in (r.get("stats_" + who) or {}).items():
                st[k] += v
        if st:
            print(f"  [{who}] agent stats per game: " + ", ".join(f"{k} {v/n:.2f}" for k, v in st.items()))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        diagnose(p)
