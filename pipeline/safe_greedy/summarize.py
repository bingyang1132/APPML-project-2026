"""Summarise run_matches.py result files: win rates (Wilson 95%), endings, who caused each ending, self-inflicted
losses with seeds, military operations, card usage, timing.

    python summarize.py results/*.jsonl            # tables
    python summarize.py --detail results/x.jsonl   # plus every self-inflicted loss of a safe_greedy side
"""
from __future__ import annotations

import collections, json, math, sys


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(path, detail=False):
    rows = [json.loads(l) for l in open(path)]
    if not rows:
        return
    a, b = rows[0]["a"], rows[0]["b"]
    n = len(rows)
    print(f"\n=== {a} (A) vs {b} (B): {path}")
    for side in ("USSR", "USA", "both"):
        rs = rows if side == "both" else [r for r in rows if r["a_side"] == side]
        if not rs:
            continue
        w = sum(r["winner"] == "A" for r in rs); dr = sum(r["winner"] == "draw" for r in rs)
        lo, hi = wilson(w, len(rs))
        print(f"  A as {side:<4} n={len(rs):4d}  A wins {w:4d} ({w/len(rs):6.1%}, 95% CI {lo:.1%}-{hi:.1%})  draws {dr}"
              f"  mean end turn {sum(r['final_turn'] for r in rs)/len(rs):.2f}")
    ends = collections.Counter((r["winner"], r["reason"]) for r in rows)
    print("  endings (winner, reason):", dict(sorted(ends.items(), key=lambda x: -x[1])))
    cats = collections.Counter((r.get("end") or {}).get("category", "?") for r in rows)
    print("  ending categories:", dict(cats.most_common()))
    print(f"  aborted {sum(r['aborted'] for r in rows)}")
    for who, name in (("A", a), ("B", b)):
        lost = [r for r in rows if r["winner"] not in (who, "draw", None)]
        sl = [r for r in lost if (r.get("end") or {}).get("self_inflicted")]
        by = collections.Counter(r["end"]["category"] for r in sl)
        dl = [r for r in sl if r["end"].get("dilemma")]
        byd = collections.Counter(r["end"]["category"] for r in sl if not r["end"].get("dilemma"))
        print(f"  {who} ({name}) losses {len(lost)}, self-inflicted {len(sl)}: {dict(by.most_common())}; "
              f"of which dilemmas {len(dl)}, avoidable {len(sl)-len(dl)}: {dict(byd.most_common())}")
    # military operations
    for who in ("A", "B"):
        turns = [t for r in rows for t in r.get("milops", [])]
        if not turns:
            continue
        short = sum(t["short_" + who] > 0 for t in turns)
        pen = sum(t["penalty_" + who] for t in turns)
        by_req = collections.defaultdict(lambda: [0, 0, 0])
        for t in turns:
            x = by_req[t["required"]]
            x[0] += 1; x[1] += t["short_" + who] > 0; x[2] += t["penalty_" + who]
        print(f"  {who} military ops: short in {short}/{len(turns)} turn ends ({short/len(turns):.1%}), "
              f"VP conceded {pen} ({pen/len(turns):.2f}/turn, {pen/n:.2f}/game); by DEFCON "
              + ", ".join(f"{k}: {v[1]}/{v[0]} short, {v[2]/max(1,v[0]):.2f} VP" for k, v in sorted(by_req.items())))
    for who in ("A", "B"):
        u = collections.Counter()
        for r in rows:
            u.update((r.get("usage") or {}).get(who, {}))
        if u:
            print(f"  {who} usage per game: " + ", ".join(f"{k} {v/n:.2f}" for k, v in sorted(u.items())))
    ta = sum(r["t_A"] for r in rows); na = sum(r["n_A"] for r in rows)
    tb = sum(r["t_B"] for r in rows); nb = sum(r["n_B"] for r in rows)
    print(f"  time per decision: A {1000*ta/na:.3f} ms ({na} decisions), B {1000*tb/nb:.3f} ms ({nb}); "
          f"per game A {ta/n:.3f} s, B {tb/n:.3f} s")
    for who in ("A", "B"):
        st = collections.Counter()
        for r in rows:
            for k, v in (r.get("stats_" + who) or {}).items():
                st[k] += v
        if st:
            print(f"  {who} agent stats: {dict(st)}")
    for r in rows:
        e = r.get("end") or {}
        if not e.get("self_inflicted"):
            continue
        lname = a if e["loser"] == "A" else b
        if not (detail and lname.startswith("safe_greedy")) and not (detail == "all"):
            continue
        print(f"  -- {e['loser']} ({lname}) self-inflicted: seed {r['seed']} A={r['a_side']} {r['reason']} "
              f"[{e['category']}] turn {r['final_turn']} AR {r['final_ar']} card {e.get('playing_card')}"
              f" {'DILEMMA: ' + e['dilemma'] if e.get('dilemma') else 'AVOIDABLE'}")
        for t in r.get("trail", [])[-5:]:
            print("       ", t)
        for l in r.get("log", [])[-8:]:
            print("       ", l)


def main(argv):
    detail = False
    if argv and argv[0] in ("--detail", "--all"):
        detail = True if argv[0] == "--detail" else "all"
        argv = argv[1:]
    for p in argv:
        summarize(p, detail)


if __name__ == "__main__":
    main(sys.argv[1:])
