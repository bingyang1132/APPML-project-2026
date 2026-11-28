"""Numbers of the search-opponent write-up (history/results/round2/): every group, seed-range filtered, a/b halves merged.

    python search/final_report.py [--json <out.json>]      # from <repo>/pipeline; game files under $APPML_DATA/search

Uses analyze_search.summarize (Wilson, seed-clustered bootstrap) and paired.paired (seed-clustered paired
differences). Groups and seed ranges are fixed below. Cost: player think time and wall time per game, split by the
engine that played the row (`engine` field; rows without it were played on dd93090 before the switch).
"""
from __future__ import annotations

import argparse, json, os, statistics
from collections import Counter
from pathlib import Path

import analyze_search as an
import paired as pr

D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[2] / 'runs' / 'data'))
S = D / 'search'
GROUPS = {   # label: ([files], seed lo, seed hi)
    'A vs vsafe (sweep)': ([S / 'sweep/A_n6m4k4_play.jsonl'], 7000, 7049),
    'A2 vs vsafe (sweep)': ([S / 'sweep/A2_n6m4k4_play_alpha05.jsonl'], 7000, 7049),
    'L vs vsafe (sweep)': ([S / 'sweep/L_lin_n6m4k4_own.jsonl'], 7000, 7049),
    'C vs vsafe (sweep)': ([S / 'sweep/C_n6m4k4_d3.jsonl'], 7000, 7049),
    'B vs vsafe (sweep)': ([S / 'sweep/B_n6m4k4_play_use.jsonl'], 7000, 7049),
    'D vs vsafe (sweep)': ([S / 'sweep/D_policyopp_n6m4k4_play.jsonl'], 7000, 7049),
    'A2 vs vsafe (final)': ([S / 'final/F_A2_vs_vsafe_s9000a.jsonl', S / 'final/F_A2_vs_vsafe_s9000b.jsonl'], 9000, 9199),
    'L vs vsafe (final)': ([S / 'final/F_L_vs_vsafe_s9000.jsonl'], 9000, 9199),
    'A2 vs sg': ([S / 'final/F_A2_vs_sg_s7000a.jsonl', S / 'final/F_A2_vs_sg_s7000b.jsonl'], 7000, 7199),
    'L vs sg': ([S / 'final/L_lin_n6m4k4_own_vs_sg.jsonl'], 7000, 7099),
    'A vs sg (partial)': ([S / 'final/A_n6m4k4_play_vs_sg.jsonl'], 7000, 7199),
    'vsafe vs sg (round 1 b_N_s0)': ([D / 'games_r1/b_N_s0.jsonl'], 7000, 7199),
}
PAIRS = [('D vs vsafe (sweep)', 'A vs vsafe (sweep)'), ('C vs vsafe (sweep)', 'A vs vsafe (sweep)'),
         ('C vs vsafe (sweep)', 'A2 vs vsafe (sweep)'), ('A vs vsafe (sweep)', 'A2 vs vsafe (sweep)'),
         ('A vs vsafe (sweep)', 'L vs vsafe (sweep)'), ('B vs vsafe (sweep)', 'A vs vsafe (sweep)'),
         ('D vs vsafe (sweep)', 'A2 vs vsafe (sweep)'), ('A2 vs vsafe (final)', 'L vs vsafe (final)'),
         ('A2 vs sg', 'vsafe vs sg (round 1 b_N_s0)'), ('L vs sg', 'vsafe vs sg (round 1 b_N_s0)'),
         ('A2 vs sg', 'L vs sg'), ('A vs sg (partial)', 'vsafe vs sg (round 1 b_N_s0)')]


def rows(label):
    files, lo, hi = GROUPS[label]
    out, seen = [], set()
    for f in files:
        if not f.exists():
            continue
        for r in (json.loads(l) for l in open(f) if l.strip()):
            if 'error' in r or not lo <= r['seed'] <= hi or (r['seed'], r['side']) in seen:
                continue
            seen.add((r['seed'], r['side'])); out.append(r)
    return out


def cost(rs):
    out = {}
    for eng in ('dd93090', '544e59a'):
        x = [r for r in rs if r.get('engine', 'dd93090') == eng]
        if x and 'p_seconds' in x[0]:
            sd = sum(r.get('p_search_dec', 0) for r in x)
            out[eng] = {'n': len(x), 'wall_mean': statistics.fmean(r['seconds'] for r in x),
                        'wall_median': statistics.median(r['seconds'] for r in x),
                        'p_mean': statistics.fmean(r['p_seconds'] for r in x),
                        'o_mean': statistics.fmean(r['o_seconds'] for r in x),
                        'steps_mean': statistics.fmean(r['steps'] for r in x),
                        'search_dec_per_game': sd / len(x),
                        's_per_search_dec': sum(r.get('p_search_s', 0) for r in x) / sd if sd else None,
                        'clones_per_search_dec': sum(r.get('p_clones', 0) for r in x) / sd if sd else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=str(S / 'final/report.json'))
    a = ap.parse_args()
    res = {'groups': {}, 'pairs': {}}
    R = {k: rows(k) for k in GROUPS}
    for k, rs in R.items():
        s = an.summarize(rs)
        if s.get('n'):
            s['cost'] = cost(rs)
            s['self_end_reasons'] = dict(Counter(r['win_reason'] for r in rs if r.get('self_end')))
            s['opp_self_end_reasons'] = dict(Counter(r['win_reason'] for r in rs if r.get('opp_self_end')))
            s['seed_range'] = (min(r['seed'] for r in rs), max(r['seed'] for r in rs))
        res['groups'][k] = s
        print(an.fmt(k, s) if s.get('n') else f'{k}: no games')
        if s.get('n'):
            print(f"{'':<34} p(score<=.5) {s['p_score_le_half']:.4f}; self_end {s['self_end_reasons']} "
                  f"opp_self_end {s['opp_self_end_reasons']}; cost {json.dumps(s['cost'])}")
    for x, y in PAIRS:
        load = lambda rs: {(r['seed'], r['side']): r['score'] for r in rs if not r.get('aborted') and r.get('score') is not None}
        p = pr.paired(load(R[x]), load(R[y]))
        res['pairs'][f'{x} - {y}'] = p
        if p['games']:
            print(f"{x} - {y}: {p['games']} games / {p['seeds']} seeds, {p['mean_a']:.3f} vs {p['mean_b']:.3f}, "
                  f"diff {p['diff']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}], discordant "
                  f"{p['a_better_games']}:{p['b_better_games']} (sign p {p['sign_p']:.3f})")
    Path(a.json).write_text(json.dumps(res, indent=1, default=list))


if __name__ == '__main__':
    main()
