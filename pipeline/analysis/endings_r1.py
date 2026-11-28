"""Round-1 ending decomposition per (condition, recipe): mean over the models of that recipe, % of all games.

Reads the group files <games>/<cond>_<cfg>_<tag>.jsonl written by agent/run_games_r1.py (f groups, V vs V, are
skipped) and prints one markdown table: win, own immediate loss (DEFCON / Cuban Missile Crisis / held scoring card,
blamed on the model's side by the engine), other losses, draws, the opponent's immediate losses, wins by VP or
final scoring, and the mean final turn. e groups are split into the full-data V_N variants (init / order) and the
0.8-subset models (Nsub).

    python pipeline/analysis/endings_r1.py <games dir> [--min-n 400] > endings.md

Round 1 used --min-n 200 (history/results/round1/endings.md).
"""
import argparse, glob, json, statistics as st
from collections import defaultdict
from pathlib import Path

SELF = ('defcon', 'cuban_missile_crisis', 'held_scoring_card')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('games', help='directory with the <group>.jsonl files of run_games_r1.py')
    ap.add_argument('--min-n', type=int, default=400, help='only groups with at least this many finished games')
    args = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(glob.glob(f'{args.games}/*.jsonl')):
        name = Path(f).stem
        if f.endswith('.log.jsonl') or name == 'errors' or name.startswith('f_'):
            continue
        rs = [json.loads(l) for l in open(f) if l.strip()]
        rs = [r for r in rs if 'error' not in r and not r.get('aborted')]
        if len(rs) < args.min_n:
            continue
        c, cfg, tag = name.split('_', 2)
        rec = 'Nsub' if tag.startswith('sub') else ('N(init/order)' if c == 'e' else cfg)
        groups[(c, rec)].append(rs)
    print('| cond | recipe | models | win | own immediate loss (DEFCON / CMC / held card) | other loss | draw | opp immediate loss | win by VP / final scoring | mean end turn |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for (c, rec), L in sorted(groups.items()):
        agg = defaultdict(list)
        for rs in L:
            n = len(rs)
            own = [r for r in rs if r.get('loser') == r['side'] and r['win_reason'] in SELF]
            agg['win'].append(100 * sum(r['won'] for r in rs) / n)
            agg['own'].append(100 * len(own) / n)
            for k in SELF:
                agg[k].append(100 * sum(r['win_reason'] == k for r in own) / n)
            agg['other'].append(100 * sum((not r['won']) and (not r['draw']) and not (r.get('loser') == r['side'] and r['win_reason'] in SELF) for r in rs) / n)
            agg['draw'].append(100 * sum(r['draw'] for r in rs) / n)
            agg['opp'].append(100 * sum(r.get('loser') not in (None, r['side']) and r['win_reason'] in SELF for r in rs) / n)
            agg['vp'].append(100 * sum(r['won'] and r['win_reason'] in ('victory_points', 'final_scoring') for r in rs) / n)
            agg['turn'].append(st.fmean(r['final_turn'] for r in rs))
        m = {k: st.fmean(v) for k, v in agg.items()}
        print(f"| {c} | {rec} | {len(L)} | {m['win']:.1f} | {m['own']:.1f} ({m['defcon']:.1f} / {m['cuban_missile_crisis']:.1f} / {m['held_scoring_card']:.1f}) | "
              f"{m['other']:.1f} | {m['draw']:.1f} | {m['opp']:.1f} | {m['vp']:.1f} | {m['turn']:.1f} |")


if __name__ == '__main__':
    main()
