"""Builds the tables in results/lr_baseline/ from the local run outputs under runs/ (git-ignored).

    python results/lr_baseline/summarize_lr_baseline.py

Reads  runs/games/lr_Nm6k_wd1e-3_s0/{a,c}_*.jsonl   (per-game rows from pipeline/agent/run_games_r1.py)
       runs/offline_lr.csv                           (pipeline/train/eval_offline_r1.py)
       runs/data/positions/Nm_6k/*.games.jsonl       (pool generation log)
       runs/checkpoints/lr_Nm6k_wd1e-3_s0/report.json
Writes online_games.csv, online_summary.json, offline_metrics.csv, pool_Nm_6k_stats.json, training_report.json
"""
import csv, glob, json, random, shutil
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NAME = 'lr_Nm6k_wd1e-3_s0'
G = REPO / 'runs' / 'games' / NAME


def boot_ci(per_seed, n=2000, seed=0):
    seeds = list(per_seed)
    mean = lambda ss: sum(sum(per_seed[s]) for s in ss) / sum(len(per_seed[s]) for s in ss)
    rng = random.Random(seed)
    b = sorted(mean([rng.choice(seeds) for _ in seeds]) for _ in range(n))
    return mean(seeds), b[int(.025 * n)], b[int(.975 * n)]


summary, rows_out = {}, []
for cond, opp in (('a', 'safe_greedy_static'), ('c', 'greedy')):
    rows = [json.loads(l) for l in open(G / f'{cond}_{NAME}.jsonl') if l.strip()]
    ok = [r for r in rows if 'error' not in r and not r['aborted']]
    per_seed = {}
    for r in ok:
        per_seed.setdefault(r['seed'], []).append(r['score'])
    m, lo, hi = boot_ci(per_seed)
    side = {s: round(100 * sum(r['score'] for r in ok if r['side'] == s) / sum(1 for r in ok if r['side'] == s), 1)
            for s in ('USSR', 'USA')}
    summary[cond] = {
        'opponent': opp, 'rules': 'none', 'games': len(rows), 'valid_games': len(ok), 'aborted_or_error': len(rows) - len(ok),
        'score_pct': round(100 * m, 1), 'ci95_pct': [round(100 * lo, 1), round(100 * hi, 1)],
        'ci_method': 'bootstrap over game seeds (a seed = both sides), 2000 resamples',
        'score_by_side_pct': side,
        'wins': sum(r['winner'] == r['side'] for r in ok), 'draws': sum(r['draw'] for r in ok),
        'losses': sum(r['winner'] not in (r['side'], 'draw') for r in ok),
        'own_immediate_losses': sum(r['self_end'] for r in ok),
        'opponent_immediate_losses': sum(r['opp_self_end'] for r in ok),
        'mean_final_turn': round(sum(r['final_turn'] for r in ok) / len(ok), 2),
        'game_end_reasons': dict(Counter(r['win_reason'] for r in ok)),
    }
    for r in ok:
        rows_out.append({'condition': cond, 'opponent': opp, 'seed': r['seed'], 'model_side': r['side'], 'winner': r['winner'],
                         'score': r['score'], 'win_reason': r['win_reason'], 'final_turn': r['final_turn'], 'steps': r['steps'],
                         'model_lost_by_own_move': r['self_end'], 'opponent_lost_by_own_move': r['opp_self_end']})
json.dump(summary, open(OUT / 'online_summary.json', 'w'), indent=1)
with open(OUT / 'online_games.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

shutil.copy(REPO / 'runs' / 'offline_lr.csv', OUT / 'offline_metrics.csv')

pool = [json.loads(l) for f in sorted(glob.glob(str(REPO / 'runs/data/positions/Nm_6k/*.games.jsonl'))) for l in open(f)]
json.dump({'pool': 'Nm', 'seeds': [min(r['seed'] for r in pool), max(r['seed'] for r in pool)], 'games': len(pool),
           'aborted': sum(r['aborted'] for r in pool), 'positions_incl_terminal': sum(r.get('positions', 0) for r in pool),
           'mean_final_turn': round(sum(r['final_turn'] for r in pool) / len(pool), 2),
           'endings': dict(Counter(r['win_reason'] for r in pool)),
           'record_prob_per_decision': 0.04},
          open(OUT / 'pool_Nm_6k_stats.json', 'w'), indent=1)

rep = json.load(open(REPO / 'runs/checkpoints' / NAME / 'report.json'))
rep.pop('files', None); rep.pop('extra', None)
json.dump(rep, open(OUT / 'training_report.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
