"""Round-2 game plans for agent/run_games_r1.py (same runner and fair settings as round 1).

Group names (games_r2/<name>.jsonl):
  h_<cfg>_s<s>   head-to-head: r2 model, --rules safe  vs  value:r1_N_s0, --rules safe   (cfg V2only / V2mix / Nmatch)
  h_N_s<s>       same-generation baseline: r1_N_s<s> (s = 1..4), --rules safe  vs  r1_N_s0, --rules safe
  a_<cfg>_s<s>   --rules none vs safe_greedy_static (round-1 condition a)
  b_<cfg>_s<s>   --rules safe vs safe_greedy_static (round-1 condition b)
Seeds 7000.. (paired with round 1), both sides per seed; --games = number of seeds.
Checkpoints are expected at $APPML_CKPT/<prefix><cfg>_s<s> (default <repo>/checkpoints; point APPML_CKPT at
<repo>/runs/checkpoints for models you trained); the head-to-head reference r1_N_s0 is $APPML_REF (default
<repo>/checkpoints/r1_N_s0, shipped).

    python agent/mkplan_r2.py --kind h --cfgs V2only V2mix Nmatch --games 200 [--prefix r2_] --out plan.json
"""
import argparse, json, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CK = os.environ.get('APPML_CKPT', str(REPO / 'checkpoints'))
REF = os.environ.get('APPML_REF', str(REPO / 'checkpoints' / 'r1_N_s0'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['h', 'a', 'b'])
    ap.add_argument('--cfgs', nargs='+', required=True, help='V2only V2mix Nmatch Snosui Nearly, or N (= r1_N baseline)')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--games', type=int, default=200)
    ap.add_argument('--seed', type=int, default=7000)
    ap.add_argument('--prefix', default='r2_', help='checkpoint prefix of r2 models (r2_ or r2_<tag>_)')
    ap.add_argument('--group-tag', default='', help='appended to group names (partial-pool models)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    plan = []
    for cfg in a.cfgs:
        for s in a.seeds:
            if cfg == 'N':
                if a.kind == 'h' and s == 0:
                    continue
                value = f'{CK}/r1_N_s{s}'
            else:
                value = f'{CK}/{a.prefix}{cfg}_s{s}'
            g = {'name': f'{a.kind}_{cfg}{a.group_tag}_s{s}', 'value': value, 'games': a.games, 'seed': a.seed}
            if a.kind == 'h':
                g.update(rules='safe', opponent='value:' + REF, opponent_rules='safe')
            else:
                g.update(rules='none' if a.kind == 'a' else 'safe', opponent='safe_greedy_static')
            plan.append(g)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(plan, open(a.out, 'w'), indent=1)
    print(len(plan), 'groups ->', a.out)


if __name__ == '__main__':
    main()
