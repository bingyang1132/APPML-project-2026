"""Question B(1), post hoc follow-up (after reading the B1 games): two more 2048x2 1-epoch dropout-0.5 seeds, and the
pool-Nm twin (cap_mlp512x2_s0, standard 3-epoch recipe) as a same-runner control. Cells as mkplan_b1.py."""
import os
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'agent'))
import mkplan_cs as P
CK0 = os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints'))
CK1 = os.environ.get('APPML_CKPT_WHY', os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints')))
NEW = {'E2048b': f'{CK1}/m2048e1d05_s1', 'E2048c': f'{CK1}/m2048e1d05_s2', 'Twin512': f'{CK0}/cap_mlp512x2_s0'}
plan = []
for j in range(5):
    for name, path in NEW.items():
        lo = P.block(j)
        plan.append({'name': f'w_{name}__N{j}', 'value': path, 'k': 4, 'seeds': list(range(lo, lo + 50)),
                     'rules': 'safe', 'settled': True, 'trap': 'soft', 'opponent': 'value:' + P.ck('N', j),
                     'opponent_rules': 'safe', 'opponent_k': 4, 'opponent_settled': True, 'opponent_trap': 'soft'})
out = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'why_deeper' / 'b1_games'; json.dump(plan, open(out / 'plan_b.json', 'w'), indent=1)
print(len(plan), sum(2 * len(g['seeds']) for g in plan))
