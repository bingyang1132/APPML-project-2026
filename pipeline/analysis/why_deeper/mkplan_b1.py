"""Question B(1) games: training-length variants vs pool Nm full (5 seeds), the final-scale capacity cells exactly
(mkplan_final: capacity vs N, m = 50, seeds block(j) .. block(j)+49, both sides; final player both sides, trap soft,
settled; the variant is the player, salt 'a'; opponent salt 'a/opp'). Run with agent/run_games_defcon_cap.py."""
import os
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'agent'))
import mkplan_cs as P
CK0 = os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints'))
CK1 = os.environ.get('APPML_CKPT_WHY', os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[3] / 'checkpoints')))
NEW = {'E512a': f'{CK0}/cap_mlp512x2_e1_s0', 'E512b': f'{CK1}/m512e1_s1', 'E512c': f'{CK1}/m512e1_s2',
       'E128x6': f'{CK0}/cap_mlp128x2_e6_s0', 'E2048': f'{CK0}/cap_mlp2048x2_e1d05_s0'}
plan = []
for j in range(5):            # opponent-major so a partial run is balanced over models
    for name, path in NEW.items():
        lo = P.block(j)
        plan.append({'name': f'w_{name}__N{j}', 'value': path, 'k': 4, 'seeds': list(range(lo, lo + 50)),
                     'rules': 'safe', 'settled': True, 'trap': 'soft', 'opponent': 'value:' + P.ck('N', j),
                     'opponent_rules': 'safe', 'opponent_k': 4, 'opponent_settled': True, 'opponent_trap': 'soft'})
out = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data')) / 'why_deeper' / 'b1_games'; out.mkdir(parents=True, exist_ok=True)
json.dump(plan, open(out / 'plan.json', 'w'), indent=1)
print(len(plan), 'groups', sum(2 * len(g['seeds']) for g in plan), 'games', P.block(0), P.ck('N', 0))
