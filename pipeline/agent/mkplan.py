"""Round-1 plan builder for agent/run_games_r1.py.

    python agent/mkplan.py <out.json> <group spec>...    spec = cond:cfg:tag (e.g. a:S:s0, e:N:init1, f:S_s0:N_s0)

Checkpoints are expected at $APPML_CKPT/r1_<cfg>_<tag> (default <repo>/checkpoints, which ships r1_N_s0 and
r1_S_s0; point APPML_CKPT at <repo>/runs/checkpoints for models you trained). GAMES = seeds per group (default 200;
each seed is played from both sides). Conditions: a = rules none vs safe_greedy_static, b = rules safe vs
safe_greedy_static, c = rules none vs greedy, d / e = as a (V_Na / variance-decomposition models), f = V vs V.
"""
import json, os, sys
from pathlib import Path
CK = os.environ.get('APPML_CKPT', str(Path(__file__).resolve().parents[2] / 'checkpoints'))
COND = {'a': ('none', 'safe_greedy_static'), 'b': ('safe', 'safe_greedy_static'), 'c': ('none', 'greedy'),
        'd': ('none', 'safe_greedy_static'), 'e': ('none', 'safe_greedy_static')}
GAMES = int(__import__('os').environ.get('GAMES', 200))
plan = []
for spec in sys.argv[2:]:
    c, cfg, tag = spec.split(':')
    if c == 'f':  # f:S_s0:N_s0 -> V_S s0 (rules none) vs V_N s0 (rules none)
        plan.append({'name': f'f_{cfg}_vs_{tag}', 'value': f'{CK}/r1_{cfg}', 'rules': 'none',
                     'opponent': f'value:{CK}/r1_{tag}', 'opponent_rules': 'none', 'games': GAMES, 'seed': 7000})
        continue
    rules, opp = COND[c]
    plan.append({'name': f'{c}_{cfg}_{tag}', 'value': f'{CK}/r1_{cfg}_{tag}', 'rules': rules, 'opponent': opp,
                 'games': GAMES, 'seed': 7000})
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
json.dump(plan, open(sys.argv[1], 'w'), indent=1)
print(len(plan), 'groups')
