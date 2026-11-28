"""Export the final-scale results as English tables (the files under results/final/ of this repository).

Reads the outputs of the final-scale analysis (`run_final_scale.sh`: `analysis/final.json`,
`validity/validity_final.json`, `validity/root_F/metric_table.csv`, `appendix/final_metrics/predictions.json`,
`appendix/pred_final.json`) and writes only the final-player numbers, with plain-English names instead of the lab's
recipe codes. It computes nothing new: every number is copied (and rounded) from those files.

    python pipeline/analysis/final_scale/export_tables.py --src $APPML_DATA/final_scale --out results/final
"""
import argparse
import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# recipe code -> (short name, long description, training positions)
RECIPES = {
    'Np': ('Strong full + strong 579k', 'full strong-heuristic pool plus 579k more strong-heuristic positions', '3.49M'),
    'N': ('Strong full', 'full strong-heuristic pool', '2.91M'),
    'Vx': ('Strong full + self-play 579k', 'full strong-heuristic pool plus 579k self-play positions (full look-ahead)', '3.49M'),
    'Nmt': ('Strong 579k', 'strong-heuristic games, cut to 579k positions', '0.58M'),
    'V1o': ('Self-play light 579k', 'value-network self-play, light look-ahead, 579k positions', '0.58M'),
    'Vf': ('Self-play full 579k', 'value-network self-play, full look-ahead, 579k positions', '0.58M'),
    'S': ('Weak full', 'full weak-heuristic pool', '1.65M'),
    'Sm': ('Weak 579k', 'weak-heuristic games, cut to 579k positions', '0.58M'),
}
ORDER = ['Np', 'N', 'Vx', 'Nmt', 'V1o', 'Vf', 'S', 'Sm']
# checkpoint name prefix used by the metric tables -> recipe code
MODEL_PREFIX = {'r2_Nplus': 'Np', 'r1_N': 'N', 'r2_V2mixf': 'Vx', 'r2_Nmatch': 'Nmt', 'r2_V2only': 'V1o',
                'cs_V1fonly': 'Vf', 'r1_S': 'S', 'cs_Smatch': 'Sm'}
CAP = {  # capacity code -> (name, seeds, code in predictions.json)
    'Cb': ('MLP 128x2 (3 epochs)', 5, 'cap_best'),
    'M64': ('MLP 64x2', 1, 'cap_mlp64x2'),
    'M32': ('MLP 32x2', 1, 'cap_mlp32x2'),
    'Rr': ('Residual MLP 1024x4', 3, 'cap_res1024x4'),
}
CAP_ORDER = ['Cb', 'M64', 'M32', 'Rr']
CAP_MODEL = {'Cb': 'Cb', 'M64': 'M64', 'M32': 'M32', 'Rr': 'Rr'}

METRICS = [  # code, kind, English name
    ('A_Nm_logloss', 'held-out', 'log-loss, strong-heuristic held-out set'),
    ('A_Nm_auc', 'held-out', 'AUC, strong-heuristic held-out set'),
    ('A_Nm_brier', 'held-out', 'Brier score, strong-heuristic held-out set'),
    ('A_Nm_ece', 'held-out', 'calibration error (ECE), strong-heuristic held-out set'),
    ('A_S_logloss', 'held-out', 'log-loss, weak-heuristic held-out set'),
    ('A_M4_logloss', 'held-out', 'log-loss, four held-out sets, equal weight (pre-registered control)'),
    ('A_M4_auc', 'held-out', 'AUC, four held-out sets, equal weight (pre-registered control)'),
    ('A_M4_brier', 'held-out', 'Brier score, four held-out sets, equal weight'),
    ('A_M4_ece', 'held-out', 'ECE, four held-out sets, equal weight'),
    ('A_own_logloss', 'held-out', "log-loss, held-out set of the network's own training pool"),
    ('B_seat', 'other', 'two-seat consistency (the two sides\' readings of one position should sum to 1)'),
    ('B_gll', 'other', 'log-loss of the final game result at the decision-point positions'),
    ('B_stab', 'other', 'choice stability across look-ahead samples (pre-registered, no reference)'),
    ('C_R1_agree', 'move choice', 'agreement with the reference choice, strong-network ensemble (pre-registered)'),
    ('C_R1_loss', 'move choice', 'per-move regret, strong-network ensemble reference (pre-registered, main)'),
    ('C_R2_loss', 'move choice', "per-move regret, strong ensemble without the network's own recipe"),
    ('C_R1_kt', 'move choice', 'candidate-order Kendall tau against the strong-network ensemble'),
    ('C_R3_loss', 'move choice', 'per-move regret, independent reference A (five MLP 128x2 networks; pre-registered)'),
    ('C_R4_loss', 'move choice', 'per-move regret, independent reference B (five networks of a recipe not on the scale)'),
    ('C_R5_loss', 'move choice', "per-move regret, population reference (all other recipes' networks)"),
    ('D_logn', 'control', 'control: log of the number of training positions'),
]
LAYERS = [('cfg', 'between recipes (8 recipe means)'), ('within', 'within recipes (40 networks, recipe means removed)'),
          ('all', 'all 40 networks'), ('noS', '30 networks, without the two weak-heuristic recipes')]
VERDICT = {'显著为正': 'positive', '显著为负': 'negative', '区间含 0': 'interval contains 0'}
RULEB = {'对': 'right', '错': 'wrong', '未判定': 'undecided'}


def f0(x):
    return f'{x:+.0f}'


def ci(pt, lo, hi, sign=True, nd=0):
    fmt = (lambda v: f'{v:+.{nd}f}') if sign else (lambda v: f'{v:.{nd}f}')
    return f'{fmt(pt)} [{fmt(lo)}, {fmt(hi)}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(os.environ.get('APPML_DATA', str(REPO / 'runs' / 'data')), 'final_scale'))
    ap.add_argument('--out', default=str(REPO / 'results' / 'final'))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fin = json.loads((src / 'analysis/final.json').read_text())
    val = json.loads((src / 'validity/validity_final.json').read_text())
    pred = json.loads((src / 'appendix/final_metrics/predictions.json').read_text())
    summary = {'source': 'final player, 67,500 games; numbers copied from the final-scale analysis outputs'}

    # ---------------- strength scale ----------------
    L = ['# Strength scale: Elo of the eight data recipes (final player)', '',
         'Generated by `pipeline/analysis/final_scale/export_tables.py` from the final-scale analysis. Elo: '
         'Bradley-Terry fit of all 67,500 games, the fixed heuristic player (SafeGreedy) = 0; a difference of 100 '
         'means the stronger side scores about 64%. Brackets: 95% two-level bootstrap interval (2,000 replicates; '
         'training seeds resampled inside each recipe, game seeds resampled across all games).', '',
         f"Games: {fin['n']['F']:,}; errors or aborted games: {len(fin['final_problems'])}; engine commit(s): "
         f"{', '.join(fin['engines_final'])}; CPU time {fin['cpu_total_hours_final']:.0f} core-hours; CPU seconds per "
         f"game: value network against value network {fin['cpu_per_game_final']['key']:.0f}, against SafeGreedy "
         f"{fin['cpu_per_game_final']['sg']:.0f}.", '',
         '## Recipe level', '',
         '| Recipe | Training data | Positions | Elo [95%] | Elo of seeds s0-s4 | sd over seeds | game-noise sd per network |',
         '|---|---|---|---|---|---|---|']
    summary['recipe_elo'] = {}
    for c in ORDER:
        e = fin['config_elo'][c]['F']; s = fin['seeds'][c]['F']
        name, desc, n = RECIPES[c]
        L.append(f"| {name} | {desc} | {n} | {e['pt']:.0f} [{e['lo']:.0f}, {e['hi']:.0f}] | "
                 f"{' / '.join(f'{x:.0f}' for x in s['elo'])} | {s['sd']:.0f} | {s['noise_sd']:.0f} |")
        summary['recipe_elo'][name] = {'elo': round(e['pt']), 'lo': round(e['lo']), 'hi': round(e['hi']),
                                       'seed_sd': round(s['sd']), 'seeds': [round(x) for x in s['elo']]}
    sds = [fin['seeds'][c]['F']['sd'] for c in ORDER]
    summary['seed_sd_range'] = [round(min(sds)), round(max(sds))]
    g = fin['gof_final']
    L += ['', f"Goodness of fit: recipe-level G2 = {g['G2']:.1f} on {g['df']} df (binomial variance, p = {g['p']:.3f}); "
          f"Pearson X2 with the two-level bootstrap variance = {g['X2_boot']:.1f} (p = {g['p_X2_boot']:.2f}, the "
          f"pre-registered test); network-level G2 = {g['model_G2']:.0f} on {g['model_df']} df (p = {g['model_p']:.2f}).",
          '', '## Pre-registered differences between recipes', '',
          '| Comparison | Elo difference [95%] | Verdict |', '|---|---|---|']
    labels = {'D1': ('Strong 579k', 'Weak 579k'), 'D2': ('Self-play full 579k', 'Strong 579k'),
              'D3': ('Strong full', 'Weak full'), 'D4': ('Strong full + self-play 579k', 'Strong full + strong 579k'),
              'V1o-Nmt': ('Self-play light 579k', 'Strong 579k'), 'Vf-V1o': ('Self-play full 579k', 'Self-play light 579k'),
              'D1+D2': ('Self-play full 579k', 'Weak 579k'), 'Np-N': ('Strong full + strong 579k', 'Strong full'),
              'Vx-N': ('Strong full + self-play 579k', 'Strong full')}
    for k, (x, y) in labels.items():
        dd = fin['diffs'][k]['F']
        L.append(f"| {x} minus {y} | {ci(dd['pt'], dd['lo'], dd['hi'])} | {VERDICT.get(dd['verdict'], dd['verdict'])} |")
    L += ['', '## Score matrix (observed score of the first-named side, Bradley-Terry prediction, games)', '',
          '| Pair | Observed | Predicted | Games |', '|---|---|---|---|']
    nm = dict(RECIPES); nm['SG'] = ('SafeGreedy',)
    for k, (o, p, n) in fin['matrix_final'].items():
        x, y = k.split('|')
        L.append(f'| {nm[x][0]} vs {nm[y][0]} | {100 * o:.1f}% | {100 * p:.1f}% | {n:,} |')
    (out / 'strength_scale.md').write_text('\n'.join(L) + '\n')

    with open(out / 'network_elo.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['network', 'recipe', 'seed', 'elo', 'elo_lo', 'elo_hi', 'note'])
        for c in ORDER:
            for i in range(5):
                m = fin['model_elo_scale'][f'{c}{i}']
                w.writerow([f'{c}{i}', RECIPES[c][0], i, f"{m['F']:.1f}", f"{m['F_lo']:.1f}", f"{m['F_hi']:.1f}",
                            'network-level fit of the 54,500 games among the eight recipes and SafeGreedy; '
                            'interval = game-seed bootstrap only'])
        for c in CAP_ORDER:
            for i in range(CAP[c][1]):
                m = fin['capacity']['models'][f'{c}{i}']
                w.writerow([f'{c}{i}', CAP[c][0], i, f"{m['F']:.1f}", f"{m['F_lo']:.1f}", f"{m['F_hi']:.1f}",
                            'network-level fit of all 67,500 games; interval = game-seed bootstrap only'])

    # ---------------- metric validity ----------------
    L = ['# Metric validity: rank correlation of each cheap metric with Elo (final player)', '',
         'Generated by `pipeline/analysis/final_scale/export_tables.py` from `validity_final.json` (column F: final '
         'Elo, move-choice metrics computed with the final player\'s procedure). Each value is the Spearman rank '
         'correlation between the metric (signed so that + means "the metric points the right way") and Elo; '
         'brackets: 95% bootstrap interval (1,000 joint replicates of Elo noise, metric noise and networks). '
         'A metric is *usable* at a level when the lower end is above 0. Levels: between recipes = the 8 recipe means; '
         'within recipes = the 40 networks after subtracting each recipe\'s mean from both metric and Elo.', '',
         '| Metric | Kind | ' + ' | '.join(l[1] for l in LAYERS) + ' | same-recipe pairs ordered right (of 80) |',
         '|---|---|' + '---|' * len(LAYERS) + '---|']
    summary['validity'] = {}
    for code, kind, name in METRICS:
        r = val['corr'][code]['F']
        cells = [ci(r[l]['sp'], r[l]['sp_lo'], r[l]['sp_hi'], nd=2) for l, _ in LAYERS]
        pw = val['pairwise_same_cfg'].get(code, {}).get('F')
        L.append(f"| {name} | {kind} | " + ' | '.join(cells) + f" | {'' if pw is None else f'{pw:.2f}'} |")
        summary['validity'][code] = {l: [round(r[l]['sp'], 2), round(r[l]['sp_lo'], 2), round(r[l]['sp_hi'], 2)]
                                     for l, _ in LAYERS}
    c = val['ceiling']['F']
    L.append('| *ceiling: Elo measurement noise* | | ' + ' | '.join(f"{c[l]:.2f}" for l, _ in LAYERS) + ' | |')
    summary['ceiling'] = {l: round(c[l], 2) for l, _ in LAYERS}
    L += ['', 'The ceiling is the median Spearman correlation between the true Elo and a noisy re-measurement of it '
          '(2,000 simulations): what a metric that tracked true strength perfectly would reach.', '',
          '## Pre-registered confirmatory test', '',
          'Difference in Spearman correlation, metric minus control, on the 30 networks without the two '
          'weak-heuristic recipes (paired bootstrap 95%). Pre-registered rule: "clearly better" when both lower ends '
          '(against the log-loss control and against the AUC control) are above 0.', '',
          '| Metric | minus four-set log-loss | minus four-set AUC | Verdict |', '|---|---|---|---|']
    cn = {'C_R1_loss': 'per-move regret, strong ensemble', 'C_R3_loss': 'per-move regret, independent reference A',
          'C_R1_agree': 'agreement, strong ensemble', 'B_stab': 'choice stability'}
    summary['confirmatory'] = {}
    for m in ['C_R1_loss', 'C_R3_loss', 'C_R1_agree', 'B_stab']:
        x = val['confirmatory'][f'{m}|A_M4_logloss|noS']['F']; y = val['confirmatory'][f'{m}|A_M4_auc|noS']['F']
        ok = x['lo'] > 0 and y['lo'] > 0
        L.append(f"| {cn[m]} | {ci(x['point'], x['lo'], x['hi'], nd=2)} | {ci(y['point'], y['lo'], y['hi'], nd=2)} | "
                 f"{'clearly better' if ok else 'not met'} |")
        summary['confirmatory'][m] = {'vs_logloss': [round(x['point'], 2), round(x['lo'], 2), round(x['hi'], 2)],
                                      'vs_auc': [round(y['point'], 2), round(y['lo'], 2), round(y['hi'], 2)]}
    L += ['', '## Post hoc: per-move regret minus the best held-out metric (log-loss, strong-heuristic set)', '',
          '| Level | Difference in Spearman [95%] |', '|---|---|']
    summary['posthoc'] = {}
    for l, lname in [('cfg', 'between recipes'), ('within', 'within recipes'), ('all', 'all 40'), ('noS', '30 without weak')]:
        x = val['posthoc_vs_best_traditional']['F'][f'C_R1_loss|A_Nm_logloss|{l}']
        L.append(f"| {lname} | {ci(x['point'], x['lo'], x['hi'], nd=2)} |")
        summary['posthoc'][l] = [round(x['point'], 2), round(x['lo'], 2), round(x['hi'], 2)]
    (out / 'metric_validity.md').write_text('\n'.join(L) + '\n')

    rows = list(csv.DictReader(open(src / 'validity/root_F/metric_table.csv', encoding='utf-8')))
    keep = ['elo', 'elo_lo', 'elo_hi'] + [m for m, _, _ in METRICS if m in rows[0]] + ['A_V1_logloss', 'A_V1f_logloss',
                                                                                      'A_S_auc', 'C_R3_agree']
    with open(out / 'network_metrics.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['network', 'recipe', 'seed'] + keep)
        for r in rows:
            pre, s = r['model'].rsplit('_s', 1)
            cc = MODEL_PREFIX[pre]
            w.writerow([f'{cc}{s}', RECIPES[cc][0], s] + [r[k] for k in keep])

    # ---------------- capacity models ----------------
    L = ['# Changing the network size: predictions written before the games were analysed, and measurements', '',
         'Generated by `pipeline/analysis/final_scale/export_tables.py`. Every network here was trained on the full '
         'strong-heuristic pool; only the size differs from the standard MLP 512x2. Predictions: each metric was '
         'converted to Elo by a least-squares line fitted on the 30 standard-size networks without the weak-heuristic '
         'recipes; predicted and measured values are differences to the standard-size networks of the same data '
         '(recipe "Strong full"). The predictions were frozen in a timestamped record, whose SHA-256 fingerprint was logged, before any game of '
         'these networks was analysed (`prereg/`). Measured: network-level Bradley-Terry on all 67,500 games, '
         'two-level 95% interval (single-seed networks: game noise only). Rule B (pre-registered): a prediction is '
         'right when the measured interval excludes 0 on the predicted side, wrong when it excludes 0 on the other '
         'side, undecided otherwise.', '',
         '| Network | Seeds | Predicted by log-loss [95% prediction interval] | Predicted by per-move regret [95% PI] | '
         'Measured [95%] | Rule B: log-loss / regret |', '|---|---|---|---|---|---|']
    summary['capacity'] = {}
    for c in CAP_ORDER:
        name, k, pc = CAP[c]
        pl = pred['metrics']['A_Nm_logloss']['configs'][pc]; pr = pred['metrics']['C_R1_loss']['configs'][pc]
        m = fin['capacity'][c]['F']
        L.append(f"| {name} | {k} | {ci(pl['delta_vs_N'], pl['delta_pi_lo'], pl['delta_pi_hi'])} | "
                 f"{ci(pr['delta_vs_N'], pr['delta_pi_lo'], pr['delta_pi_hi'])} | {ci(m['pt'], m['lo'], m['hi'])} | "
                 f"{RULEB[m['ruleB_logloss']]} / {RULEB[m['ruleB_dl_final']]} |")
        summary['capacity'][name] = {'pred_logloss': round(pl['delta_vs_N']), 'pred_regret': round(pr['delta_vs_N']),
                                     'measured': [round(m['pt']), round(m['lo']), round(m['hi'])]}
    t = fin['capacity']['trio']['F']
    L.append(f"| three smaller MLPs, equal weight | | | | {ci(t['pt'], t['lo'], t['hi'])} | |")
    summary['capacity']['three smaller, equal weight'] = {'measured': [round(t['pt']), round(t['lo']), round(t['hi'])]}
    L += ['', f"Elo of the standard-size networks of the same data in this fit: {fin['capacity']['Cb']['F']['N_elo']:.0f}. "
          'Other metrics\' predictions (same calibration):', '', '| Metric | ' + ' | '.join(CAP[c][0] for c in CAP_ORDER) + ' |',
          '|---|' + '---|' * len(CAP_ORDER)]
    for code, name in [('A_Nm_auc', 'AUC, strong-heuristic held-out set'), ('C_R1_agree', 'agreement, strong ensemble'),
                       ('C_R3_loss', 'per-move regret, independent reference A'),
                       ('C_R4_loss', 'per-move regret, independent reference B'),
                       ('C_R5_loss', 'per-move regret, population reference (post hoc reading)')]:
        cfgs = pred['metrics'].get(code, {}).get('configs', {})
        L.append(f'| {name} | ' + ' | '.join(f0(cfgs[CAP[c][2]]['delta_vs_N']) if CAP[c][2] in cfgs else '-'
                                             for c in CAP_ORDER) + ' |')
    L += ['', 'Independent reference A consists of the MLP 128x2 networks themselves, so it has no prediction for them.',
          '', '## Direct scores (final player)', '', '| Pair | Score of the first-named network | Games |', '|---|---|---|']
    nm2 = {c: CAP[c][0] for c in CAP}; nm2.update({k: v[0] for k, v in RECIPES.items()}); nm2['SG'] = 'SafeGreedy'
    for k, v in fin['capacity']['direct'].items():
        x, y = k.split('|')
        o, n = v['F']
        L.append(f'| {nm2[x]} vs {nm2[y]} | {100 * o:.1f}% | {n:,} |')
    (out / 'capacity.md').write_text('\n'.join(L) + '\n')

    (out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    print('wrote', ', '.join(sorted(p.name for p in out.iterdir())))


if __name__ == '__main__':
    main()
