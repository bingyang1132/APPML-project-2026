"""Settled-reading rescale, question 3: the metric-validity analysis on the new scale (pre-registered in
the settled-reading rescale section 0.4).

Builds three roots in the layout of analysis_metric/ and runs the UNCHANGED metric_validity/validity.py on each:
  A  new Elo  x settled-reading decision metrics   (main)
  B  new Elo  x original-reading decision metrics  (only the Elo changes)
  C  old Elo  x settled-reading decision metrics   (only the metrics change)
held-out metrics (heldout_metrics.json, heldout_games.npz) are the metric study's, symlinked (they do not depend on
the reading). New Elo = analyze_rescale.py --scale-only -> elo_boot_new.npz (model-level BT of the 41 scale
participants on the new games, game-seed bootstrap). Then compares with the old analysis (analysis_metric/validity.json)
and re-checks the three counterexamples against the facts of the NEW scale.

    python analysis/settled_rescale/validity_rescale.py --dm-settled <dir with decision_metrics.npz> \
        --elo-new <elo_boot_new.npz> --new-scale <rescale_scale_only.json> --out <data>/settled_rescale/validity
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
D = Path(os.environ.get('APPML_DATA', Path(__file__).resolve().parents[3] / 'runs' / 'data'))
AM = D / 'analysis_metric'
PA = os.environ.get('PA', sys.executable)  # interpreter for the analysis subprocesses
KEYM = [('A_Nm_logloss', 'log-loss @ 池 Nm'), ('A_Nm_auc', 'AUC @ 池 Nm'), ('A_Nm_brier', 'Brier @ 池 Nm'),
        ('A_Nm_ece', 'ECE @ 池 Nm'), ('A_S_logloss', 'log-loss @ 池 S'), ('A_M4_logloss', 'log-loss @ 四池等权（对照）'),
        ('A_M4_auc', 'AUC @ 四池等权（对照）'), ('A_M4_brier', 'Brier @ 四池等权'), ('A_M4_ece', 'ECE @ 四池等权'),
        ('A_own_logloss', 'log-loss @ 自己的训练池'), ('B_seat', '两座位互补性偏差'), ('B_gll', '对局局面 log-loss'),
        ('B_stab', '选择稳定率（确认性）'), ('C_R1_agree', '同选率 @ 强模型集成（确认性）'),
        ('C_R1_loss', '每步损失 @ 强模型集成（确认性）'), ('C_R2_loss', '每步损失 @ 强模型集成，留一配置'),
        ('C_R1_kt', '候选排序 Kendall @ 强模型集成'), ('C_R3_loss', '每步损失 @ 独立参照 A（确认性）'),
        ('C_R4_loss', '每步损失 @ 独立参照 B'), ('C_R5_loss', '每步损失 @ 群体参照'), ('D_logn', '对照：训练局面数（对数）')]
LEVELS = ['all', 'noS', 'cfg', 'within']
PRIMARY = ['C_R1_loss', 'C_R3_loss', 'C_R1_agree', 'B_stab']
BASE = ['A_M4_logloss', 'A_M4_auc']
SCALE = ['cs_Smatch', 'r2_Nmatch', 'cs_V1fonly', 'r2_V2only', 'r1_S', 'r1_N', 'r2_Nplus', 'r2_V2mixf']
CODE = {'Sm': 'cs_Smatch', 'Nmt': 'r2_Nmatch', 'Vf': 'cs_V1fonly', 'V1o': 'r2_V2only', 'S': 'r1_S', 'N': 'r1_N',
        'Np': 'r2_Nplus', 'Vx': 'r2_V2mixf'}
# counterexample pairs (stronger by the OLD scale first) and the analyze_rescale diff key giving the new fact
CHECKS = {'i': [('r2_Nplus', 'r2_V2mixf', 'D4', -1)], 'ii': [('r1_N', 'r1_S', 'D3', +1)],
          'iii': [('r2_Nmatch', 'cs_V1fonly', 'D2', -1), ('cs_V1fonly', 'cs_Smatch', 'D1+D2', +1),
                  ('r2_Nmatch', 'cs_Smatch', 'D1', +1)]}


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src, dst)


def build(root, dm, elo):
    root.mkdir(parents=True, exist_ok=True)
    for f in ('heldout_metrics.json', 'heldout_games.npz'):
        link(AM / f, root / f)
    link(Path(dm) / 'decision_metrics.npz', root / 'decision_metrics.npz')
    link(Path(elo), root / 'elo_boot.npz')


def fmt(c):
    return f"{c['sp']:+.2f} [{c['sp_lo']:+.2f}, {c['sp_hi']:+.2f}]" if c['sp'] is not None else '—'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dm-settled', required=True)
    ap.add_argument('--elo-new', required=True)
    ap.add_argument('--new-scale', required=True, help='analyze_rescale --scale-only json (new facts)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--skip-run', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    roots = {'A': (a.dm_settled, a.elo_new), 'B': (str(AM), a.elo_new), 'C': (a.dm_settled, str(AM / 'elo_boot.npz'))}
    for k, (dm, elo) in roots.items():
        r = out / f'root_{k}'
        build(r, dm, elo)
        if not a.skip_run:
            print('validity.py on', r, flush=True)
            subprocess.run([PA, str(EXP / 'analysis/metric_validity/validity.py'), '--root', str(r), '--boot', str(a.boot)],
                           check=True)
    V = {k: json.load(open(out / f'root_{k}' / 'validity.json')) for k in roots}
    V['old'] = json.load(open(AM / 'validity.json'))
    NS = json.load(open(a.new_scale))
    res = {'corr': {}, 'confirmatory': {}, 'counterexamples': {}, 'pairwise_same_cfg': {}}
    for mid, lab in KEYM:
        res['corr'][mid] = {'label': lab, **{k: {lv: V[k]['corr'][mid][lv] for lv in LEVELS} for k in ('old', 'A', 'B', 'C')}}
        res['pairwise_same_cfg'][mid] = {k: V[k]['pairwise']['metric'][mid]['same_cfg'] for k in ('old', 'A', 'B', 'C')}
    for p_ in PRIMARY:
        for b_ in BASE:
            key = f'{p_}|{b_}|noS'
            res['confirmatory'][key] = {k: V[k]['diffs'][key] for k in ('old', 'A', 'B', 'C')}
    res['ceiling'] = {k: {lv: V[k]['ceiling'][lv]['spearman_ceiling'] for lv in LEVELS} for k in ('old', 'A')}
    # counterexamples against the facts of the new scale
    ci = {c: n for n, c in enumerate(SCALE)}
    facts = {}
    for name, prs in CHECKS.items():
        for s, w, dk, sgn_old in prs:
            d = NS['diffs'][dk]
            # diff key is x - y; orientation: is s stronger than w on the new scale (point) and significantly?
            x, y = CODE[d['x']], CODE[d['y']]
            pt = d['new'] if (x, y) == (s, w) else -d['new']
            lo, hi = (d['new_lo'], d['new_hi']) if (x, y) == (s, w) else (-d['new_hi'], -d['new_lo'])
            facts[(s, w)] = {'new_point': pt, 'new_lo': lo, 'new_hi': hi,
                             'fact': 's>w' if lo > 0 else ('s<w' if hi < 0 else 'unresolved')}
    for k in ('old', 'A', 'B', 'C'):
        cm = V[k]['config_means']
        res['counterexamples'][k] = {}
        for mid, lab in KEYM:
            if mid not in cm:
                continue
            row = {}
            for name, prs in CHECKS.items():
                okn, n = 0, 0
                for s, w, dk, _ in prs:
                    f_ = facts[(s, w)]['fact'] if k != 'old' and k != 'C' else 's>w'
                    if f_ == 'unresolved':
                        continue
                    metric_says = cm[mid][ci[s]] > cm[mid][ci[w]]
                    okn += int(metric_says == (f_ == 's>w')); n += 1
                row[name] = [okn, n]
            res['counterexamples'][k][mid] = row
    res['facts_new'] = {f'{s}>{w}': v for (s, w), v in facts.items()}
    json.dump(res, open(out / 'validity_rescale.json', 'w'), indent=1, default=float)
    # ---- markdown
    L = ['# 指标效度：旧刻度对新刻度（validity_rescale.py 自动生成）', '',
         'A = 新 Elo × 结算后读数的决策层指标（主）；B = 新 Elo × 原读数的决策层指标；C = 旧 Elo × 结算后读数的决策层指标；'
         '旧 = 指标分析原结果（旧 Elo × 原读数）。数值 = 与 Elo 的 Spearman（已按预期方向取号）[95%]。', '']
    for lv, lvn in (('all', '全部 40'), ('noS', '去 S 系 30'), ('cfg', '配置之间 8'), ('within', '配置之内 40')):
        L += [f'## {lvn}', '', '| 指标 | 旧 | A（主） | B | C |', '|---|---|---|---|---|']
        for mid, lab in KEYM:
            c = res['corr'][mid]
            L.append(f"| {lab} | {fmt(c['old'][lv])} | {fmt(c['A'][lv])} | {fmt(c['B'][lv])} | {fmt(c['C'][lv])} |")
        L.append('')
    L += ['## Elo 噪声上限（Spearman）', '', '| 层次 | 旧 | 新 |', '|---|---|---|']
    for lv in LEVELS:
        L.append(f"| {lv} | {res['ceiling']['old'][lv]:.2f} | {res['ceiling']['A'][lv]:.2f} |")
    L += ['', '## 确认性判定（去 S 系 30 个模型，ρ(指标) − ρ(对照)，配对 bootstrap 95%）', '', '| 比较 | 旧 | A（主） | B | C |', '|---|---|---|---|---|']
    for key, v in res['confirmatory'].items():
        L.append(f"| {key.replace('|noS', '')} | " + ' | '.join(f"{v[k]['point']:+.2f} [{v[k]['lo']:+.2f}, {v[k]['hi']:+.2f}]" for k in ('old', 'A', 'B', 'C')) + ' |')
    L += ['', '## 反例（配置均值，判对数 / 可判数；新刻度上按新事实）', '',
          '新事实：' + '；'.join(f"{k}：{v['fact']}（{v['new_point']:+.0f}，{v['new_lo']:+.0f} .. {v['new_hi']:+.0f}）" for k, v in res['facts_new'].items()), '',
          '| 指标 | 旧 (i)/(ii)/(iii) | A | B | C |', '|---|---|---|---|---|']
    for mid, lab in KEYM:
        cells = []
        for k in ('old', 'A', 'B', 'C'):
            r_ = res['counterexamples'][k].get(mid)
            cells.append('—' if r_ is None else ' / '.join(f'{x}/{n}' for x, n in (r_['i'], r_['ii'], r_['iii'])))
        L.append(f"| {lab} | " + ' | '.join(cells) + ' |')
    L += ['', '## 同配置成对判对比例（80 对）', '', '| 指标 | 旧 | A | B | C |', '|---|---|---|---|---|']
    for mid, lab in KEYM:
        v = res['pairwise_same_cfg'][mid]
        L.append(f"| {lab} | {v['old']:.2f} | {v['A']:.2f} | {v['B']:.2f} | {v['C']:.2f} |")
    (out / 'validity_rescale.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    main()
