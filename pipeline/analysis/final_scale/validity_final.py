"""Final-player rescale, question 3: the metric-validity analysis on the final scale (the final-scale pre-registration
section 0.4).

Builds three roots in the layout of analysis_metric/ and runs the UNCHANGED metric_validity/validity.py on each:
  F  final Elo x final-player decision metrics     (main)
  G  final Elo x settled-reading decision metrics   (only the metric's reading differs from F)
  H  final Elo x original-reading decision metrics
held-out metrics are the metric study's (symlinked; they do not depend on the player). Final Elo = analyze_final.py
--scale-only -> elo_boot_final.npz. Side by side with the original analysis (analysis_metric/validity.json: old Elo x
original metrics) and the settled rescale's main root (settled_rescale/validity/root_A: settled Elo x settled
metrics). The three counterexamples are checked against the facts of each scale (old: as in the metric study;
settled: settled_rescale/analysis/rescale_scale_only.json; final: final_scale_only.json).

    python analysis/final_scale/validity_final.py --dm-final <dir with decision_metrics.npz> \
        --elo-final <elo_boot_final.npz> --final-scale <final_scale_only.json> --out <data>/final_scale/validity
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / 'analysis' / 'settled_rescale'))
import validity_rescale as VR  # noqa: E402

D = VR.D
AM = VR.AM
SR = D / 'settled_rescale'
PA = VR.PA
KEYM, LEVELS, PRIMARY, BASE, SCALE, CODE, CHECKS = VR.KEYM, VR.LEVELS, VR.PRIMARY, VR.BASE, VR.SCALE, VR.CODE, VR.CHECKS
COLS = ['old', 'S', 'F', 'G', 'H']
CNAME = {'old': '旧（旧 Elo × 原读数）', 'S': '结算后（结算后 Elo × 结算后读数）', 'F': '最终（主）', 'G': '最终 Elo × 结算后读数',
         'H': '最终 Elo × 原读数'}


def usable(c):
    return c['sp_lo'] is not None and c['sp_lo'] > 0


def facts_of(diffs, key_new='new'):
    out = {}
    for name, prs in CHECKS.items():
        for s, w, dk, _ in prs:
            d = diffs[dk]
            x, y = CODE[d['x']], CODE[d['y']]
            same = (x, y) == (s, w)
            pt = d[key_new] if same else -d[key_new]
            lo, hi = (d[f'{key_new}_lo'], d[f'{key_new}_hi']) if same else (-d[f'{key_new}_hi'], -d[f'{key_new}_lo'])
            out[(s, w)] = {'point': pt, 'lo': lo, 'hi': hi, 'fact': 's>w' if lo > 0 else ('s<w' if hi < 0 else 'unresolved')}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dm-final', required=True)
    ap.add_argument('--elo-final', required=True)
    ap.add_argument('--final-scale', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--skip-run', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    roots = {'F': (a.dm_final, a.elo_final), 'G': (str(SR / 'metric_settled'), a.elo_final), 'H': (str(AM), a.elo_final)}
    for k, (dm, elo) in roots.items():
        r = out / f'root_{k}'
        VR.build(r, dm, elo)
        if not a.skip_run:
            print('validity.py on', r, flush=True)
            subprocess.run([PA, str(EXP / 'analysis/metric_validity/validity.py'), '--root', str(r), '--boot', str(a.boot)],
                           check=True)
    V = {k: json.load(open(out / f'root_{k}' / 'validity.json')) for k in roots}
    V['old'] = json.load(open(AM / 'validity.json'))
    V['S'] = json.load(open(SR / 'validity/root_A/validity.json'))
    FS = json.load(open(a.final_scale))
    SS = json.load(open(SR / 'analysis/rescale_scale_only.json'))
    facts = {'F': facts_of(FS['diffs_compat']), 'S': facts_of(SS['diffs'])}
    facts['G'] = facts['H'] = facts['F']
    facts['old'] = {k: {'fact': 's>w'} for k in facts['F']}       # all significant in the original scale
    res = {'corr': {}, 'confirmatory': {}, 'counterexamples': {}, 'pairwise_same_cfg': {}, 'usable': {}}
    for mid, lab in KEYM:
        res['corr'][mid] = {'label': lab, **{k: {lv: V[k]['corr'][mid][lv] for lv in LEVELS} for k in COLS}}
        res['usable'][mid] = {lv: {k: usable(V[k]['corr'][mid][lv]) for k in COLS} for lv in LEVELS}
        res['pairwise_same_cfg'][mid] = {k: V[k]['pairwise']['metric'][mid]['same_cfg'] for k in COLS}
    for p_ in PRIMARY:
        for b_ in BASE:
            key = f'{p_}|{b_}|noS'
            res['confirmatory'][key] = {k: V[k]['diffs'][key] for k in COLS}
    # post-hoc (labelled so): decision-level representative vs the best traditional metric, every level
    res['posthoc_vs_best_traditional'] = {}
    for k in COLS:
        dd = V[k]['diffs']
        res['posthoc_vs_best_traditional'][k] = {kk: v for kk, v in dd.items() if kk.startswith('C_R1_loss|A_Nm_logloss|')}
    res['ceiling'] = {k: {lv: V[k]['ceiling'][lv]['spearman_ceiling'] for lv in LEVELS} for k in COLS}
    ci_ = {c: n for n, c in enumerate(SCALE)}
    for k in COLS:
        cm = V[k]['config_means']
        res['counterexamples'][k] = {}
        for mid, lab in KEYM:
            if mid not in cm:
                continue
            row = {}
            for name, prs in CHECKS.items():
                okn, n = 0, 0
                for s, w, dk, _ in prs:
                    f_ = facts[k][(s, w)]['fact']
                    if f_ == 'unresolved':
                        continue
                    metric_says = cm[mid][ci_[s]] > cm[mid][ci_[w]]
                    okn += int(metric_says == (f_ == 's>w')); n += 1
                row[name] = [okn, n]
            res['counterexamples'][k][mid] = row
    res['facts'] = {sc: {f'{s}>{w}': v for (s, w), v in facts[sc].items()} for sc in ('S', 'F')}
    json.dump(res, open(out / 'validity_final.json', 'w'), indent=1, default=float)
    # ---- markdown
    L = ['# 指标效度：三套刻度并排（validity_final.py 自动生成）', '',
         '列：' + '；'.join(f'{k} = {v}' for k, v in CNAME.items()) + '。数值 = 与 Elo 的 Spearman（已按预期方向取号）[95%]；* = 可用（下限 > 0）。', '']
    fm = lambda c: (VR.fmt(c) + ('*' if usable(c) else '')) if c['sp'] is not None else '—'  # noqa: E731
    for lv, lvn in (('all', '全部 40'), ('noS', '去 S 系 30'), ('cfg', '配置之间 8'), ('within', '配置之内 40')):
        L += [f'## {lvn}', '', '| 指标 | ' + ' | '.join(COLS) + ' |', '|---|' + '---|' * len(COLS)]
        for mid, lab in KEYM:
            c = res['corr'][mid]
            L.append(f"| {lab} | " + ' | '.join(fm(c[k][lv]) for k in COLS) + ' |')
        L.append('')
    L += ['## Elo 噪声上限（Spearman）', '', '| 层次 | ' + ' | '.join(COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for lv in LEVELS:
        L.append(f"| {lv} | " + ' | '.join(f"{res['ceiling'][k][lv]:.2f}" for k in COLS) + ' |')
    L += ['', '## 确认性判定（去 S 系 30 个模型，ρ(指标) − ρ(对照)，配对 bootstrap 95%；下限 > 0 = 明显更好）', '',
          '| 比较 | ' + ' | '.join(COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for key, v in res['confirmatory'].items():
        L.append(f"| {key.replace('|noS', '')} | " + ' | '.join(
            f"{v[k]['point']:+.2f} [{v[k]['lo']:+.2f}, {v[k]['hi']:+.2f}]{'*' if v[k]['lo'] > 0 else ''}" for k in COLS) + ' |')
    L += ['', '## 事后：每步损失 @ 强模型集成 − log-loss @ 池 Nm（各层次）', '', '| 层次 | ' + ' | '.join(COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for lv in LEVELS:
        cells = []
        for k in COLS:
            v = res['posthoc_vs_best_traditional'][k].get(f'C_R1_loss|A_Nm_logloss|{lv}')
            cells.append('—' if v is None else f"{v['point']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
        L.append(f"| {lv} | " + ' | '.join(cells) + ' |')
    L += ['', '## 反例（配置均值，判对数 / 可判数；按各自刻度的事实）', '',
          '最终刻度事实：' + '；'.join(f"{k}：{v['fact']}（{v['point']:+.0f}，{v['lo']:+.0f} .. {v['hi']:+.0f}）" for k, v in res['facts']['F'].items()), '',
          '结算后刻度事实：' + '；'.join(f"{k}：{v['fact']}（{v['point']:+.0f}，{v['lo']:+.0f} .. {v['hi']:+.0f}）" for k, v in res['facts']['S'].items()), '',
          '| 指标 | ' + ' | '.join(f'{k} (i)/(ii)/(iii)' for k in COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for mid, lab in KEYM:
        cells = []
        for k in COLS:
            r_ = res['counterexamples'][k].get(mid)
            cells.append('—' if r_ is None else ' / '.join(f'{x}/{n}' for x, n in (r_['i'], r_['ii'], r_['iii'])))
        L.append(f"| {lab} | " + ' | '.join(cells) + ' |')
    L += ['', '## 同配置成对判对比例（80 对）', '', '| 指标 | ' + ' | '.join(COLS) + ' |', '|---|' + '---|' * len(COLS)]
    for mid, lab in KEYM:
        v = res['pairwise_same_cfg'][mid]
        L.append(f"| {lab} | " + ' | '.join(f"{v[k]:.2f}" for k in COLS) + ' |')
    (out / 'validity_final.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:80]))


if __name__ == '__main__':
    main()
