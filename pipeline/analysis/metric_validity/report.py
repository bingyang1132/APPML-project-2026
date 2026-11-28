"""Metric-validity study: tables (validity.md), figures (figs/*.png) and the capacity-model predictions
(cap_predictions.json) from validity.json / metric_table.csv.

    python analysis/metric_validity/report.py --root <data>/analysis_metric
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import validity as V  # noqa: E402

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
FAM = {'cs_Smatch': 0, 'r1_S': 0, 'cs_V1fonly': 1, 'r2_V2only': 1, 'r2_Nmatch': 2, 'r1_N': 2, 'r2_Nplus': 2,
       'r2_V2mixf': 2}
FAMC = ['#257de0', '#f47230', '#00b894']
FAMN = ['S-pool data', 'self-play only', 'Nm-based']
MARK = {'cs_Smatch': 'o', 'r1_S': 's', 'cs_V1fonly': 'o', 'r2_V2only': 's', 'r2_Nmatch': 'o', 'r1_N': 's',
        'r2_Nplus': '^', 'r2_V2mixf': 'D'}
EN = {'cs_Smatch': 'S matched', 'r2_Nmatch': 'Nm matched', 'cs_V1fonly': 'V1f only', 'r2_V2only': 'V1 only',
      'r1_S': 'S full', 'r1_N': 'Nm full', 'r2_Nplus': 'Nm + SG extra', 'r2_V2mixf': 'Nm + V1f'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})

CAPS = ['cap_best', 'cap_mlp128x2', 'cap_mlp512x2', 'cap_mlp2048x2', 'cap_res1024x4', 'cap_res512x6', 'cap_mlp32x2',
        'cap_mlp64x2', 'r2_V2mix']
CAPN = {'cap_best': '小网络 3 轮（MLP 128×2，3 epoch，5 种子）', 'cap_mlp128x2': 'MLP 128×2（3 种子）',
        'cap_mlp512x2': 'MLP 512×2（容量扫描基线，3 种子）', 'cap_mlp2048x2': 'MLP 2048×2（3 种子）',
        'cap_res1024x4': '残差 1024×4（3 种子）', 'cap_res512x6': '残差 512×6（3 种子）', 'cap_mlp32x2': 'MLP 32×2（1 种子）',
        'cap_mlp64x2': 'MLP 64×2（1 种子）', 'r2_V2mix': 'Nm + 轻量自我对弈（5 种子，不在同一把尺子上）'}


def fmt(v, d=2):
    return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:+.{d}f}'


def cell(c, s='sp'):
    if c[s] is None:
        return '—'
    return f"{c[s]:+.2f} [{fmt(c[s + '_lo'])}, {fmt(c[s + '_hi'])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root); figs = root / 'figs'; figs.mkdir(exist_ok=True)
    R = json.load(open(root / 'validity.json'))
    ids = list(R['metrics']); lab = {i: R['metrics'][i]['label'] for i in ids}
    C = R['corr']
    L = ['# 指标效度：全部表格（`validity.py` / `report.py` 生成）', '',
         f"40 个模型，{R['n_decisions']} 个决策点（选择池 ≥ 2），bootstrap {R['boot']} 次。ρ 已按预期方向取号：> 0 = 指向正确。", '']
    # ---- main table
    L += ['## Spearman ρ（95% 区间）', '', '| 编号 | 指标 | ' + ' | '.join(V.LEVN[l] for l in V.LEVELS) + ' |',
          '|---|---|' + '---|' * len(V.LEVELS)]
    for i in ids:
        L.append(f'| `{i}` | {lab[i]} | ' + ' | '.join(cell(C[i][l]) for l in V.LEVELS) + ' |')
    L += ['', '## Kendall τ（95% 区间）', '', '| 编号 | 指标 | ' + ' | '.join(V.LEVN[l] for l in V.LEVELS) + ' |',
          '|---|---|' + '---|' * len(V.LEVELS)]
    for i in ids:
        L.append(f'| `{i}` | {lab[i]} | ' + ' | '.join(cell(C[i][l], 'kt') for l in V.LEVELS) + ' |')
    # ---- ceilings
    L += ['', '## Elo 测量噪声下的上限', '', '| 层次 | Elo sd | 噪声 sd | 信度 | Pearson 上限 | Spearman 上限（中位数，2.5%） |',
          '|---|---|---|---|---|---|']
    for l in V.LEVELS:
        c = R['ceiling'][l]
        L.append(f"| {V.LEVN[l]} | {c['sd']:.1f} | {c['noise_sd']:.1f} | {c['reliability']:.2f} | {c['pearson_ceiling']:.2f} | "
                 f"{c['spearman_ceiling']:.2f}（{c['spearman_ceiling_lo']:.2f}） |")
    # ---- paired differences
    L += ['', '## 与传统指标的配对差（Spearman，点估计 [95%]）', '', '| 指标 | 对照 | ' + ' | '.join(V.LEVN[l] for l in V.LEVELS) + ' |',
          '|---|---|' + '---|' * len(V.LEVELS)]
    for p in [i for i in ids if i.startswith('C_') or i.startswith('B_')]:
        for b in V.BASE + V.BASE_POSTHOC:
            row = []
            for l in V.LEVELS:
                d = R['diffs'].get(f'{p}|{b}|{l}')
                row.append('—' if d is None else f"{d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]")
            L.append(f"| {'**' if p in V.PRIMARY else ''}{lab[p]}{'**' if p in V.PRIMARY else ''} | {lab[b]} | " + ' | '.join(row) + ' |')
    # ---- pairwise
    pw = R['pairwise']
    bins = ['<25', '25-75', '>75', 'same_cfg', 'all']
    bn = {'<25': 'Elo 差 < 25', '25-75': '25–75', '>75': '> 75', 'same_cfg': '同配置', 'all': '全部'}
    L += ['', '## 成对判别（判对「谁更强」的比例）', '', '| 指标 | ' + ' | '.join(f"{bn[b]}（{pw['n'][b]} 对）" for b in bins) + ' |',
          '|---|' + '---|' * len(bins), '| **噪声上限** | ' + ' | '.join(f"{pw['ceiling'][b]:.2f}" for b in bins) + ' |']
    for i in ids:
        L.append(f'| {lab[i]} | ' + ' | '.join(f"{pw['metric'][i][b]:.2f}" for b in bins) + ' |')
    # ---- counterexamples
    L += ['', '## 反例核对（配置均值；括号 = 种子与测量重抽下判对的比例）', '',
          '| 指标 | (i) Nm+等量SG 好于 Nm+完整自我对弈 | (ii) 池 Nm 全量 好于 池 S 全量 | (iii) 等数据量三元组（3 对） |', '|---|---|---|---|']
    for i in ids:
        ce = R['counterexamples'][i]
        f = lambda k: (f"{'平' if ce[k]['diff'][0] == 0 else ('✓' if ce[k]['point_correct'] == ce[k]['of'] else '✗')}（{ce[k]['boot_frac']:.2f}）" if ce[k]['of'] == 1
                       else f"{ce[k]['point_correct']}/3（{ce[k]['boot_frac']:.2f}）")
        L.append(f'| {lab[i]} | {f("i")} | {f("ii")} | {f("iii")} |')
    # ---- pool dependence
    L += ['', '## 换 held-out 池：40 个模型的排序一致性（Kendall τ；上三角 = 全部模型，下三角 = 配置之内）', '']
    for m, pd in R['pool_dependence'].items():
        ps = pd['pools']
        L += [f'### {V.MN[m]}', '', '| | ' + ' | '.join(V.POOLN[p] for p in ps) + ' |', '|---|' + '---|' * len(ps)]
        for r_, p in enumerate(ps):
            L.append(f'| {V.POOLN[p]} | ' + ' | '.join(
                ('—' if r_ == c_ else f"{(pd['kendall_all'] if c_ > r_ else pd['kendall_within'])[r_][c_]:+.2f}") for c_ in range(len(ps))) + ' |')
        L.append('')
    # ---- model table
    import csv
    rows = list(csv.DictReader(open(root / 'metric_table.csv')))
    show = ['A_M4_logloss', 'A_M4_auc', 'A_S_logloss', 'A_Nm_logloss', 'A_V1f_logloss', 'B_seat', 'B_stab',
            'C_R1_agree', 'C_R1_loss', 'C_R3_loss', 'C_R1_sp']
    L += ['## 每个模型', '', '| 模型 | 配置 | Elo [95%] | ' + ' | '.join(lab[s] for s in show) + ' |', '|---|---|---|' + '---|' * len(show)]
    for r in rows:
        L.append(f"| `{r['model']}` | {r['config']} | {float(r['elo']):.0f} [{float(r['elo_lo']):.0f}, {float(r['elo_hi']):.0f}] | "
                 + ' | '.join((f"{1e3 * float(r[s]):.2f}" if s.endswith('loss') and s.startswith('C_') else f"{float(r[s]):.4f}") for s in show) + ' |')
    L.append('')
    L.append('（每步损失列 ×10⁻³。）')
    # ---- capacity / off-scale predictions
    Mt = V.Metrics(root, extra_models=[f'{c}_s{i}' for c in CAPS for i in range(5)
                                       if (V.CK / f'{c}_s{i}').exists() and f'{c}_s{i}' in
                                       json.load(open(root / 'replay' / 'run.json'))['models']])
    extra = Mt.models[40:]
    elo = np.array(R['elo'])
    preds = {}
    rN = [k for k, m in enumerate(V.MODELS) if m.startswith('r1_N_')]
    # twins: cap_mlp128x2_s0-2 are bit-identical to cap_best_s0-2; cap_mlp512x2_s0-2 are near-copies of r1_N_s0-2
    # (same recipe and seeds, mean |dp| 3e-4 on Nm). A reference that contains a twin is not independent for that model.
    TWIN_IN = {'R1': {'cap_mlp512x2'}, 'R2': {'cap_mlp512x2'}, 'R3': {'cap_best', 'cap_mlp128x2'}, 'R4': set(),
               'R5': set(CAPS)}  # R5 for an off-scale model drops nothing (asymmetric with the scale models)
    for i in ['A_Nm_logloss', 'A_Nm_auc', 'A_M4_logloss', 'C_R1_loss', 'C_R1_agree', 'C_R3_loss', 'C_R4_loss',
              'C_R5_loss', 'B_stab']:
        x = Mt.oriented(i)
        x40 = x[:40]
        sl, ic = np.polyfit(x40[V.NOS], elo[V.NOS], 1)
        resid = elo[V.NOS] - (sl * x40[V.NOS] + ic)
        sdN = np.std(x40[rN], ddof=1)
        preds[i] = {'fit': 'Elo ~ 指标，去 S 系 30 个模型线性拟合', 'slope': float(sl), 'resid_sd': float(resid.std(ddof=2)),
                    'r1_N_mean': float(x40[rN].mean()), 'r1_N_seed_sd': float(sdN), 'configs': {}}
        ref = i.split('_')[1] if i.startswith('C_') else None
        for c in CAPS:
            ks = [40 + j for j, m in enumerate(extra) if m.rsplit('_s', 1)[0] == c]
            if not ks or np.all(np.isnan(x[ks])):
                continue
            xv = float(np.nanmean(x[ks]))
            preds[i]['configs'][c] = {'n': len(ks), 'value': xv, 'pred_elo': float(sl * xv + ic),
                                      'pred_minus_r1_N': float(sl * (xv - x40[rN].mean())),
                                      'vs_r1_N_in_seed_sd': float((xv - x40[rN].mean()) / sdN),
                                      'twin_in_reference': bool(ref is not None and c in TWIN_IN[ref])}
    json.dump(preds, open(root / 'cap_predictions.json', 'w'), indent=1)
    L += ['', '## 容量扫描等无 Elo 的模型：按指标的预测（待验证，未下对局）', '',
          '「预测 Elo 差」= 线性拟合斜率 ×（该配置指标均值 − 池 Nm 全量 5 个种子的均值），拟合用去 S 系 30 个模型；'
          '「种子 sd」= 同一差除以池 Nm 全量的种子 sd。已按「+ = 更强」取号。标 † 的行：参照对该模型不独立（参照里含它的孪生，或群体参照没有去掉同数据的模型）。'
          'MLP 128×2 与小网络 3 轮逐位相同，只列后者；MLP 512×2 与池 Nm 全量 s0–s2 几乎相同，作为孪生检查。', '']
    for i, pr in preds.items():
        L += [f"### {lab[i]}（残差 sd {pr['resid_sd']:.0f} Elo）", '', '| 配置 | 种子数 | 相对池 Nm 全量（种子 sd） | 预测 Elo 差 |',
              '|---|---|---|---|']
        for c, v in pr['configs'].items():
            if c == 'cap_mlp128x2':
                continue
            L.append(f"| {CAPN[c]}{' †' if v['twin_in_reference'] else ''} | {v['n']} | {v['vs_r1_N_in_seed_sd']:+.1f} | "
                     f"{v['pred_minus_r1_N']:+.0f} |")
        L.append('')
    (root / 'validity.md').write_text('\n'.join(L) + '\n')

    # ================= figures
    cfgs = [m.rsplit('_s', 1)[0] for m in V.MODELS]
    panel = [('A_M4_logloss', 'log-loss, 4 pools equal weight'), ('A_Nm_logloss', 'log-loss, pool Nm'),
             ('A_S_logloss', 'log-loss, pool S'), ('C_R1_loss', 'per-step loss vs strong ensemble (x1e-3)'),
             ('C_R3_loss', 'per-step loss vs independent ref A (x1e-3)'), ('B_stab', 'choice stability (resample)')]
    raw = {r['model']: r for r in rows}
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    for ax, (i, t) in zip(axs.flat, panel):
        xs = np.array([float(raw[m][i]) for m in V.MODELS]) * (1e3 if i.startswith('C_') and i.endswith('loss') else 1)
        for c in V.SCALE:
            k = [j for j, cc in enumerate(cfgs) if cc == c]
            ax.scatter(xs[k], elo[k], s=30, marker=MARK[c], color=FAMC[FAM[c]], edgecolor='white', linewidth=0.8,
                       label=EN[c], zorder=3)
        sp = R['corr'][i]
        ax.set_title(f"{t}\nrho all {sp['all']['sp']:+.2f} / no-S {sp['noS']['sp']:+.2f} / within {sp['within']['sp']:+.2f}",
                     fontsize=8.5, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        if R['metrics'][i]['sign'] < 0:
            ax.invert_xaxis()
        ax.set_ylabel('Elo (SafeGreedy = 0)')
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=8, fontsize=7.5, frameon=False)
    fig.suptitle('Elo vs metric (x axis oriented: right = metric says stronger); colour = data family', fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(figs / 'scatter_elo_vs_metric.png', dpi=150); plt.close(fig)

    # forest plot of Spearman at three levels for a fixed set of metrics
    sel = ['A_S_logloss', 'A_Nm_logloss', 'A_V1f_logloss', 'A_M4_logloss', 'A_M4_auc', 'A_M3_logloss', 'A_own_logloss',
           'B_seat', 'B_gll', 'B_stab', 'B_undec', 'C_R1_agree', 'C_R1_loss', 'C_R1_sp', 'C_R2_loss', 'C_R3_loss',
           'C_R4_loss', 'C_R5_loss', 'D_logn']
    short = {'A_S_logloss': 'log-loss @S', 'A_Nm_logloss': 'log-loss @Nm', 'A_V1f_logloss': 'log-loss @V1f',
             'A_M4_logloss': 'log-loss @4 pools', 'A_M4_auc': 'AUC @4 pools', 'A_M3_logloss': 'log-loss @3 pools (no S)',
             'A_own_logloss': 'log-loss @own pool', 'B_seat': 'seat complementarity', 'B_gll': 'log-loss @game positions',
             'B_stab': 'choice stability', 'B_undec': 'share undecided', 'C_R1_agree': 'agree, strong ens.',
             'C_R1_loss': 'loss, strong ens.', 'C_R1_sp': 'rank corr, strong ens.', 'C_R2_loss': 'loss, strong ens. (LOO cfg)',
             'C_R3_loss': 'loss, indep. ref A', 'C_R4_loss': 'loss, indep. ref B', 'C_R5_loss': 'loss, crowd ref',
             'D_logn': 'baseline: log #positions'}
    fig, axs = plt.subplots(1, 3, figsize=(11, 6), sharey=True)
    yy = np.arange(len(sel))[::-1]
    for ax, lv in zip(axs, ['all', 'noS', 'within']):
        for y_, i in zip(yy, sel):
            c = R['corr'][i][lv]
            if c['sp'] is None:
                continue
            col = '#257de0' if i.startswith('A_') else ('#f47230' if i.startswith(('B_', 'C_')) else INK2)
            ax.plot([c['sp_lo'], c['sp_hi']], [y_, y_], color=col, linewidth=2, solid_capstyle='round')
            ax.plot(c['sp'], y_, 'o', color=col, markersize=6, markeredgecolor='white', markeredgewidth=0.8)
        ax.axvline(0, color=INK2, linewidth=0.8)
        ce = R['ceiling'][lv]['spearman_ceiling']
        ax.axvline(ce, color=INK2, linewidth=0.8, linestyle='--')
        ax.text(ce, len(sel) - 0.3, 'Elo-noise ceiling', fontsize=7, color=INK2, ha='right')
        ax.set_xlim(-1, 1); ax.grid(True, axis='x', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.set_title(V.LEVN[lv].replace('全部（40）', 'all 40 models').replace('去 S 系（30）', 'without S-pool configs (30)')
                     .replace('配置之内（40）', 'within config (centred, 40)'), fontsize=9, color=INK)
        ax.set_xlabel('Spearman rho with Elo (oriented)')
    axs[0].set_yticks(yy); axs[0].set_yticklabels([short[i] for i in sel], fontsize=8)
    fig.text(0.01, 0.01, 'blue = held-out position metrics; orange = decision-level / other offline; grey = baseline',
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / 'forest_spearman.png', dpi=150); plt.close(fig)

    # pairwise by Elo-gap bin
    selp = ['A_M4_logloss', 'A_Nm_logloss', 'C_R1_loss', 'C_R3_loss', 'B_stab', 'D_logn']
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bb = ['<25', '25-75', '>75', 'same_cfg']
    w = 0.12
    cols = ['#257de0', '#00b894', '#f47230', '#f2a600', '#ee7fac', '#666666']
    for k, i in enumerate(selp):
        ax.bar(np.arange(4) + (k - 2.5) * w, [pw['metric'][i][b] for b in bb], width=w - 0.02, color=cols[k],
               label=short.get(i, i))
    for j, b in enumerate(bb):
        ax.plot([j - 3.2 * w, j + 3.2 * w], [pw['ceiling'][b]] * 2, color=INK, linewidth=1.5)
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=':')
    ax.set_xticks(range(4)); ax.set_xticklabels([f"|dElo| < 25 ({pw['n']['<25']})", f"25-75 ({pw['n']['25-75']})",
                                                 f"> 75 ({pw['n']['>75']})", f"same config ({pw['n']['same_cfg']})"])
    ax.set_ylim(0, 1.02); ax.set_ylabel('share of pairs ordered correctly')
    ax.set_title('Pairwise discrimination (black line = Elo-noise ceiling; dotted = chance)', fontsize=9, color=INK)
    ax.legend(fontsize=7, ncol=6, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.14))
    ax.grid(True, axis='y', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(figs / 'pairwise.png', dpi=150); plt.close(fig)
    print('report written')


if __name__ == '__main__':
    main()
