"""COPY of metric_validity/prospective_predict.py for the settled-reading rescale (the settled-reading rescale
appendix 0.10): the same calibration and prediction intervals, computed on a validity root whose Elo is the NEW
(settled-reading) scale and whose decision-level metrics are the settled-reading ones (or the original ones).
Changes vs the original: CAPS = the four capacity configurations of the rescale games only; no equality asserts
against the old cap_predictions.json (the Elo is different by design); sys.path points at metric_validity/.

Original docstring follows.

Prospective test of the offline metrics (2026-11-27, the prospective metric test section 0): the
pre-registered Elo predictions, with prediction intervals, for capacity-sweep models that have no Elo yet.

Written and run BEFORE any game of the test. Calibration = the one of the metric-validity study (report.py, section 7
of the metric-validity pre-registration): ordinary least squares Elo ~ metric (oriented, + = predicted stronger) on
the 30 common-scale models outside the S family, Elo = model-level BT of analysis_cs/cs.json. Added here:

  * residual decomposition of that fit (one-way random effects over its 6 configurations x 5 seeds):
    tau^2 = between-configuration variance of the residual, sigma^2 = within-configuration variance (this includes the
    game noise of the 30 measured Elos);
  * parameter uncertainty: cluster bootstrap of the fit (configurations drawn with replacement, then the 5 seeds
    inside each drawn configuration), 2,000 draws, var of the fitted value at the new metric value;
  * absolute prediction for a new configuration of k seeds (metric averaged over its seeds):
        P = a + b * xbar,   95% PI = P +- 1.96 * sqrt(var_param + tau^2 + sigma^2 / k)
    and for a single model (k = 1, its own metric value): P_i = a + b * x_i, PI with tau^2 + sigma^2;
  * relative prediction (the framing of section 7 of the validity write-up): Delta = b * (xbar - mean x of pool-Nm
    full s0-s4), compared with the measured Elo(new) - Elo(pool Nm full) on the same refit; its 95% PI assumes the
    configuration effect of the new configuration is independent of pool Nm full's:
        Delta +- 1.96 * sqrt(var_param_slope_term + 2 tau^2 + sigma^2 / k + sigma^2 / 5)

    python analysis/settled_rescale/predict_rescale.py --root <validity root> --out <dir>
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'metric_validity'))
import validity as V  # noqa: E402

# capacity configurations that were scored on the 20,000 decision points (replay/run.json) and their seeds
CAPS = {'cap_best': 5, 'cap_res1024x4': 3, 'cap_mlp64x2': 1, 'cap_mlp32x2': 1}
CAPN = {'cap_best': '小网络 3 轮（MLP 128×2）', 'cap_res1024x4': '残差 1024×4', 'cap_mlp64x2': 'MLP 64×2',
        'cap_mlp2048x2': 'MLP 2048×2', 'cap_res512x6': '残差 512×6', 'cap_mlp32x2': 'MLP 32×2'}
# metrics with predictions: class, label; C_R2 (strong ensemble minus the evaluated configuration) equals R1 for a model
# that is not on the scale, so it is not listed
METRICS = [('A_Nm_logloss', '传统', 'log-loss @ 池 Nm'), ('A_Nm_auc', '传统', 'AUC @ 池 Nm'),
           ('C_R1_loss', '决策层', '每步损失 @ 强模型集成'), ('C_R3_loss', '决策层', '每步损失 @ 独立参照 A'),
           ('C_R4_loss', '决策层', '每步损失 @ 独立参照 B'), ('C_R5_loss', '决策层', '每步损失 @ 群体参照'),
           ('C_R1_agree', '决策层', '同选率 @ 强模型集成'), ('C_R3_agree', '决策层', '同选率 @ 独立参照 A'),
           ('C_R4_agree', '决策层', '同选率 @ 独立参照 B'), ('C_R5_agree', '决策层', '同选率 @ 群体参照')]
PRIMARY = {'传统': 'A_Nm_logloss', '决策层': 'C_R1_loss'}   # one representative per class for the class verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='validity root (layout of analysis_metric)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    root = Path(a.root); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = json.load(open(root / 'validity.json'))
    elo = np.array(R['elo'], float)
    assert R['models'] == V.MODELS
    extra = [f'{c}_s{i}' for c, k in CAPS.items() for i in range(k)]
    Mt = V.Metrics(root, extra_models=extra)
    old = {}
    nos = np.where(V.NOS)[0]
    cfg30 = V.CFG[nos]                      # configuration index of the 30 fit points
    ucfg = np.unique(cfg30)
    rN = [k for k, m in enumerate(V.MODELS) if m.startswith('r1_N_')]
    rng = np.random.default_rng(20261127)
    # cluster bootstrap draws: (indices into the 30 points), shared by all metrics
    draws = []
    for _ in range(a.boot):
        cs = rng.choice(ucfg, len(ucfg), replace=True)
        idx = np.concatenate([rng.choice(nos[cfg30 == c], 5, replace=True) for c in cs])
        draws.append(idx)
    res = {'made': time.strftime('%F %T'), 'calibration': 'OLS Elo ~ oriented metric, 30 non-S common-scale models '
           'on the validity root given (new scale); PI = 1.96 sd, see module docstring', 'elo_r1_N_mean': float(elo[rN].mean()),
           'metrics': {}}
    for mid, cls, lab in METRICS:
        x = Mt.oriented(mid); x40 = x[:40]
        X, Y = x40[nos], elo[nos]
        b, ic = np.polyfit(X, Y, 1)
        r = Y - (b * X + ic)
        cm = np.array([r[cfg30 == c].mean() for c in ucfg])
        sig2 = float(sum(((r[cfg30 == c] - r[cfg30 == c].mean()) ** 2).sum() for c in ucfg) / (len(r) - len(ucfg)))
        tau2 = float(max(0.0, cm.var(ddof=1) - sig2 / 5))
        bb = np.array([np.polyfit(x40[d], elo[d], 1) for d in draws])   # [B, 2] slope, intercept
        xN = float(x40[rN].mean())
        ent = {'class': cls, 'label': lab, 'slope': float(b), 'intercept': float(ic), 'resid_sd': float(r.std(ddof=2)),
               'tau': tau2 ** .5, 'sigma': sig2 ** .5, 'x_r1_N_mean': xN, 'fit_at_r1_N': float(b * xN + ic),
               'configs': {}, 'models': {}}
        for c, k in CAPS.items():
            ks = [40 + extra.index(f'{c}_s{i}') for i in range(k)]
            xv = x[ks]
            if np.all(np.isnan(xv)):
                continue   # R3 for cap_best: the model is the reference itself
            xb = float(np.mean(xv))
            P = b * xb + ic
            vpar = float(np.var(bb[:, 0] * xb + bb[:, 1], ddof=1))
            vrel = float(np.var(bb[:, 0] * (xb - xN), ddof=1))
            sd_abs = (vpar + tau2 + sig2 / k) ** .5
            dl = b * (xb - xN)
            sd_rel = (vrel + 2 * tau2 + sig2 / k + sig2 / 5) ** .5
            ent['configs'][c] = {'k': k, 'x': xb, 'pred': float(P), 'pi_lo': float(P - 1.96 * sd_abs),
                                 'pi_hi': float(P + 1.96 * sd_abs), 'sd_abs': sd_abs, 'delta_vs_N': float(dl),
                                 'delta_pi_lo': float(dl - 1.96 * sd_rel), 'delta_pi_hi': float(dl + 1.96 * sd_rel),
                                 'sd_rel': sd_rel, 'delta_sign': int(np.sign(dl))}
            for i, kk in enumerate(ks):
                Pi = b * x[kk] + ic
                vpi = float(np.var(bb[:, 0] * x[kk] + bb[:, 1], ddof=1))
                sdi = (vpi + tau2 + sig2) ** .5
                ent['models'][f'{c}_s{i}'] = {'x': float(x[kk]), 'pred': float(Pi), 'pi_lo': float(Pi - 1.96 * sdi),
                                              'pi_hi': float(Pi + 1.96 * sdi)}
        res['metrics'][mid] = ent
    json.dump(res, open(out / 'predictions.json', 'w'), indent=1)
    # ---- markdown tables (copied into section 0 of the write-up)
    L = [f"预登记预测（{res['made']} 生成；池 Nm 全量实测均值 {res['elo_r1_N_mean']:.1f}）", '']
    L += ['| 指标 | 类 | 斜率 | 残差 sd | τ（配置间） | σ（配置内） | 拟合在池 Nm 全量均值处 |', '|---|---|---|---|---|---|---|']
    for mid, e in res['metrics'].items():
        L.append(f"| {e['label']} | {e['class']} | {e['slope']:.4g} | {e['resid_sd']:.1f} | {e['tau']:.1f} | {e['sigma']:.1f} | {e['fit_at_r1_N']:.1f} |")
    for c in CAPS:
        L += ['', f'### {CAPN[c]}（{CAPS[c]} 个种子）', '',
              '| 指标 | 类 | 绝对预测 Elo [95% PI] | 相对池 Nm 全量 Δ [95% PI] |', '|---|---|---|---|']
        for mid, e in res['metrics'].items():
            v = e['configs'].get(c)
            if v is None:
                L.append(f"| {e['label']} | {e['class']} | —（自身即参照） | — |"); continue
            L.append(f"| {e['label']} | {e['class']} | {v['pred']:.0f} [{v['pi_lo']:.0f}, {v['pi_hi']:.0f}] | "
                     f"{v['delta_vs_N']:+.0f} [{v['delta_pi_lo']:+.0f}, {v['delta_pi_hi']:+.0f}] |")
    (out / 'predictions.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
