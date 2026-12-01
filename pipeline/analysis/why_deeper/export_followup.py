"""Export the English tables of the follow-up study (played-out judge, training length, reference bias) to
results/final/. Like final_scale/export_tables.py it only reads the analysis outputs, translates the labels and
rounds; it computes nothing new except the Elo calibration products (slope x metric difference) that the analysis
scripts print in their markdown.

Inputs (under --src = $APPML_DATA/why_deeper, none of them in the repository):
  analysis/truth_validity.json   truth_validity.py   (Spearman levels, cross-size rule B, calibration, playout noise)
  analysis/t1_followup.json      t1_followup.py      (2048x2 1-epoch seeds added post hoc)
  analysis_n8/, analysis_n16/    truth_metrics.py --max-n 8 / 16, then truth_validity.py (post hoc, fewer playouts)
  analysis/b3_truth.json         b3_truth.py         (decisions where two ensembles choose differently)
  b1_analysis/b1_games.json      b1_analyze.py       (training-length games against "Strong full")
  b_existing/b_existing.json     b_existing.py       (per-move regret under other references)
  newnet/newnet_r1.json          newnet_r1.py        (network-reference regret of the training-length variants)
  b1_curves.txt                  (per-epoch train / held-out log-loss, printed from the checkpoints' report.json)
and results/final/network_elo.csv (the final-scale Elo of the 40 standard-size networks).

    python analysis/why_deeper/export_followup.py --src $APPML_DATA/why_deeper --out ../results/final
"""
from __future__ import annotations

import argparse, csv, json, math, re
from pathlib import Path

RULE = {'判对': 'right', '判反': 'wrong', '分不出': 'undecided', '实测分不出（只报）': 'not judged (measured interval contains 0)',
        '只报': 'not judged', '方向对': 'right direction'}
METRIC = {'T1': 'per-move regret, played-out judge (main)',
          'T4': 'pairs ordered right, played-out judge (exploratory)',
          'T3': 'candidate rank correlation with the played-out judge (exploratory)',
          'T2': 'error in predicted move-value differences, played-out judge (main)',
          'T5': 'move advantage against the actual game result (exploratory)',
          'R1loss': 'per-move regret, network reference (the original metric)',
          'R1agree': 'agreement with the network reference'}
CROSS = {'Cb': 'MLP 128x2 (3 epochs, 5 seeds)', 'M64': 'MLP 64x2 (1 seed)', 'M32': 'MLP 32x2 (1 seed)',
         'Rr': 'Residual MLP 1024x4 (3 seeds)'}
NEWG = {'E512 (512×2 1 轮, 3 种子)': 'MLP 512x2, 1 epoch (3 seeds)',
        'E2048 (2048×2 1 轮 d0.5)': 'MLP 2048x2, 1 epoch, dropout 0.5 (seed 0)',
        'E128x6 (128×2 6 轮)': 'MLP 128x2, 6 epochs (1 seed)',
        '512×2 3 轮（池 Nm 孪生）': 'MLP 512x2, standard 3 epochs (twin of "Strong full", 1 seed)'}
B1G = {'小网络 3 轮（128×2，3 轮，5 种子）': 'MLP 128x2, 3 epochs (5 seeds; final-scale games)',
       'MLP 64×2（3 轮）': 'MLP 64x2, 3 epochs (1 seed; final-scale games)',
       'MLP 32×2（3 轮）': 'MLP 32x2, 3 epochs (1 seed; final-scale games)',
       '残差 1024×4（3 轮，3 种子）': 'Residual MLP 1024x4, 3 epochs (3 seeds; final-scale games)',
       '512×2 1 轮（3 种子）': 'MLP 512x2, 1 epoch (3 seeds; pre-registered)',
       '128×2 6 轮': 'MLP 128x2, 6 epochs (1 seed; pre-registered)',
       '2048×2 1 轮 dropout 0.5': 'MLP 2048x2, 1 epoch, dropout 0.5 (seed 0; pre-registered)',
       '2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）': 'MLP 2048x2, 1 epoch, dropout 0.5 (3 seeds; 2 added after the first games were read)',
       '512×2 3 轮（池 Nm 孪生，事后对照）': 'MLP 512x2, standard 3 epochs (twin of "Strong full"; control added afterwards)'}
SHORT = {'小网络 3 轮（128×2，3 轮，5 种子）': '128x2, 3 epochs', 'MLP 64×2（3 轮）': '64x2, 3 epochs',
         '512×2 1 轮（3 种子）': '512x2, 1 epoch', '128×2 6 轮': '128x2, 6 epochs',
         '2048×2 1 轮 dropout 0.5': '2048x2, 1 epoch (seed 0)',
         '2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）': '2048x2, 1 epoch (3 seeds)'}
B3G = {'小网络 3 轮（128×2）': 'MLP 128x2, 3 epochs', '512×2 1 轮': 'MLP 512x2, 1 epoch', '残差 1024×4': 'Residual MLP 1024x4',
       'MLP 64×2': 'MLP 64x2', 'MLP 32×2': 'MLP 32x2', 'Nm + 等量 SG': 'Strong full + strong 579k (standard size, more data)',
       '不自杀数据（等量）': 'Strong 579k (standard size, a fifth of the data)'}
REFS = {'a': '(a) network reference: 15 networks of the three strongest recipes (the original)',
        'b': '(b) the same without "Strong full" (10 networks)',
        'c': '(c) the smaller MLPs (128x2, 64x2, 32x2), own recipe left out',
        'd': '(d) the three residual networks',
        'e': '(e) equal-weight mix of (b), (c), (d)'}
CAPC = {'Cb': 'cap_best', 'M64': 'cap_mlp64x2', 'M32': 'cap_mlp32x2', 'Rr': 'cap_res1024x4'}
RECIPE = {'cs_Smatch': 'Weak 579k', 'r2_Nmatch': 'Strong 579k', 'cs_V1fonly': 'Self-play full 579k',
          'r2_V2only': 'Self-play light 579k', 'r1_S': 'Weak full', 'r1_N': 'Strong full',
          'r2_Nplus': 'Strong full + strong 579k', 'r2_V2mixf': 'Strong full + self-play 579k',
          'r2_V2mix': 'independent reference B (not on the scale)', 'cap_best': 'MLP 128x2 (3 epochs)',
          'cap_mlp64x2': 'MLP 64x2', 'cap_mlp32x2': 'MLP 32x2', 'cap_res1024x4': 'Residual MLP 1024x4',
          'cap_mlp512x2_e1': 'MLP 512x2, 1 epoch', 'm512e1': 'MLP 512x2, 1 epoch',
          'cap_mlp128x2_e6': 'MLP 128x2, 6 epochs', 'cap_mlp2048x2_e1d05': 'MLP 2048x2, 1 epoch, dropout 0.5',
          'm2048e1d05': 'MLP 2048x2, 1 epoch, dropout 0.5', 'cap_mlp128x2_e1': 'MLP 128x2, 1 epoch',
          'cap_mlp2048x2_e1': 'MLP 2048x2, 1 epoch', 'cap_mlp512x2': 'MLP 512x2, standard 3 epochs (twin)',
          'cap_mlp2048x2': 'MLP 2048x2, 3 epochs', 'cap_res1024x4_e1': 'Residual MLP 1024x4, 1 epoch',
          'cap_res512x6': 'Residual MLP 512x6, 3 epochs', 'cap_res512x6_e1': 'Residual MLP 512x6, 1 epoch'}


def f2(x, s=True):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else (f'{x:+.2f}' if s else f'{x:.2f}')


def ci(d, k=1.0, fmt=f2):
    return f"{fmt(d['pt'] * k)} [{fmt(d['lo'] * k)}, {fmt(d['hi'] * k)}]"


def elo(x):
    return f'{x:+.0f}'.replace('+-', '-') if x is not None and not math.isnan(x) else 'n/a'


def eci(d, a='pt', b='lo', c='hi'):
    return f"{elo(d[a])} [{elo(d[b])}, {elo(d[c])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    S, O = Path(a.src), Path(a.out)
    tv = json.load(open(S / 'analysis' / 'truth_validity.json'))
    t1f = json.load(open(S / 'analysis' / 't1_followup.json'))
    b3 = json.load(open(S / 'analysis' / 'b3_truth.json'))
    b1 = json.load(open(S / 'b1_analysis' / 'b1_games.json'))
    be = json.load(open(S / 'b_existing' / 'b_existing.json'))
    nn = json.load(open(S / 'newnet' / 'newnet_r1.json'))
    curves = (S / 'b1_curves.txt').read_text().splitlines()
    fewer = {n: json.load(open(S / f'analysis_n{n}' / 'truth_validity.json')) for n in (8, 16)
             if (S / f'analysis_n{n}' / 'truth_validity.json').exists()}
    slope = {k: tv['calib'][k]['slope'] for k in ('T1', 'R1loss')}
    nz = tv['noise']
    src_note = ('Source: `pipeline/analysis/why_deeper/` (`run_truth.py` playouts, `truth_metrics.py`, `truth_validity.py`, '
                '`t1_followup.py`, `newnet_r1.py`), exported by `export_followup.py`.')

    # ---------------- played_out_judge.md ----------------
    L = ['# Per-move regret with a played-out judge', '',
         'Generated by `pipeline/analysis/why_deeper/export_followup.py`. ' + src_note, '',
         '**The judge.** The same decisions as the main per-move regret (README, "Two kinds of cheap metrics"): '
         f"{tv['n_decisions']:,} decisions with at least two candidates, from {tv['n_games']:,} recorded games. Every "
         'candidate of every decision was played to the end of the game 32 times (median playouts per candidate: '
         f"{tv['playouts_per_cand_median']:.0f}): before each playout everything the mover cannot see is re-dealt and the "
         'dice are reseeded, the candidate is played, and the strong heuristic player then plays both sides to the end. '
         'All candidates of a decision use the same 32 deals and dice (common random numbers). A candidate\'s judge value '
         'is the mover\'s average result (win 1, draw 0.5, loss 0). In all 4,276,512 playouts on 133,641 candidates, 0 '
         'aborted, about 253 CPU core-hours (about what 16,000 games between two value networks cost at 55 CPU-seconds '
         'per game), paid once; scoring a further network afterwards takes under a minute.', '',
         '**The metric.** Per-move regret exactly as before (judge value of the judge\'s best candidate minus judge value of '
         'the candidate the network chooses, averaged over decisions; the network chooses with look-ahead samples 0-3, as in '
         'play), with the played-out judge in place of the network reference. Playout noise raises the judge\'s best value '
         'equally for every network, so only differences between networks mean something. The two "main" rows were '
         'fixed, with the decision rule, before any judge value was read.', '',
         '## Rank correlation with Elo', '',
         'Spearman correlation with the final-scale Elo, signed so that + means the metric points the right way; 95% joint '
         'bootstrap intervals (1,000 replicates: decisions resampled by game, Elo draws, networks). Levels as in '
         '`metric_validity.md`: between recipes = the 8 recipe means; within recipes = the 40 networks after subtracting '
         'each recipe\'s mean; the last column is the paired difference to the network-reference regret within recipes.', '',
         '| Metric | all 40 | 30 without the weak-heuristic recipes | between recipes (8) | within recipes (40) | within: minus network reference |',
         '|---|---|---|---|---|---|']
    for k in ('T1', 'T2', 'T4', 'T3', 'T5', 'R1loss', 'R1agree'):
        lv = tv['levels'][k]
        last = ci(lv['within']['minus_R1loss']) if 'minus_R1loss' in lv['within'] else '-'
        L.append(f"| {METRIC[k]} | {ci(lv['all'])} | {ci(lv['noS'])} | {ci(lv['cfg'])} | {ci(lv['within'])} | {last} |")
    L += ['', 'The played-out-judge regret orders the 8 recipes like Elo except for one adjacent swap ("Strong full + '
          'self-play 579k" and "Strong 579k"). The move-value-difference error fails between recipes because most true '
          'differences between candidates are smaller than the playout noise (below): what it mostly measures is how '
          'spread out a network\'s readings are.', '',
          '## Changing the network size (rule B)', '',
          'Metric difference = network minus the five "Strong full" networks (same data, standard MLP 512x2), in units of '
          '10^-3 win probability per decision, signed so that + means "predicted stronger"; 95% bootstrap over decisions '
          'clustered by game. "As Elo" = difference times the slope of a least-squares line of Elo on the metric over the '
          '30 standard-size networks outside the weak-heuristic recipes (the calibration of `capacity.md`). Rule B '
          '(pre-registered, as in `capacity.md`): right when the metric interval excludes 0 on the side of the measured '
          'difference, wrong when it excludes 0 on the other side, undecided otherwise; only networks whose measured '
          'interval excludes 0 are judged. Measured = final-scale Elo difference, two-level 95% interval.', '',
          '| Network | Measured Elo difference [95%] | Played-out judge: difference | as Elo | rule B | Network reference: difference | as Elo | rule B |',
          '|---|---|---|---|---|---|---|---|']
    for g, name in CROSS.items():
        t, r = tv['cross']['T1'][g], tv['cross']['R1loss'][g]
        L.append(f"| {name} | {eci(t['elo'])} | {ci(t, 1e3)} | {elo(tv['calib']['T1']['pred_delta'][g])} | {RULE[t['ruleB']]} "
                 f"| {ci(r, 1e3)} | {elo(tv['calib']['R1loss']['pred_delta'][g])} | {RULE[r['ruleB']]} |")
    L += ['', '**Training-length variants** (networks trained after the final results; measured in separate games against '
          'the five "Strong full" networks, see `training_length.md`; these Elo differences come from head-to-head scores, '
          'a statistic on which the 128x2 networks measure +17 rather than +24):', '',
          '| Network | Measured Elo difference vs "Strong full" [95%] | Played-out judge: difference | as Elo | Network reference: difference | as Elo |',
          '|---|---|---|---|---|---|']
    b1map = {'E512 (512×2 1 轮, 3 种子)': '512×2 1 轮（3 种子）', 'E128x6 (128×2 6 轮)': '128×2 6 轮',
             '512×2 3 轮（池 Nm 孪生）': '512×2 3 轮（池 Nm 孪生，事后对照）'}
    for g in ('E512 (512×2 1 轮, 3 种子)', 'E128x6 (128×2 6 轮)', '512×2 3 轮（池 Nm 孪生）'):
        t, m = tv['cross']['T1'][g], b1[b1map[g]]
        r = nn[g]['loss_R1_x1e3'] if g in nn else None
        rcol = (f"{ci(r)} | {elo(r['pt'] * slope['R1loss'] * 1e-3)}" if r and 'Nm 孪生' not in g
                else 'not comparable (its twin seeds are in the reference) | -')
        L.append(f"| {NEWG[g]} | {eci(m, 'elo')} | {ci(t, 1e3)} | {elo(t['pt'] * slope['T1'])} | {rcol} |")
    t = {k: t1f['2048×2 1 轮 d0.5，3 种子|' + k] for k in ('T1', 'R1loss')}
    m = b1['2048×2 1 轮 dropout 0.5（3 种子，事后补 2 个）']
    L.append(f"| MLP 2048x2, 1 epoch, dropout 0.5 (3 seeds; 2 added after the first games were read) | {eci(m, 'elo')} | "
             f"{f2(t['T1'][0])} [{f2(t['T1'][1])}, {f2(t['T1'][2])}] | {elo(t['T1'][0] * 1e-3 * slope['T1'])} | "
             f"{f2(t['R1loss'][0])} [{f2(t['R1loss'][1])}, {f2(t['R1loss'][2])}] | {elo(t['R1loss'][0] * 1e-3 * slope['R1loss'])} |")
    cb, e6 = tv['cross']['T1']['Cb']['pt'], tv['cross']['T1']['E128x6 (128×2 6 轮)']['pt']
    rcb, re6 = tv['cross']['R1loss']['Cb']['pt'], nn['E128x6 (128×2 6 轮)']['loss_R1_x1e3']['pt'] * 1e-3
    pr = b1['_pairs']
    p6 = next(v for k, v in pr.items() if k.startswith('128×2 6 轮'))
    L += ['', f"MLP 128x2 at 6 epochs minus 3 epochs (same size): measured {eci(p6)}; played-out judge {f2((e6 - cb) * 1e3)} "
          f"(as Elo {elo((e6 - cb) * slope['T1'])}); network reference {f2((re6 - rcb) * 1e3)} (as Elo {elo((re6 - rcb) * slope['R1loss'])}).", '',
          'Reading: the played-out judge gets all three smaller networks right where the network reference got two wrong '
          'and one undecided, and it gets both 1-epoch variants and the 6-against-3-epoch difference of the 128x2 right (the '
          '6-epoch network\'s own measured interval contains 0), but it overestimates the '
          'size of the gaps (for 128x2: +58 Elo predicted against +24 measured). 64x2, 32x2 and 128x2 at 6 epochs are '
          'single networks.', '',
          '## How noisy the judge is', '',
          '| Quantity | Value |', '|---|---|',
          f"| standard error of one candidate's judge value (median, 32 playouts) | {nz['cand_se_median']:.3f} win probability |",
          f"| true gap between the judge's two best candidates (median; quartiles) | {nz['gap_median']:.3f} ({nz['gap_q'][0]:.3f} / {nz['gap_q'][1]:.3f}) |",
          f"| standard error of that gap (median, using the common random numbers) | {nz['gap_se_median']:.3f} |",
          f"| decisions where that gap exceeds twice its standard error | {100 * nz['frac_gap_gt_2se']:.1f}% |",
          f"| decisions where the two best candidates have identical playout results | {100 * nz['frac_gap_zero']:.1f}% |", '',
          'So at a single decision 32 playouts almost never identify the best move; the judge is useful only as an average '
          'over about 20,000 decisions. Recomputed after the fact with only the first 8 or 16 playouts per candidate '
          '(same decisions, same bootstrap):', '',
          '| Playouts per candidate | between recipes | within recipes | three smaller networks (rule B) |', '|---|---|---|---|']
    for n, tvn in sorted(fewer.items()):
        lv, cr = tvn['levels']['T1'], tvn['cross']['T1']
        L.append(f"| {n} | {ci(lv['cfg'])} | {ci(lv['within'])} | "
                 + ', '.join(f"{g} {RULE[cr[g]['ruleB']]}" for g in ('Cb', 'M64', 'M32')) + ' |')
    lv, cr = tv['levels']['T1'], tv['cross']['T1']
    L.append(f"| 32 (the pre-registered analysis) | {ci(lv['cfg'])} | {ci(lv['within'])} | "
             + ', '.join(f"{g} {RULE[cr[g]['ruleB']]}" for g in ('Cb', 'M64', 'M32')) + ' |')
    L += ['', 'Only with all 32 playouts does the lower end of the within-recipe interval stay above 0 (Cb = MLP 128x2, '
          'M64 = MLP 64x2, M32 = MLP 32x2).', '',
          '**What the judge defines.** "The mover\'s chance of winning if the strong heuristic player finishes the game for '
          'both sides", not the value player\'s own continuation (a value-player playout costs 114 to 339 CPU-seconds, too '
          'slow to cover the candidates). One hand-checked decision shows the judge inheriting a mistake of the heuristic '
          'player (it lost by holding a scoring card). The decisions all come from games of standard-size networks.', '']
    (O / 'played_out_judge.md').write_text('\n'.join(L))

    # ---------------- training_length.md ----------------
    L = ['# Training length: why the smaller networks played better', '',
         'Generated by `pipeline/analysis/why_deeper/export_followup.py`. Source: `pipeline/analysis/why_deeper/` '
         '(`mkplan_b1.py`, `mkplan_b1b.py` game plans, run with `agent/run_games_defcon_cap.py`; `b1_analyze.py`); '
         'training with the unchanged `pipeline/train/train_value_cap.py --epochs N`.', '',
         'Every network here was trained on the data of "Strong full" (the whole strong heuristic pool). Each checkpoint '
         'keeps the epoch with the lowest held-out log-loss on the strong heuristic held-out set. The learning-rate '
         'schedule (one-cycle) depends on the total number of epochs, so "epoch 1 of a 3-epoch run" is not "a 1-epoch run".', '',
         '## Per-epoch log-loss (train / held-out)', '', '| Checkpoint | Kept epoch (held-out) | Per epoch: train / held-out |', '|---|---|---|']
    keep = re.compile(r'^(r1_N_s\d|cap_mlp512x2_e1_s0|m512e1_s\d|cap_best_s\d|cap_mlp128x2_e1_s0|cap_mlp128x2_e6_s0|'
                      r'cap_mlp64x2_s0|cap_mlp32x2_s0|cap_mlp2048x2_s0|cap_mlp2048x2_e1d05_s0|cap_res1024x4_s\d)\s')
    for line in curves:
        if not keep.match(line):
            continue
        name, rest = line.split(None, 1)
        mm = re.match(r'best ep (\d+) \(([\d.]+)\) \| (.*)', rest)
        eps = ' ; '.join(x.strip().replace('train ', '').replace(' / val ', ' / ') for x in mm.group(3).split('|'))
        L.append(f'| `{name}` | {mm.group(1)} ({mm.group(2)}) | {eps} |')
    L += ['', 'The standard 512x2 ("Strong full", `r1_N_*`) reaches its lowest held-out loss at epoch 2 and gets worse at '
          'epoch 3 (over-training); the same network trained for 1 epoch has a lower held-out loss (0.383) than any epoch of '
          'the 3-epoch run (0.389 to 0.392), as low as the 128x2 networks after 3 epochs. 2048x2 and the residual networks '
          'over-train already after epoch 1 of a 3-epoch run.', '',
          '## Games against "Strong full"', '',
          'Each network played each of the five "Strong full" networks on the same game grid as the other-size networks of '
          'the final scale (50 game seeds per opponent, both sides, the final player on both sides; 500 games per network). '
          'The first four rows are the final-scale games of the other-size networks, re-scored with the same statistic. '
          'Elo difference = logistic transform of the score; 95% intervals by bootstrap over game seeds, and for several '
          'seeds also the two-level interval that resamples the training seeds. All games: 0 errors.', '',
          '| Network | Games | Score vs "Strong full" | Elo difference [95%, games] | two-level 95% | per seed |', '|---|---|---|---|---|---|']
    for k, name in B1G.items():
        v = b1[k]
        two = f"[{elo(v['lo2'])}, {elo(v['hi2'])}]" if 'lo2' in v else '-'
        seeds = ' / '.join(elo(x['elo']) for x in v['per_model'].values())
        L.append(f"| {name} | {v['games']:,} | {v['score']:.3f} | {eci(v, 'elo')} | {two} | {seeds} |")
    L += ['', '| Paired difference (same game seeds) | Elo [95%] |', '|---|---|']
    for k, v in pr.items():
        g1, g2 = k.split(' − ')
        L.append(f"| {SHORT.get(g1, g1)} minus {SHORT.get(g2, g2)} | {eci(v)} |")
    L += ['', 'Reading: trained for 1 epoch, the standard 512x2 is +57 Elo above the standard 3-epoch recipe (3 seeds: '
          '+50, +72, +49) and +40 above the 128x2 networks; 2048x2 trained for 1 epoch is +68 (3 seeds, two of them trained '
          'after the first games were read); the 128x2 trained for 6 epochs instead of 3 is 33 Elo weaker (one network). '
          'A second standard 512x2, trained by the same script as these variants, measures -8 [-36, +22], so the procedure '
          'has no visible bias. "Smaller networks play better" is therefore a training-length effect: the standard recipe '
          'over-trains, and the smaller networks over-train less at 3 epochs. With training length controlled, the larger '
          'network is not worse (2048x2 minus 512x2 at 1 epoch: +11 [-11, +35]). Only tested on the data of "Strong full" '
          'with the one-cycle recipe.', '']
    (O / 'training_length.md').write_text('\n'.join(L))

    # ---------------- reference_bias.md ----------------
    L = ['# Why the network reference misjudged the smaller networks', '',
         'Generated by `pipeline/analysis/why_deeper/export_followup.py`. Source: `pipeline/analysis/why_deeper/b_existing.py` '
         '(other references, on the stored look-ahead readings) and `b3_truth.py` (decisions where two ensembles disagree, '
         'with the played-out judge).', '',
         '## Per-move regret under other references', '',
         'Network minus the five "Strong full" networks, 10^-3 win probability per decision, + = predicted stronger; 95% '
         'bootstrap over decisions clustered by game; rule B verdict as in `capacity.md` (the residual network is not '
         'judged: its measured interval contains 0).', '',
         '| Reference | MLP 128x2 | MLP 64x2 | MLP 32x2 | Residual 1024x4 |', '|---|---|---|---|---|']
    for k, name in REFS.items():
        row = []
        for g in ('Cb', 'M64', 'M32', 'Rr'):
            v = be['B2'].get(f'{k}|loss|{CAPC[g]}')
            row.append('-' if v is None else f"{ci(v, 1e3)} {RULE.get(v['ruleB'], v['ruleB'])}")
        L.append(f'| {name} | ' + ' | '.join(row) + ' |')
    row = [f"{ci(tv['cross']['T1'][g], 1e3)} {RULE[tv['cross']['T1'][g]['ruleB']]}" for g in ('Cb', 'M64', 'M32', 'Rr')]
    L.append('| (f) played-out judge | ' + ' | '.join(row) + ' |')
    L += ['', 'Within recipes the choice of reference hardly matters (Spearman with Elo over the 40 standard-size networks: '
          + ', '.join(f"({k}) {f2(v['within'])}" for k, v in be['B2_spearman'].items())
          + '); it decides the verdict only when the network size changes. References made of networks unlike both sides '
          '((d) and (f)) get all three smaller networks right; removing "Strong full" from the reference (b) does not help.', '',
          '## Decisions where two ensembles choose differently', '',
          'Five-network ensemble of X against the five-network ensemble of "Strong full"; on the decisions where their '
          'choices differ: the played-out judge\'s value of X\'s choice minus that of "Strong full"\'s, the network '
          'reference\'s reading of the same difference, and how often each judge prefers X\'s choice. 95% bootstrap over '
          'decisions clustered by game.', '',
          '| X | Decisions where the choices differ | Played-out judge: X minus "Strong full" | Network reference: X minus "Strong full" | Judge prefers X | Reference prefers X |',
          '|---|---|---|---|---|---|']
    for k, name in B3G.items():
        v = b3[k]
        L.append(f"| {name} | {100 * v['frac_disagree']:.1f}% | {ci(v['dT_on_disagree'], 1, lambda x: f'{x:+.4f}')} | "
                 f"{ci(v['ref_pref_on_disagree'], 1, lambda x: f'{x:+.4f}')} | "
                 f"{ci(v['frac_truth_prefers_x_on_disagree'], 1, lambda x: f'{x:.3f}')} | {v['frac_ref_prefers_x_on_disagree']['pt']:.3f} |")
    L += ['', 'Reading: where a smaller or differently built network chooses differently from the standard networks, the '
          'network reference sides with it only 27% to 38% of the time, while the played-out judge is about even (50% to '
          '52%). The reference leans towards the choices its own members would make, whoever is right. It leans the same way '
          'against "Strong 579k", a standard-size network trained on a fifth of the data that is in fact weaker (580 against '
          '632 Elo), so this table shows the lean, not who is right: ensemble against ensemble, every judge interval in the '
          'third column contains 0, and the verdicts come from the network-level differences in `played_out_judge.md`. '
          'For the smaller networks the lean points the wrong way. Two networks of the '
          'same recipe and size agree on about 65% of decisions; a 128x2 and a 512x2 trained on the same data agree on '
          '64.5%, so the sizes learn nearly the same function and the reference\'s bias is large enough to outweigh the '
          'small real difference.', '',
          '## How often two networks make the same choice', '',
          'Probability that two networks choose the same candidate at a decision (ties counted by their expected share), '
          'over the same 19,681 decisions. Source: `b_existing.py`.', '',
          '| Pair | Same choice |', '|---|---|']
    b3x = be['B3']
    rows = [('one network against itself on other look-ahead samples ("Strong full"; the noise ceiling)', b3x['self_resample_0_3_vs_4_7']['r1_N']),
            ('two seeds of "Strong full" (512x2)', b3x['same_config_seeds']['r1_N']),
            ('two seeds of MLP 128x2 (3 epochs)', b3x['same_config_seeds']['cap_best']),
            ('"Strong full" against "Strong full + strong 579k" (same size, more data)', b3x['r1_N_vs_r2_Nplus']),
            ('"Strong full" against MLP 128x2 (same data)', b3x['r1_N_vs_cap_best']),
            ('"Strong full" against MLP 64x2 (same data)', b3x['r1_N_vs_cap_mlp64x2']),
            ('"Strong full" against MLP 32x2 (same data)', b3x['r1_N_vs_cap_mlp32x2']),
            ('"Strong full" against Residual MLP 1024x4 (same data)', b3x['r1_N_vs_cap_res1024x4']),
            ('512x2 networks of different data recipes (mean over all pairs of the nine 512x2 recipes, including independent reference B)', b3x['512_cross_data_configs_mean'])]
    L += [f'| {n} | {v:.3f} |' for n, v in rows] + ['']
    (O / 'reference_bias.md').write_text('\n'.join(L))

    # ---------------- per-network csv ----------------
    elo_rows = {r['network']: r for r in csv.DictReader(open(O / 'network_elo.csv'))}
    code = {'cs_Smatch': 'Sm', 'r2_Nmatch': 'Nmt', 'cs_V1fonly': 'Vf', 'r2_V2only': 'V1o', 'r1_S': 'S', 'r1_N': 'N',
            'r2_Nplus': 'Np', 'r2_V2mixf': 'Vx', 'cap_best': 'Cb', 'cap_mlp64x2': 'M64', 'cap_mlp32x2': 'M32',
            'cap_res1024x4': 'Rr'}
    with open(O / 'played_out_judge_networks.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['checkpoint', 'network', 'recipe_or_size', 'elo', 'regret_played_out', 'move_diff_error_played_out',
                    'rank_corr_played_out', 'pairs_right_played_out', 'regret_network_reference', 'agreement_network_reference'])
        for ck in tv['point']['T1']:
            c, s = ck.split(':')[-1].rsplit('_s', 1)
            net = (code[c] + ('0' if c in ('cap_mlp64x2', 'cap_mlp32x2') else '') + s) if c in code else ''
            if c in ('cap_mlp64x2', 'cap_mlp32x2'):
                net = {'cap_mlp64x2': 'M640', 'cap_mlp32x2': 'M320'}[c]
            e = elo_rows.get(net, {}).get('elo', '')
            vals = [tv['point'][k].get(ck) for k in ('T1', 'T2', 'T3', 'T4', 'R1loss', 'R1agree')]
            w.writerow([ck.split(':')[-1], net, RECIPE.get(c, c), e] +
                       ['' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.6g}' for v in vals])

    # ---------------- summary json ----------------
    out = {'source': 'pipeline/analysis/why_deeper (truth_validity.py, b1_analyze.py, b3_truth.py, b_existing.py, '
                     't1_followup.py, newnet_r1.py), exported by export_followup.py',
           'decisions': tv['n_decisions'], 'games_of_the_decisions': tv['n_games'], 'playouts_per_candidate': 32,
           'playouts_total': 4276512, 'candidates': 133641, 'judge_cost_core_hours': 253,
           'spearman': {METRIC[k]: {lv: tv['levels'][k][key] for lv, key in
                                    (('all_40', 'all'), ('without_weak_30', 'noS'), ('between_recipes', 'cfg'),
                                     ('within_recipes', 'within'))} for k in ('T1', 'T2', 'T3', 'T4', 'T5', 'R1loss', 'R1agree')},
           'cross_size': {CROSS[g]: {'measured_elo': tv['cross']['T1'][g]['elo'],
                                      'played_out_x1e3': {q: tv['cross']['T1'][g][q] * 1e3 for q in ('pt', 'lo', 'hi')},
                                      'played_out_as_elo': tv['calib']['T1']['pred_delta'][g],
                                      'played_out_rule_b': RULE[tv['cross']['T1'][g]['ruleB']],
                                      'network_ref_x1e3': {q: tv['cross']['R1loss'][g][q] * 1e3 for q in ('pt', 'lo', 'hi')},
                                      'network_ref_as_elo': tv['calib']['R1loss']['pred_delta'][g],
                                      'network_ref_rule_b': RULE[tv['cross']['R1loss'][g]['ruleB']]} for g in CROSS},
           'training_length_games': {B1G[k]: {q: b1[k][q] for q in ('games', 'score', 'elo', 'lo', 'hi', 'lo2', 'hi2') if q in b1[k]}
                                     for k in B1G},
           'training_length_pairs': {' minus '.join(SHORT.get(g, g) for g in k.split(' − ')): pr[k] for k in pr},
           'noise': {q: nz[q] for q in ('cand_se_median', 'gap_median', 'gap_q', 'gap_se_median', 'frac_gap_gt_2se', 'frac_gap_zero')}}
    (O / 'followup_summary.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float) + '\n')
    print('wrote', [p.name for p in O.glob('*') if p.name in ('played_out_judge.md', 'training_length.md', 'reference_bias.md',
                                                              'played_out_judge_networks.csv', 'followup_summary.json')])


if __name__ == '__main__':
    main()
