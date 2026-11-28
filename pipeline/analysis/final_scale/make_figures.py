"""Draw the three figures of the README from the exported tables in results/final/ (no lab data needed).

    python pipeline/analysis/final_scale/make_figures.py      # writes results/final/figures/*.png

Inputs: results/final/network_metrics.csv (40 standard-size networks: Elo and every cheap metric) and
results/final/summary.json (correlations and the capacity predictions), both written by export_tables.py.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RES = REPO / 'results' / 'final'
OUT = RES / 'figures'

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
GROUPS = [  # (label, colour, marker, recipes)
    ('weak-heuristic games', '#f47230', 'o', ['Weak 579k', 'Weak full']),
    ('strong-heuristic games', '#257de0', 's', ['Strong 579k', 'Strong full', 'Strong full + strong 579k']),
    ('includes value-network self-play', '#00b894', 'D',
     ['Self-play light 579k', 'Self-play full 579k', 'Strong full + self-play 579k']),
]


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load():
    rows = list(csv.DictReader(open(RES / 'network_metrics.csv')))
    for r in rows:
        for k in r:
            if k not in ('network', 'recipe', 'seed'):
                r[k] = float(r[k])
    return rows, json.loads((RES / 'summary.json').read_text())


def fig_between(rows, summ):
    panels = [('A_Nm_logloss', 'log-loss on the strong-heuristic\nheld-out set (lower = better)'),
              ('A_S_logloss', 'log-loss on the weak-heuristic\nheld-out set (lower = better)'),
              ('C_R1_loss', 'per-move regret, win probability\nper decision (lower = better)')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (m, lab) in zip(axes, panels):
        style(ax)
        for gl, col, mk, recs in GROUPS:
            for rec in recs:
                pts = [r for r in rows if r['recipe'] == rec]
                x = np.array([r['elo'] for r in pts]); y = np.array([r[m] for r in pts])
                ax.scatter(x, y, s=22, color=col, marker=mk, alpha=0.45, linewidths=0)
                ax.scatter(x.mean(), y.mean(), s=90, color=col, marker=mk, edgecolors='white', linewidths=2,
                           label=gl if rec == recs[0] else None, zorder=3)
        sp = summ['validity'][m]['cfg']
        ax.set_title(f'between recipes: rank corr. {sp[0]:+.2f} [{sp[1]:+.2f}, {sp[2]:+.2f}]', fontsize=10,
                     color=TEXT, loc='left')
        ax.set_xlabel('Elo (strong heuristic player = 0)', fontsize=9, color=TEXT2)
        ax.set_ylabel(lab, fontsize=9, color=TEXT2)
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper right', labelcolor=TEXT)
    fig.suptitle('Held-out log-loss ranks the recipes right or backwards depending on whose games it is computed on',
                 fontsize=11, color=TEXT, x=0.01, ha='left')
    fig.text(0.01, -0.02, 'Small marks: the 40 standard-size networks; large marks: recipe means (5 networks each). '
             'Correlations are signed so that + means the metric points the right way.', fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig1_between_recipes.png', dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_within(rows, summ):
    panels = [('A_Nm_logloss', 'log-loss, strong-heuristic held-out set'), ('C_R1_loss', 'per-move regret')]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, (m, lab) in zip(axes, panels):
        style(ax)
        for gl, col, mk, recs in GROUPS:
            xs, ys = [], []
            for rec in recs:
                pts = [r for r in rows if r['recipe'] == rec]
                x = np.array([r['elo'] for r in pts]); y = np.array([r[m] for r in pts])
                xs += list(x - x.mean()); ys += list(y - y.mean())
            ax.scatter(xs, ys, s=60, color=col, marker=mk, edgecolors='white', linewidths=1.5, label=gl)
        ax.axhline(0, color=TEXT2, linewidth=0.8); ax.axvline(0, color=TEXT2, linewidth=0.8)
        sp = summ['validity'][m]['within']
        ax.set_title(f'{lab}\nwithin recipes: rank corr. {sp[0]:+.2f} [{sp[1]:+.2f}, {sp[2]:+.2f}]', fontsize=10,
                     color=TEXT, loc='left')
        ax.set_xlabel('Elo minus the recipe mean', fontsize=9, color=TEXT2)
        ax.set_ylabel('metric minus the recipe mean\n(lower = better)', fontsize=9, color=TEXT2)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
    axes[1].legend(frameon=False, fontsize=8.5, loc='upper right', labelcolor=TEXT)
    fig.suptitle('Among the five networks of one recipe, only the move-choice metric follows playing strength',
                 fontsize=11, color=TEXT, x=0.01, ha='left')
    fig.text(0.01, -0.02, 'Each point is one of the 40 standard-size networks after subtracting its recipe\'s mean '
             'Elo and mean metric. A metric that tracks strength gives a falling cloud.', fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig2_within_recipes.png', dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_capacity(summ):
    names = ['MLP 128x2 (3 epochs)', 'MLP 64x2', 'MLP 32x2', 'Residual MLP 1024x4']
    shown = ['128x2 (5 seeds)', '64x2 (1 seed)', '32x2 (1 seed)', 'residual 1024x4\n(3 seeds, larger)']
    cap = summ['capacity']
    fig, ax = plt.subplots(figsize=(8, 3.8))
    style(ax)
    y = np.arange(len(names))[::-1]
    for i, n in enumerate(names):
        m = cap[n]['measured']
        ax.plot([m[1], m[2]], [y[i], y[i]], color='#257de0', linewidth=2, solid_capstyle='round')
        ax.scatter(m[0], y[i], s=80, color='#257de0', marker='o', edgecolors='white', linewidths=2, zorder=3,
                   label='measured in games [95%]' if i == 0 else None)
        ax.scatter(cap[n]['pred_logloss'], y[i] + 0.22, s=70, color='#f47230', marker='^', edgecolors='white',
                   linewidths=1.5, zorder=3, label='predicted by held-out log-loss' if i == 0 else None)
        ax.scatter(cap[n]['pred_regret'], y[i] - 0.22, s=70, color='#00b894', marker='v', edgecolors='white',
                   linewidths=1.5, zorder=3, label='predicted by per-move regret' if i == 0 else None)
    ax.axvline(0, color=TEXT2, linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(shown, fontsize=9, color=TEXT)
    ax.set_xlabel('Elo difference to the standard-size (512x2) networks trained on the same data', fontsize=9,
                  color=TEXT2)
    ax.legend(frameon=False, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=3,
              labelcolor=TEXT)
    ax.set_title('Changing the network size: both metrics underestimate the smaller networks, and regret gets the '
                 'sign wrong', fontsize=10.5, color=TEXT, loc='left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig3_network_size.png', dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summ = load()
    fig_between(rows, summ)
    fig_within(rows, summ)
    fig_capacity(summ)
    print('wrote', sorted(p.name for p in OUT.iterdir()))


if __name__ == '__main__':
    main()
