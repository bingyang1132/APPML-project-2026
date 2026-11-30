"""Create five PowerPoint-ready metric/strength figures from exported final results.

Run from any directory with Python, matplotlib, and numpy installed:
    python pipeline/analysis/final_scale/make_presentation_figures.py

Reads only committed exports in results/final/. It does not retrain models or run games.
Writes 300-dpi PNG and vector SVG pairs to results/final/figures/presentation/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results" / "final"
OUT = RESULTS / "figures" / "presentation"

# Stable recipe colours, reused unchanged across all three network scatterplots.
RECIPES = {
    "Weak 579k": "#D55E00",
    "Weak full": "#E69F00",
    "Strong 579k": "#0072B2",
    "Strong full": "#56B4E9",
    "Strong full + strong 579k": "#332288",
    "Self-play light 579k": "#009E73",
    "Self-play full 579k": "#44AA99",
    "Strong full + self-play 579k": "#AA4499",
}
INK = "#202124"
MUTED = "#5F6368"
GRID = "#E5E7EB"


def load_rows():
    with (RESULTS / "network_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            if key not in ("network", "recipe", "seed"):
                row[key] = float(value)
    return rows


def load_summary():
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


def style_ax(ax):
    ax.set_facecolor("white")
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=13, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AEB4BB")


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, extra in (("png", {"dpi": 300}), ("svg", {})):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **extra)
    plt.close(fig)


def rho_label(summary, metric):
    # The report's offline-metric correlations are oriented so higher always means better.
    between = summary["validity"][metric]["cfg"]
    within = summary["validity"][metric]["within"]
    return (f"Between recipes ρ={between[0]:+.2f} [{between[1]:+.2f}, {between[2]:+.2f}]\n"
            f"Within recipes ρ={within[0]:+.2f} [{within[1]:+.2f}, {within[2]:+.2f}]")


def scatter_metric(rows, summary, metric, ylabel, stem, invert_y=False):
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
    for recipe, color in RECIPES.items():
        pts = [r for r in rows if r["recipe"] == recipe]
        if not pts:
            continue
        ax.scatter([r["elo"] for r in pts], [r[metric] for r in pts],
                   s=76, alpha=0.88, color=color, edgecolor="white", linewidth=0.8,
                   label=recipe, zorder=3)
        # Larger diamond denotes the five-seed recipe mean, not an additional observation.
        ax.scatter(np.mean([r["elo"] for r in pts]), np.mean([r[metric] for r in pts]),
                   s=185, marker="D", color=color, edgecolor="white", linewidth=1.6, zorder=4)
    style_ax(ax)
    ax.set_xlabel("Playing strength (Elo)", fontsize=17, color=INK, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=17, color=INK, labelpad=10)
    if invert_y:
        ax.invert_yaxis()
    ax.text(0.02, 0.97, rho_label(summary, metric), transform=ax.transAxes,
            va="top", ha="left", fontsize=14, color=INK,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "white", "edgecolor": GRID, "alpha": 0.96})
    ax.legend(title="Training recipe", ncol=2, fontsize=11, title_fontsize=12,
              frameon=False, loc="lower right")
    save(fig, stem)


def correlation_comparison(summary):
    # Published bootstrap intervals for recipe-centred within correlations and recipe-mean correlations.
    metrics = [
        ("AUC", "A_Nm_auc"),
        ("Log-loss", "A_Nm_logloss"),
        ("Brier", "A_Nm_brier"),
        ("Calibration error", "A_Nm_ece"),
        ("Choice agreement", "C_R1_agree"),
        ("Per-move regret", "C_R1_loss"),
    ]
    labels = [m[0] for m in metrics]
    between = np.array([summary["validity"][key]["cfg"] for _, key in metrics])
    within = np.array([summary["validity"][key]["within"] for _, key in metrics])
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(13, 7.2), layout="constrained")
    style_ax(ax)
    # Keep a uniform signed convention: positive rho means metric points toward higher Elo.
    for vals, offset, color, label in ((between, -width / 2, "#2878B5", "Between recipes (8 means)"),
                                       (within, width / 2, "#E07A2D", "Within recipes (40, recipe-centred)")):
        y = vals[:, 0]
        low = y - vals[:, 1]
        high = vals[:, 2] - y
        bars = ax.bar(x + offset, y, width, color=color, label=label, zorder=3)
        ax.errorbar(x + offset, y, yerr=np.vstack([low, high]), fmt="none", ecolor=INK,
                    capsize=4, linewidth=1.4, zorder=4)
        for bar, value in zip(bars, y):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    value + (0.035 if value >= 0 else -0.07), f"{value:+.2f}",
                    ha="center", va="bottom" if value >= 0 else "top", fontsize=10, color=INK)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_ylim(-0.75, 1.15)
    ax.set_xticks(x, labels, fontsize=12)
    ax.set_ylabel("Spearman correlation with Elo (ρ; higher = better)", fontsize=16, color=INK)
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    save(fig, "metric_correlation_comparison")


def architecture_comparison():
    # Predictions, intervals, measurements and measurement CIs transcribed from results/final/capacity.md.
    # Each architecture was compared with the standard 512x2 network trained on the same data.
    data = [
        ("MLP 128×2\n(3 epochs)", 12, (-32, 56), -1, (-31, 29), 24, (2, 46)),
        ("MLP 64×2", 12, (-54, 78), -4, (-57, 48), 42, (18, 66)),
        ("MLP 32×2", 8, (-57, 72), -19, (-72, 34), 46, (23, 69)),
        ("Residual MLP\n1024×4", -21, (-74, 33), -15, (-51, 20), 25, (-1, 52)),
    ]
    labels = [r[0] for r in data]
    methods = [
        ("Predicted by held-out log-loss", "#2878B5", 1),
        ("Predicted by per-move regret", "#009E73", 3),
        ("Measured in games", "#D55E00", 5),
    ]
    x = np.arange(len(data))
    width = 0.24
    fig, ax = plt.subplots(figsize=(13, 7.2), layout="constrained")
    style_ax(ax)
    for j, (name, color, col) in enumerate(methods):
        values = np.array([r[col] for r in data], dtype=float)
        intervals = [r[col + 1] for r in data]
        lower = np.array([v - lo for v, (lo, hi) in zip(values, intervals)])
        upper = np.array([hi - v for v, (lo, hi) in zip(values, intervals)])
        positions = x + (j - 1) * width
        ax.bar(positions, values, width, color=color, label=name, zorder=3)
        ax.errorbar(positions, values, yerr=np.vstack([lower, upper]), fmt="none", ecolor=INK,
                    capsize=4, linewidth=1.4, zorder=4)
        for xpos, value in zip(positions, values):
            ax.annotate(f"{value:+.0f}", (xpos, value), xytext=(0, 5 if value >= 0 else -13),
                        textcoords="offset points", ha="center", fontsize=11, color=INK)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x, labels, fontsize=12)
    ax.set_ylabel("Elo improvement vs same-data 512×2 baseline", fontsize=16, color=INK)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    save(fig, "architecture_predicted_vs_actual")


def main():
    rows = load_rows()
    summary = load_summary()
    scatter_metric(rows, summary, "A_Nm_auc", "AUC on strong-heuristic held-out set",
                   "auc_vs_elo")
    scatter_metric(rows, summary, "A_Nm_logloss", "Log-loss on strong-heuristic held-out set (lower is better)",
                   "logloss_vs_elo", invert_y=True)
    scatter_metric(rows, summary, "C_R1_loss", "Per-move regret (win probability per decision; lower is better)",
                   "per_move_regret_vs_elo", invert_y=True)
    correlation_comparison(summary)
    architecture_comparison()
    print(f"Wrote five PNG/SVG pairs to {OUT}")


if __name__ == "__main__":
    main()
