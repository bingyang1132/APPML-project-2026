"""Create seven PowerPoint-ready metric/strength figures from exported final results.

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
    # Correlations retain the direction reported in the repository's analysis.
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


def heldout_logloss_reliability(summary):
    """Plot the reported between-recipe rho for each committed held-out log-loss set."""
    datasets = [
        ("Strong-heuristic\nheld-out", "A_Nm_logloss"),
        ("Weak-heuristic\nheld-out", "A_S_logloss"),
        ("Four-set equal-weight\ncombined", "A_M4_logloss"),
        ("Own training-pool\nheld-out", "A_own_logloss"),
    ]
    labels = [label for label, _ in datasets]
    values = np.array([summary["validity"][key]["cfg"][0] for _, key in datasets], dtype=float)
    colors = ["#2878B5" if value >= 0 else "#D55E00" for value in values]
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout="constrained")
    style_ax(ax)
    bars = ax.bar(np.arange(len(values)), values, color=colors, width=0.68, zorder=3)
    ax.axhline(0, color=INK, linewidth=1.5, zorder=4)
    for bar, value in zip(bars, values):
        offset = 0.035 if value >= 0 else -0.035
        ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.2f}",
                ha="center", va="bottom" if value >= 0 else "top", fontsize=16,
                fontweight="bold", color=INK)
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=13)
    ax.set_ylim(-1.18, 1.16)
    ax.set_ylabel("Between-recipe Spearman ρ with Elo", fontsize=17, color=INK, labelpad=10)
    ax.set_title("Log-loss can look predictive—or reverse—across evaluation sets",
                 fontsize=19, color=INK, pad=15)
    save(fig, "heldout_logloss_reliability")


# Each value is the metric's raw direction as defined by its meaning: lower is better
# for loss/error/regret measures; higher is better for agreement, consistency, and tau.
PAIRWISE_METRICS = [
    ("Strong-set log-loss", "A_Nm_logloss", False, "classification"),
    ("Strong-set AUC", "A_Nm_auc", True, "classification"),
    ("Strong-set Brier", "A_Nm_brier", False, "classification"),
    ("Strong-set ECE", "A_Nm_ece", False, "classification"),
    ("Weak-set log-loss", "A_S_logloss", False, "classification"),
    ("Four-set log-loss", "A_M4_logloss", False, "classification"),
    ("Four-set AUC", "A_M4_auc", True, "classification"),
    ("Four-set Brier", "A_M4_brier", False, "classification"),
    ("Four-set ECE", "A_M4_ece", False, "classification"),
    ("Own-pool log-loss", "A_own_logloss", False, "classification"),
    ("Two-seat consistency", "B_seat", True, "decision"),
    ("Game-result log-loss", "B_gll", False, "decision"),
    ("Choice stability", "B_stab", True, "decision"),
    ("Reference-choice agreement", "C_R1_agree", True, "decision"),
    ("Regret (strong ensemble)", "C_R1_loss", False, "decision"),
    ("Regret (independent ensemble)", "C_R2_loss", False, "decision"),
    ("Candidate-order Kendall τ", "C_R1_kt", True, "decision"),
    ("Regret (independent ref. A)", "C_R3_loss", False, "decision"),
    ("Regret (independent ref. B)", "C_R4_loss", False, "decision"),
    ("Regret (population ref.)", "C_R5_loss", False, "decision"),
]


def pairwise_ranking_accuracy(rows):
    """Compute pooled within-recipe pair accuracy from the 40 exported network rows.

    Tied metric values receive half credit. Loss/error/regret metrics are explicitly
    reversed so that lower (better) scores predict higher Elo. No pairs cross recipes.
    """
    recipes = {}
    for row in rows:
        recipes.setdefault(row["recipe"], []).append(row)
    results = []
    for label, column, higher_is_better, group in PAIRWISE_METRICS:
        correct = total = 0.0
        for members in recipes.values():
            for i, first in enumerate(members):
                for second in members[i + 1:]:
                    elo_delta = first["elo"] - second["elo"]
                    metric_delta = first[column] - second[column]
                    if elo_delta == 0 or metric_delta == 0:
                        if metric_delta == 0:
                            correct += 0.5
                        total += 1
                        continue
                    agrees = (metric_delta > 0) == (elo_delta > 0)
                    correct += float(agrees if higher_is_better else not agrees)
                    total += 1
        if total == 0:
            raise ValueError(f"No within-recipe network pairs available for {label}")
        results.append((label, correct / total, group))
    return results


def pairwise_metric_accuracy(rows):
    results = pairwise_ranking_accuracy(rows)
    labels = [row[0] for row in results]
    values = np.array([row[1] for row in results], dtype=float)
    groups = [row[2] for row in results]
    colors = ["#2878B5" if group == "classification" else "#009E73" for group in groups]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(13.2, 10.2), layout="constrained")
    style_ax(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.barh(y, values, color=colors, height=0.72, zorder=3)
    ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1.8, zorder=4)
    for ypos, value in zip(y, values):
        ax.text(value + 0.012, ypos, f"{value:.0%}", va="center", ha="left",
                fontsize=12, color=INK, fontweight="bold")
    ax.set_yticks(y, labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Within-recipe pairwise ranking accuracy", fontsize=16, color=INK, labelpad=10)
    ax.set_title("Cheap metrics rank some same-recipe pairs—but not all",
                 fontsize=19, color=INK, pad=15)
    ax.text(0.5, 1.015, "Dashed line = chance (50%)   •   Blue = classification   •   Green = decision-based",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=12, color=MUTED)
    save(fig, "pairwise_metric_ranking_accuracy")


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
    heldout_logloss_reliability(summary)
    pairwise_metric_accuracy(rows)
    print(f"Wrote seven PNG/SVG pairs to {OUT}")


if __name__ == "__main__":
    main()
