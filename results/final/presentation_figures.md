# Presentation charts: metric/strength comparison

The reproducible script `pipeline/analysis/final_scale/make_presentation_figures.py` creates seven presentation-ready figures. It reads only committed final results and writes 300-dpi PNGs plus vector SVGs to `results/final/figures/presentation/`:

```bash
python pipeline/analysis/final_scale/make_presentation_figures.py
```

Dependencies: Python 3, Matplotlib, and NumPy. No training or game simulations are invoked. Recipe colors are fixed in the script and reused for all scatter plots. All figures use a white background and the existing presentation palette.

## Figures, sources, and takeaways

1. **AUC vs. Elo** — source: `network_metrics.csv`; reported correlations and intervals: `summary.json`. AUC aligns closely with recipe-level strength, but within-recipe prediction is much less certain.
2. **Log-loss vs. Elo** — source: `network_metrics.csv`; correlations: `summary.json`. Strong-heuristic held-out log-loss has a strong between-recipe relationship (+0.98), while within-recipe correlation is weak (+0.11).
3. **Per-move regret vs. Elo** — source: `network_metrics.csv`; correlations: `summary.json`. Regret is strongly associated with recipe-level Elo (+0.95) and has a substantially stronger within-recipe association (+0.57).
4. **Metric correlation comparison** — source: `summary.json` (correlations and bootstrap intervals, exported from the final analysis and documented in `metric_validity.md`). Correlation signs follow the repository's reported convention.
5. **Architecture comparison** — source: `capacity.md` (also summarized in `summary.json`). Bars compare existing log-loss and regret predictions with observed Elo improvement; no new model evaluations are performed.
6. **Effect of held-out dataset on metric reliability** (`heldout_logloss_reliability`) — source: `summary.json` (`validity.*.cfg`) and `metric_validity.md`. Bars show the reported between-recipe Spearman correlations of log-loss with Elo on the strong-heuristic set (+0.98), weak-heuristic set (−0.95), four-set equal-weight combination (+0.33), and each network's own training-pool held-out set (+1.00). The zero line makes the reversal and variation across evaluation conditions explicit. Values and signs are read directly from the exported analysis rather than recomputed or reoriented.
7. **Pairwise ranking accuracy of cheap metrics** (`pairwise_metric_ranking_accuracy`) — source: `network_metrics.csv`, using the metrics documented in `metric_validity.md`. For every metric, the script compares all available network pairs within each recipe (no cross-recipe pairs), applying the metric's natural direction (lower for losses/errors/regrets; higher for AUC, agreement, consistency, and Kendall τ). Exact metric ties receive half credit. Accuracy is pooled over the observed same-recipe pairs and shown against 50% chance. Blue bars are traditional classification metrics; green bars are decision-based metrics. This metric-level accuracy is computed directly from committed observations and is distinct from a network-level accuracy or a new experiment.

The first three scatter plots show the 40 standard-size networks, with a larger diamond for each recipe mean. Correlation annotations show the reported between-recipe and recipe-centred within-recipe results. The combined message is that offline metrics are useful for preliminary selection, but rankings depend on evaluation conditions and remain imperfect; they do not replace gameplay simulations.
