# Presentation charts: metric/strength comparison

The reproducible script `pipeline/analysis/final_scale/make_presentation_figures.py` creates five presentation-ready figures. It reads only the committed final results and writes 300-dpi PNGs plus vector SVGs to `results/final/figures/presentation/`:

```bash
python pipeline/analysis/final_scale/make_presentation_figures.py
```

Dependencies: Python 3, Matplotlib, and NumPy. No training or game simulations are invoked. Recipe colors are fixed in the script and reused for all scatter plots. Architecture-comparison predictions, prediction intervals, and measured Elo intervals come from `capacity.md`.

## Figures, sources, and takeaways

1. **AUC vs. Elo** — source: `network_metrics.csv`; reported correlations and intervals: `summary.json`. AUC aligns very closely with recipe-level strength (Spearman ρ = +0.98), but its within-recipe association is modest and uncertain (+0.20; 95% interval −0.23 to +0.53). Good classification ranking across recipes does not reliably distinguish seeds of the same recipe.
2. **Log-loss vs. Elo** — source: `network_metrics.csv`; correlations: `summary.json`. Strong-heuristic held-out log-loss has a strong between-recipe relationship (+0.98), while within-recipe correlation is weak (+0.11; interval −0.32 to +0.41). The plotted log-loss axis is reversed so lower loss appears higher.
3. **Per-move regret vs. Elo** — source: `network_metrics.csv`; correlations: `summary.json`. Regret is strongly associated with recipe-level Elo (+0.95) and has a substantially stronger within-recipe relationship (+0.57; interval +0.12 to +0.82) than AUC or log-loss. The regret axis is reversed because lower regret is better.
4. **Metric correlation comparison** — source: `summary.json` (correlations and bootstrap intervals, exported from the final analysis and documented in `metric_validity.md`). All correlations are oriented so positive means the metric points toward higher Elo. Recipe-mean correlations are uniformly high for the selected held-out and decision-level measures, but within recipes per-move regret (+0.57) and choice agreement (+0.59) are more informative than AUC (+0.20) and log-loss (+0.11).
5. **Architecture comparison** — source: `capacity.md` (also summarized in `summary.json`). Bars compare the existing log-loss and regret predictions with observed Elo improvement; error bars show the reported prediction intervals and measured 95% intervals. For the three smaller MLPs, actual improvements (+24, +42, +46 Elo) exceed the predictions; regret predicts negative changes for all three. The residual MLP's measured interval spans zero, so its result is inconclusive.

The first three scatter plots show the 40 standard-size networks, with a larger diamond for each recipe mean. Correlation annotations show the reported between-recipe and recipe-centred within-recipe Spearman results and their 95% intervals. These are associations, not causal estimates.
