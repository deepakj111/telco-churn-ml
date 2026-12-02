# Tabular Model Benchmark Report

5-fold stratified cross-validation on the Telco Customer Churn dataset (`7,043` rows, `19` raw features + `8` engineered features), executed via [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py).

Source: [`results/metrics/benchmark_results.json`](metrics/benchmark_results.json)

## 5-Fold Cross-Validation Results

| Model | ROC-AUC (mean ± std) | PR-AUC | F1 (at 0.50) | Brier Score | Fit Time / Fold | Inference (ms/sample) |
|---|---|---|---|---|---|---|
| **LogisticRegression** | `0.8473 ± 0.0107` | `0.6681` | `0.5902` | `0.1341` | `0.143 s` | `0.0462 ms` |
| **RandomForest** | `0.8463 ± 0.0115` | `0.6615` | `0.5753` | `0.1348` | `0.622 s` | `0.1685 ms` |
| **HistGradientBoosting** | `0.8460 ± 0.0096` | `0.6613` | `0.5831` | `0.1349` | `0.723 s` | `0.0523 ms` |
| **LightGBM** | `0.8457 ± 0.0099` | `0.6606` | `0.5809` | `0.1352` | `0.106 s` | `0.0288 ms` |

## Statistical Comparison (Nadeau-Bengio Corrected t-Test)

Across all 6 pairwise comparisons (Bonferroni-corrected $\alpha = 0.0083$):

- **LightGBM vs. LogisticRegression**: $\Delta = -0.0015$, $p = 0.4301$, 95% CI $[-0.0097, +0.0067]$ — **not significant**
- **LightGBM vs. RandomForest**: $\Delta = -0.0005$, $p = 0.7539$, 95% CI $[-0.0083, +0.0073]$ — **not significant**
- **LightGBM vs. HistGradientBoosting**: $\Delta = -0.0002$, $p = 0.8212$, 95% CI $[-0.0046, +0.0042]$ — **not significant**

## Engineering Takeaway

On 7,043 rows with clean domain features, regularized **Logistic Regression** (`0.8473` ROC-AUC) and regularized **LightGBM** (`0.8457` ROC-AUC) are statistically indistinguishable ($p = 0.430$). That parity is the exact reason we do **not** introduce deep tabular transformers or foundation models here: model capacity is not the bottleneck on a 7k-row dataset. We serve **LightGBM** for sub-millisecond inference (`0.029 ms/sample`) and exact `TreeExplainer` SHAP attributions while retaining Logistic Regression as an interpretable benchmark baseline.
