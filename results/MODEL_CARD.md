# Model Card — Telco Customer Churn Classifier

## Model Details

- **Model Name**: `customer-churn-lgbm`
- **Task**: Binary classification (`Churn = Yes` vs `No`) on IBM Telco Customer Churn (`7,043` rows, `19` raw features + `8` domain features)
- **Architecture**: `sklearn.pipeline.Pipeline` (`FunctionTransformer(engineer_features)` → `ColumnTransformer(OneHotEncoder + StandardScaler + passthrough)` → regularized `LGBMClassifier(max_depth=4, num_leaves=15, min_child_samples=30, n_estimators=150, learning_rate=0.05)`)
- **Calibration**: Adaptive probability calibration check on the untouched validation split (`ECE = 0.0303 <= 0.05`), keeping the naturally calibrated log-loss LightGBM outputs without redundant post-hoc wrapping
- **Decision Threshold**: `0.31` (tuned on the 10% validation split to minimize asymmetric cost `FN = $200`, `FP = $50`)

## Evaluation Metrics (Held-Out Test Set, n = 1,409)

Source: [`results/metrics/production_pipeline_results.json`](metrics/production_pipeline_results.json)

| Metric | Value | Notes |
|---|---|---|
| **5-Fold CV ROC-AUC** | `0.8402 ± 0.0102` | Computed on 70% training split (`n = 4,929`) |
| **Test ROC-AUC** | `0.8415` | Gate: `>= 0.82` (PASS) |
| **Test PR-AUC** | `0.6537` | Gate: `>= 0.65` (PASS) |
| **Test F1 (at 0.31)** | `0.6240` | Precision `0.5310`, Recall `0.7567` (Gate `>= 0.70`: PASS) |
| **Brier Score** | `0.1368` | Post-training test reliability `0.001338` |
| **ECE / MCE** | `0.0243` / `0.0891` | Well-calibrated (`ECE < 0.05`) |
| **Cost-Matrix Savings** | `$44,100` | `$30,700` total cost vs `$74,800` no-model baseline |

## Fairness & Subgroup Diagnostics

Audited on `gender` and `SeniorCitizen` at the `0.31` operating threshold:

- **`gender`**: Demographic parity ratio `0.9497` (passes EEOC 4/5ths threshold `>= 0.80`), TPR disparity `0.0432`, FPR disparity `0.0300`.
- **`SeniorCitizen`**: Fails demographic parity (`0.48` ratio) and equalized-odds thresholds because senior subscribers in the Telco dataset exhibit a substantially higher observed base churn rate (~42% vs ~24% for non-seniors). Any model predicting calibrated churn risk reflects that base-rate difference; retention teams should use predictions for *supportive outreach* (discounts, onboarding help) rather than punitive actions, or exclude `SeniorCitizen` if equal selection rates are legally required.

## Limitations

- Trained on a static `7,043`-row public snapshot without temporal timestamps; production deployment requires monitoring feature and label drift on real cohorts.
- Predicts churn *propensity*, not causal treatment effect of retention offers (estimating true uplift requires randomized A/B campaign data).
