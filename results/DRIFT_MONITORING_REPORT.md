# Drift Monitoring Report

**Generated:** 2026-12-02T14:57:19.274281+00:00
**Comparison:** Held-out batch (`1409` rows) vs. training split (`4929` rows)

## Summary

| Dimension | Value | Status |
|---|---|---|
| Overall Drift Detected | `True` | **DRIFT DETECTED** |
| Reference Rows (Train) | `4929` | Baseline |
| Evaluation Rows | `1409` | Monitored batch |
| Drifted Features | `1` | PSI >= 0.25 or Chi2 p < 0.05 |
| Prediction Drift (Mean Shift) | `0.0004` | Threshold: 0.15 |

## Numerical Feature PSI

| Feature | PSI | Status |
|---|---|---|
| `MonthlyCharges` | 0.0142 | Stable |
| `tenure` | 0.0124 | Stable |
| `avg_charge_per_service` | 0.0123 | Stable |
| `service_adoption_count` | 0.0115 | Stable |
| `TotalCharges` | 0.0076 | Stable |
| `charge_to_tenure_ratio` | 0.0071 | Stable |
| `charges_gap` | 0.0012 | Stable |
| `has_protection_bundle` | 0.0000 | Stable |
| `is_auto_pay` | 0.0000 | Stable |
| `m2m_and_fiber` | 0.0000 | Stable |

## Drifted Features

- `OnlineBackup`

## Next Steps

If feature or prediction drift exceeds configured thresholds on new production data, retrain the pipeline with `poetry run python main.py train`.
