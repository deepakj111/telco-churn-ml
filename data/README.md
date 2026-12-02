# Data Layout

```
data/
├── raw/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # 7,043-row public IBM Telco Churn dataset (948 KB)
├── processed/                                 # Optional intermediate outputs (gitignored)
└── reference/                                 # Drift baseline generated from 70% training split (gitignored)
```

## Notes

- Because the raw dataset is a static `948 KB` public CSV, it is tracked directly in Git so anyone can clone and run `make test` and `make train` immediately with zero external storage credentials.
- `scripts/save_reference_data.py` builds the drift baseline from the canonical **70% training split (`4,929` rows)** matching `src/models/train.py`, so `main.py monitor` evaluates held-out or new production batches against the true training distribution.
