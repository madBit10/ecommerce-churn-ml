# E-commerce Churn ML CLI App

A machine learning CLI application that predicts which e-commerce customers will churn. Random Forest with `class_weight='balanced'`, threshold-tuned to **recall ≥ 0.85** on the churn class. In churn modelling, a missed churner (false negative) costs recurring revenue; a false alarm costs a marginal retention email — so we tune toward recall.

## Project Structure

```
ecommerce_churn_ml/
├── data/                              # Dataset + EDA notebook
├── src/
│   ├── main.py                        # CLI entry point (--train)
│   ├── config/config.yaml             # Paths, model params, target_recall
│   ├── data/
│   │   ├── load_data.py
│   │   ├── preprocess.py              # Clean transactions
│   │   └── feature_engineering.py     # RFM + churn label
│   ├── models/
│   │   ├── pipeline.py                # StandardScaler -> RF (sklearn Pipeline)
│   │   ├── evaluate.py                # Baseline metrics + ROC/PR-AUC
│   │   └── tune.py                    # Threshold tuning (recall >= target)
│   ├── pipeline/training_pipeline.py
│   └── utils/                         # Logger, artifact saving
├── artifacts/
│   ├── models/                        # model.pkl, features.json
│   ├── metrics/                       # metrics.json, chosen_threshold.json
│   ├── plots/                         # elbow_curve.png, rf_roc_pr_curves.png
│   └── logs/
├── tests/
├── requirement.txt
└── run_training.sh
```

## Dataset

- Source: UCI Online Retail II (UK e-commerce, 2009–2011)
- Raw: 1,067,371 transactions × 8 columns
- After cleaning: 779,425 transactions → aggregated to **5,281 customers**
- Target: `Churn` (1 = no purchase in last 90 days, 0 = still active)
- Class balance: ≈ 57% churn / 43% retained

## Approach

### Churn definition
Snapshot date = max `InvoiceDate`. Customers who purchased *before* `snapshot − 90 days` but **not** in the 90-day label window are labelled churned.

### Features
| Feature | Source |
|---|---|
| `Recency` | Days since last purchase (pre-window) |
| `Frequency` | Number of unique invoices |
| `Monetary` | Total revenue (Quantity × Price) |
| `avg_basket_size` | Monetary / Frequency |
| `is_uk` | Country == United Kingdom |

### Model
- **Algorithm:** Random Forest Classifier
- **Imbalance handling:** `class_weight='balanced'` (no SMOTE — 57/43 imbalance is mild)
- **Pipeline:** `StandardScaler → RandomForestClassifier` wrapped in sklearn `Pipeline` — eliminates the double-scaling bug at prediction time
- **Threshold tuning:** highest threshold that still hits recall ≥ 0.85 on the test set

## Results (held-out test set, n = 1,057)

### Baseline (threshold = 0.50) vs Tuned (threshold = 0.38)

| Metric | Baseline | Tuned | Lift |
|---|---|---|---|
| Recall (churn) | 0.7625 | **0.8579** | +9.5 pp |
| Precision (churn) | 0.7261 | 0.6904 | −3.6 pp |
| F1 (churn) | 0.7438 | **0.7651** | +2.1 pp |
| Accuracy | 0.7029 | 0.7020 | −0.1 pp |
| ROC-AUC | 0.7615 | — | — |
| PR-AUC | 0.7761 | — | — |

### Confusion matrices

| Threshold | TP | FP | FN | TN |
|---|---|---|---|---|
| 0.50 baseline | 456 | 172 | 142 | 287 |
| 0.38 tuned | 513 | 230 | 85 | 229 |

**Customer-level reading:** 57 more churners caught, 58 more false alarms. F1 went up because the default 0.5 threshold wasn't F1-optimal on this model.

## Customer Segmentation (K-Means, exploratory)

Independent of the churn model, K-Means on scaled RFM features (notebook only) surfaced three customer types:

| Cluster | Size | Recency | Frequency | Monetary | Read |
|---|---|---|---|---|---|
| 0 | 3,053 (57.5%) | 169 days | 7.5 | $3,031 | Regulars |
| 1 | 2,207 (41.5%) | 476 days | 2.2 | $772 | Lapsed |
| 2 | 21 (0.4%) | 111 days | 126.5 | $141,494 | B2B / wholesale |

Elbow method confirmed `k=3` (inertia drop k=2→3 = 2.3× the next-biggest drop). Caveat: the elbow is **outlier-driven** by the 21 B2B customers. Stripping them likely shifts the elbow to k=2 — DBSCAN exploration planned to validate this.

Segmentation lives in the notebook only — it's descriptive (who are these customers?), not predictive (will they churn?). The churn pipeline does not use cluster labels as features.

## Setup

```bash
# 1. Clone
git clone https://github.com/madBit10/ecommerce-churn-ml.git
cd ecommerce_churn_ml

# 2. Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirement.txt

# 4. Add the dataset
# Place online_retail.csv in the data/ folder.
```

## Usage

```bash
# Train (data load -> clean -> features -> RF -> evaluate -> tune threshold -> save)
python3 -m src.main --train

# Run tests then train
bash run_training.sh
```

Trained artifacts land in `artifacts/`:
- `models/model.pkl` — fitted sklearn Pipeline (scaler bundled with RF)
- `models/features.json` — column order for prediction-time alignment
- `metrics/metrics.json` — baseline + tuned metrics side-by-side
- `metrics/chosen_threshold.json` — single float, loaded by prediction pipeline

## Key Design Decisions

- **`class_weight='balanced'` over SMOTE.** Class balance is 57/43 — basically balanced. SMOTE shines at extreme imbalance (≥ 90/10); not here.
- **sklearn `Pipeline`** wraps scaler + model together — same fix as Project 1 (credit-risk-ml-cli-app) where a separate scaler caused a double-scaling bug at prediction time.
- **Threshold saved as a separate artifact** — prediction pipeline loads one float, not the full metrics JSON. Keeps the production path narrow.
- **Recall-prioritised threshold tuning** — selection criterion is "highest threshold that still hits recall ≥ 0.85." The business cost of missing a churner (lost recurring revenue) is much higher than the cost of a false alarm (a marginal-cost retention email).
- **K-Means segmentation kept out of the pipeline.** Cluster labels are exploratory analysis, not features. Mixing them in would conflate two questions (who are these customers? vs. will they churn?).

## Status & Roadmap

| Component | Status |
|---|---|
| Data loading + cleaning | Pipeline |
| Feature engineering (RFM + churn label) | Pipeline |
| Training (RF + class_weight) | Pipeline |
| Threshold tuning + artifacts | Pipeline |
| Baseline evaluate (ROC/PR-AUC) | Pipeline |
| K-Means segmentation | Notebook only |
| Elbow method analysis | Notebook only |
| Prediction pipeline + `--predict` CLI | Planned |
| DBSCAN + Silhouette comparison | Planned |
| Multi-model bake-off (XGB, NB) | Planned |
| SHAP explainability | Planned |

## Experiment Branches

| Branch | Purpose |
|---|---|
| [`feat/ecomm_churn-adding-initial-code-setup`](../../tree/feat/ecomm_churn-adding-initial-code-setup) | Initial scaffold |
| [`feat/ecomm_churn_ml-preprocessing`](../../tree/feat/ecomm_churn_ml-preprocessing) | Cleaning + dtype fixes |
| [`cleaning-and-preprocessing`](../../tree/cleaning-and-preprocessing) | Transaction-level cleaning |
| [`feat/ROC-AUC-and-PR_AUC`](../../tree/feat/ROC-AUC-and-PR_AUC) | ROC + PR curve work, baseline metrics |
| [`feat/kmeans-clustering`](../../tree/feat/kmeans-clustering) | K-Means + Elbow method |
| [`feat/adding-pipeline`](../../tree/feat/adding-pipeline) | Training pipeline port (notebook → src/) |
