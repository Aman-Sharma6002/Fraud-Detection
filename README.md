# Fraud Detection in Financial Transactions

Identifying suspicious/fraudulent transactions in a highly imbalanced
transaction stream, using both unsupervised anomaly detection and a
class-weighted supervised classifier. Built as an industrial/internship
project for a finance student.

## Problem Statement

Financial institutions process millions of transactions where fraud is a
tiny minority (<1%) of activity but carries a disproportionate cost. This
project builds and compares two detection strategies and produces an
alert-style ranked table suitable for a fraud-ops review dashboard.

## Dataset

A synthetically generated transaction dataset (`data/transactions.csv`,
50,000 rows) that mirrors the structure of the well-known **Kaggle "Credit
Card Fraud Detection"** dataset: anonymized PCA-style features (`V1`–`V10`),
a `Time` field, transaction `Amount`, and a binary `Class` label with a
realistic **0.4% fraud rate**.

> To use the real Kaggle dataset instead, drop `creditcard.csv` into
> `data/transactions.csv` and skip the generation cell — the rest of the
> notebook is compatible as-is (it already expects `V*`, `Amount`, `Time`,
> `Class` columns).

## Methodology

1. **EDA** — class distribution (log scale, since fraud is so rare), amount
   distribution by class, anonymized-feature distributions by class.
2. **Unsupervised anomaly detection** — Isolation Forest, trained without
   labels, useful for catching novel fraud patterns.
3. **Supervised comparison** — Random Forest with `class_weight="balanced"`
   to handle the extreme imbalance without physically resampling 50k rows.
4. **Evaluation** — Precision, Recall, F1, ROC-AUC, and **PR-AUC**
   (Precision-Recall AUC — the more informative metric when the positive
   class is this rare, since ROC-AUC can look good even with poor precision).
5. **Alert dashboard** — a ranked table + chart of the highest-risk
   transactions, the kind of output that would feed a Streamlit or Power BI
   dashboard for a fraud-ops analyst in production.

## Results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest (unsupervised) | ~0.67 | ~0.60 | ~0.63 | ~0.99 |
| Random Forest (supervised, balanced) | ~0.91 | ~0.85 | ~0.88 | ~1.00 |

See `fraud_detection.ipynb` for the full run and exact numbers (data is
randomly generated per run unless the seed is fixed, which it is here —
`RNG = 42`). As expected, the supervised model outperforms the unsupervised
baseline when labels are available, but Isolation Forest remains valuable
for catching fraud patterns that don't resemble anything seen historically.

| Plot | File |
|---|---|
| Class distribution & amount by class | `images/01_class_distribution.png` |
| Anonymized feature distributions | `images/02_feature_distributions.png` |
| ROC & Precision-Recall curves | `images/03_roc_pr_curves.png` |
| Confusion matrix | `images/04_confusion_matrix.png` |
| Alert dashboard (top 15 flagged) | `images/05_alert_dashboard.png` |

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook fraud_detection.ipynb
```

Or run the plain script version:

```bash
python fraud_detection.py
```

## Project Structure

```
fraud-detection/
├── fraud_detection.ipynb   # Main notebook (EDA -> anomaly + supervised -> evaluation)
├── fraud_detection.py      # Same pipeline as a plain script
├── data/
│   └── transactions.csv    # Generated dataset
├── images/                 # Saved charts
└── README.md
```

## Possible Extensions

- Swap in the real Kaggle credit card fraud dataset for production-grade validation.
- Add an autoencoder-based anomaly detector (reconstruction error as the fraud score) if TensorFlow/PyTorch is available.
- Wrap the scoring pipeline in a small Streamlit app for a live alert dashboard.
- Add cost-sensitive thresholding — false positives (blocking a legitimate customer) and false negatives (missed fraud) rarely have equal cost.
- Set up periodic retraining to handle concept drift as fraud patterns evolve.

---
*Built for the Industrial Project internship — CodeC Technologies.*
