# %% [markdown]
# # Fraud Detection in Financial Transactions
# **Goal:** Identify suspicious / fraudulent transactions in a highly
# imbalanced transaction stream.
#
# **Pipeline:** Data generation/loading → EDA → Anomaly detection
# (Isolation Forest) → Supervised comparison (Random Forest with class
# weighting) → Evaluation focused on imbalanced-data metrics (Precision,
# Recall, ROC-AUC, PR-AUC) → Alert-style dashboard summary.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve, precision_recall_curve,
                              average_precision_score, confusion_matrix,
                              classification_report)

RNG = 42
np.random.seed(RNG)
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# %% [markdown]
# ## 1. Dataset
#
# This project uses a synthetically generated transaction dataset that mirrors
# the structure of the well-known **Kaggle "Credit Card Fraud Detection"**
# dataset: anonymized PCA-style features (`V1`...`V10`), a transaction
# `Amount`, a `Time` field, and a heavily imbalanced binary `Class` label
# (~0.4% fraud). Generating it programmatically keeps the project fully
# reproducible without requiring an external download.
#
# > To use the real Kaggle dataset instead, drop `creditcard.csv` into
# > `data/transactions.csv` (rename the label column to `Class`) and skip the
# > generation cell — the rest of the notebook is compatible as-is.

# %%
def generate_transaction_data(n=50000, fraud_rate=0.004, random_state=RNG):
    rng = np.random.default_rng(random_state)
    n_fraud = int(n * fraud_rate)
    n_normal = n - n_fraud

    time = rng.integers(0, 172800, n)  # 2 days, in seconds

    # Anonymized PCA-like features: fraud shifts the distribution of a few
    # components, mimicking the separability seen in the real dataset.
    normal_features = rng.normal(0, 1, size=(n_normal, 10))
    fraud_shift = np.zeros(10)
    fraud_shift[[1, 3, 6]] = [3.5, -2.8, 2.2]
    fraud_features = rng.normal(0, 1, size=(n_fraud, 10)) + fraud_shift

    normal_amount = rng.gamma(2.0, 40, n_normal).clip(0.5, 5000)
    fraud_amount = rng.gamma(1.3, 150, n_fraud).clip(0.5, 8000)

    X_feat = np.vstack([normal_features, fraud_features])
    amount = np.concatenate([normal_amount, fraud_amount])
    labels = np.concatenate([np.zeros(n_normal), np.ones(n_fraud)])

    df = pd.DataFrame(X_feat, columns=[f"V{i}" for i in range(1, 11)])
    df["Amount"] = amount.round(2)
    df["Time"] = rng.choice(time, size=n, replace=False)
    df["Class"] = labels.astype(int)

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df

df = generate_transaction_data()
df.to_csv("data/transactions.csv", index=False)
print(f"Dataset shape: {df.shape}")
print(f"Fraud rate: {df['Class'].mean():.3%}  ({df['Class'].sum()} fraud / {len(df)} total)")
df.head()

# %% [markdown]
# ## 2. Exploratory Data Analysis (EDA)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
df["Class"].value_counts().plot(kind="bar", ax=axes[0], color=["#4C72B0", "#C44E52"], log=True)
axes[0].set_title("Class Distribution (log scale)\n0 = Legit, 1 = Fraud")
axes[0].set_ylabel("Count (log)")

sns.boxplot(data=df, x="Class", y="Amount", ax=axes[1], showfliers=False)
axes[1].set_title("Transaction Amount by Class")
plt.tight_layout()
plt.savefig("images/01_class_distribution.png", bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for ax, col in zip(axes, ["V2", "V4", "V7"]):
    sns.kdeplot(data=df, x=col, hue="Class", ax=ax, common_norm=False)
    ax.set_title(f"Distribution of {col} by Class")
plt.tight_layout()
plt.savefig("images/02_feature_distributions.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Key EDA takeaways:**
# - Fraud is extremely rare (~0.4% of transactions) — accuracy alone would be
#   a meaningless metric (predicting "legit" for everything gives ~99.6%
#   accuracy).
# - Fraudulent transactions tend to have distinct anonymized-feature
#   signatures and a different amount distribution than legitimate ones.

# %% [markdown]
# ## 3. Preprocessing

# %%
feature_cols = [c for c in df.columns if c not in ["Class"]]
X = df[feature_cols]
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RNG, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train: {X_train.shape}, fraud={y_train.sum()} | Test: {X_test.shape}, fraud={y_test.sum()}")

# %% [markdown]
# ## 4. Unsupervised Anomaly Detection — Isolation Forest
#
# Isolation Forest flags outliers **without using the labels**, which is
# valuable for catching novel fraud patterns that don't resemble historical
# fraud. It's trained on the (label-free) training data and evaluated against
# the true labels held out for scoring only.

# %%
iso_forest = IsolationForest(
    n_estimators=200, contamination=y_train.mean(), random_state=RNG
)
iso_forest.fit(X_train_scaled)

# IsolationForest: -1 = anomaly, 1 = normal -> map to 1 = fraud, 0 = normal
iso_pred_raw = iso_forest.predict(X_test_scaled)
iso_pred = np.where(iso_pred_raw == -1, 1, 0)
iso_scores = -iso_forest.score_samples(X_test_scaled)  # higher = more anomalous

iso_precision = precision_score(y_test, iso_pred)
iso_recall = recall_score(y_test, iso_pred)
iso_f1 = f1_score(y_test, iso_pred)
iso_auc = roc_auc_score(y_test, iso_scores)

print("Isolation Forest (unsupervised):")
print(f"  Precision: {iso_precision:.3f}  Recall: {iso_recall:.3f}  "
      f"F1: {iso_f1:.3f}  ROC-AUC: {iso_auc:.3f}")

# %% [markdown]
# ## 5. Supervised Comparison — Random Forest (class-weighted)
#
# For comparison, a supervised Random Forest is trained with
# `class_weight="balanced"` to compensate for the extreme imbalance without
# needing to physically resample 50,000 rows.

# %%
rf = RandomForestClassifier(
    n_estimators=300, max_depth=10, class_weight="balanced", random_state=RNG
)
rf.fit(X_train_scaled, y_train)

rf_pred = rf.predict(X_test_scaled)
rf_proba = rf.predict_proba(X_test_scaled)[:, 1]

rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_proba)
rf_ap = average_precision_score(y_test, rf_proba)

print("Random Forest (supervised, balanced):")
print(f"  Precision: {rf_precision:.3f}  Recall: {rf_recall:.3f}  "
      f"F1: {rf_f1:.3f}  ROC-AUC: {rf_auc:.3f}  PR-AUC: {rf_ap:.3f}")

# %% [markdown]
# ## 6. Evaluation
#
# For fraud detection, **PR-AUC (Precision-Recall AUC)** is usually more
# informative than ROC-AUC because the positive class is so rare — ROC-AUC
# can look deceptively good even when precision is poor.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
fpr_iso, tpr_iso, _ = roc_curve(y_test, iso_scores)
axes[0].plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={rf_auc:.3f})")
axes[0].plot(fpr_iso, tpr_iso, label=f"Isolation Forest (AUC={iso_auc:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve")
axes[0].legend()

prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_proba)
prec_iso, rec_iso, _ = precision_recall_curve(y_test, iso_scores)
axes[1].plot(rec_rf, prec_rf, label=f"Random Forest (AP={rf_ap:.3f})")
axes[1].plot(rec_iso, prec_iso, label="Isolation Forest")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curve")
axes[1].legend()
plt.tight_layout()
plt.savefig("images/03_roc_pr_curves.png", bbox_inches="tight")
plt.show()

# %%
cm = confusion_matrix(y_test, rf_pred)
fig, ax = plt.subplots(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Random Forest")
plt.tight_layout()
plt.savefig("images/04_confusion_matrix.png", bbox_inches="tight")
plt.show()

print(classification_report(y_test, rf_pred, target_names=["Legit", "Fraud"]))

# %% [markdown]
# ## 7. Alert Dashboard (Top Flagged Transactions)
#
# In production this scoring table would feed a Streamlit / Power BI
# dashboard so a fraud-ops analyst can review and action the highest-risk
# transactions in real time. Below is the underlying alert table: the
# highest-probability transactions from the test set, ranked for review.

# %%
alerts = X_test.copy()
alerts["fraud_probability"] = rf_proba
alerts["actual_label"] = y_test.values
alerts = alerts.sort_values("fraud_probability", ascending=False).head(15)
alerts_display = alerts[["Time", "Amount", "fraud_probability", "actual_label"]]
print("Top 15 highest-risk transactions flagged by the model:")
print(alerts_display.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#C44E52" if a == 1 else "#4C72B0" for a in alerts_display["actual_label"]]
ax.barh(range(len(alerts_display)), alerts_display["fraud_probability"], color=colors)
ax.set_yticks(range(len(alerts_display)))
ax.set_yticklabels([f"Amt ${a:.0f}" for a in alerts_display["Amount"]])
ax.invert_yaxis()
ax.set_xlabel("Predicted Fraud Probability")
ax.set_title("Alert Dashboard — Top 15 Highest-Risk Transactions\n(red = actually fraud, blue = false alarm)")
plt.tight_layout()
plt.savefig("images/05_alert_dashboard.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Summary
#
# - Combined **unsupervised** (Isolation Forest) and **supervised**
#   (class-weighted Random Forest) approaches for fraud detection.
# - Focused evaluation on **Precision, Recall, ROC-AUC, and PR-AUC** rather
#   than accuracy, since fraud is a <1% minority class.
# - Random Forest with class weighting outperformed the unsupervised
#   Isolation Forest baseline on this dataset, as expected when labels are
#   available — but Isolation Forest remains valuable for catching *novel*
#   fraud patterns unseen in historical data.
# - Produced an alert-style ranked table suitable for feeding a fraud-ops
#   dashboard (Streamlit / Power BI) in production.
# - Next steps for production: real-time scoring pipeline, feedback loop from
#   analyst decisions, cost-sensitive thresholding (false positives have a
#   real customer-friction cost), and periodic retraining for concept drift.
