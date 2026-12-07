# Zixuan Cao | Credit Card Default Prediction
# Data: I-Cheng Yeh (2009), UCI; doi.org/10.24432/C55S3H (CC BY 4.0).

# 1. Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, f1_score, roc_curve
print(f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}")

# 2. Read the CSV
# The exported file retains a metadata row above the column names.
df = pd.read_csv("default of credit card clients.csv", header=1).rename(
    columns={"default payment next month": "DEFAULT"})
print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
print(df[["ID", "LIMIT_BAL", "AGE", "DEFAULT"]].head(2).to_string(index=False))

# 3. Manage data types
pay = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
numeric = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1"]
cols = ["ID", "DEFAULT", "EDUCATION"] + numeric + pay[1:]
df = df[cols].apply(pd.to_numeric, errors="coerce")
# Education is nominal; pool codes outside the three main groups.
labels = {1: "Graduate", 2: "University", 3: "High school"}
df["EDUCATION"] = (df["EDUCATION"].map(labels)
                   .fillna("Other/unknown").astype("category"))
print(df[["LIMIT_BAL", "AGE", "EDUCATION"]].dtypes.to_string())

# 4. Clean records and construct a feature
n_before = len(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna()
assert df["ID"].is_unique and df["DEFAULT"].isin([0, 1]).all()
df = df.drop(columns="ID")  # Client IDs are not predictors.
df["DEFAULT"] = df["DEFAULT"].astype("int64")
# Count delayed monthly records, not consecutive overdue months.
df["OVERDUE_COUNT"] = (df[pay] >= 1).sum(axis=1)
numeric += ["OVERDUE_COUNT"]
print(f"Retained: {len(df):,} | Removed: {n_before - len(df)}")
print("First 3 overdue counts:", df["OVERDUE_COUNT"].head(3).tolist())

# 5. Define an analysis function
def evaluate_model(data, numeric_cols):
    """Fit a weighted logistic baseline and evaluate a stratified holdout."""
    X, y = data[numeric_cols + ["EDUCATION"]], data["DEFAULT"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"])])
    # Weight the minority class; fit preprocessing on training rows only.
    model = make_pipeline(prep, LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42))
    model.fit(Xtr, ytr)
    score = model.predict_proba(Xte)[:, 1]
    pred = (score >= 0.5).astype(int)  # Threshold fixed before evaluation.
    metrics = pd.Series({"ROC_AUC": roc_auc_score(yte, score),
                         "Recall": recall_score(yte, pred),
                         "F1": f1_score(yte, pred)})
    print(f"Train: {len(Xtr):,} | Test: {len(Xte):,}")
    return metrics, yte, score

# 6. Apply the function
print(f"Default rate: {df['DEFAULT'].mean():.2%}")
metrics, ytest, score = evaluate_model(df, numeric)
print(metrics.to_string(float_format=lambda x: f"{x:.4f}"))

# 7. Visualise test performance
fpr, tpr, _ = roc_curve(ytest, score)
fig, ax = plt.subplots(figsize=(6.6, 2.2))
ax.plot(fpr, tpr, color="#247A92", label=f"AUC = {metrics['ROC_AUC']:.4f}")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
ax.set(xlabel="False positive rate", ylabel="True positive rate")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
plt.show()
