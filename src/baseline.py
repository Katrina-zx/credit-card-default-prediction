"""Reproduce the compact, seven-step credit-default programming sample."""
import argparse
import json
import platform
from pathlib import Path
import importlib.metadata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, recall_score, f1_score, precision_score, accuracy_score,
    roc_curve, confusion_matrix,
)

from data import load_data, ROOT

PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BASE_NUMERIC = ["LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "PAY_AMT1"]
NUMERIC = BASE_NUMERIC + ["OVERDUE_COUNT"]


def prepare_data(raw):
    """Apply fixed record-level rules without learning from the test data."""
    columns = ["ID", "DEFAULT", "EDUCATION"] + BASE_NUMERIC + PAY_COLUMNS[1:]
    data = raw[columns].apply(pd.to_numeric, errors="coerce")
    education = {1: "Graduate", 2: "University", 3: "High school"}
    data["EDUCATION"] = (
        data["EDUCATION"].map(education).fillna("Other/unknown").astype("category")
    )
    data = data.replace([np.inf, -np.inf], np.nan).dropna().copy()
    if not data["ID"].is_unique:
        raise ValueError("Client identifiers must be unique; review duplicate records.")
    if not data["DEFAULT"].isin([0, 1]).all():
        raise ValueError("Default labels must be either 0 or 1.")
    data = data.drop(columns="ID")
    data["DEFAULT"] = data["DEFAULT"].astype("int64")
    data["OVERDUE_COUNT"] = (data[PAY_COLUMNS] >= 1).sum(axis=1)
    return data


def evaluate_model(data):
    """Fit preprocessing on training records; score the fixed holdout once."""
    X, y = data[NUMERIC + ["EDUCATION"]], data["DEFAULT"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("education", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
    ])
    model = make_pipeline(preprocess, LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42
    ))
    model.fit(Xtr, ytr)
    score = model.predict_proba(Xte)[:, 1]
    prediction = (score >= 0.5).astype(int)
    metrics = {
        "ROC_AUC": roc_auc_score(yte, score),
        "Recall": recall_score(yte, prediction),
        "F1": f1_score(yte, prediction),
        "Precision": precision_score(yte, prediction),
        "Accuracy": accuracy_score(yte, prediction),
    }
    return model, metrics, yte, score, Xtr, Xte


def plot_results(ytest, score, metrics, destination):
    """Save a labelled ROC curve and confusion matrix from this same run."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    fpr, tpr, _ = roc_curve(ytest, score)
    axes[0].plot(fpr, tpr, color="#247A92", lw=2.2,
                 label=f"Logistic regression: AUC {metrics['ROC_AUC']:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#98A6AF", label="Random ranking")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Test-set ROC")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].grid(alpha=.13)
    cm = confusion_matrix(ytest, (score >= .5).astype(int), labels=[0, 1])
    axes[1].imshow(cm, cmap="Blues")
    for (row, col), value in np.ndenumerate(cm):
        axes[1].text(col, row, f"{value:,}", ha="center", va="center",
                     fontsize=17, color="white" if value > cm.max() / 2 else "#183345")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No default", "Default"],
                yticklabels=["No default", "Default"], xlabel="Predicted", ylabel="Actual",
                title="Confusion matrix | threshold 0.5")
    axes[1].spines[:].set_visible(False)
    fig.suptitle("Credit card default prediction", x=.08, ha="left", fontsize=18,
                 weight="bold", color="#183345")
    fig.text(.08, .015, "6,000 held-out records | stratified 80/20 split | training-only preprocessing",
             fontsize=9, color="#52616E")
    fig.tight_layout(rect=[0, .04, 1, .92])
    fig.savefig(destination, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional local XLS or CSV; otherwise download from UCI.")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    raw = load_data(args.data)
    data = prepare_data(raw)
    _, metrics, ytest, score, Xtr, Xte = evaluate_model(data)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.Series(metrics, name="value").rename_axis("metric").to_csv(args.output / "metrics.csv")
    result = {
        "input_rows": len(raw), "retained_rows": len(data), "removed_rows": len(raw)-len(data),
        "train_rows": len(Xtr), "test_rows": len(Xte), "default_rate": float(data.DEFAULT.mean()),
        "seed": 42, "threshold": 0.5, "metrics": metrics,
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ["pandas", "numpy", "matplotlib", "scikit-learn", "xlrd"]},
        "scope": "Fixed baseline, one stratified split; no test-set tuning or probability calibration.",
    }
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_results(ytest, score, metrics, args.output / "baseline_results.png")
    print(f"Rows: {len(data):,} | Default rate: {data.DEFAULT.mean():.2%}")
    print(f"Train: {len(Xtr):,} | Test: {len(Xte):,}")
    print(pd.Series(metrics).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
