# Credit Card Default Prediction

**An academic Python project by Zixuan Cao**

From customer records to a reproducible credit-default baseline: ingest data, manage types,
engineer a repayment-history feature, fit a model and inspect its held-out predictions.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-Logistic%20Regression-247A92)
![Data](https://img.shields.io/badge/Data-UCI%20%7C%2030%2C000%20records-52616E)

![Executed baseline results](results/baseline_results.png)

## Start here

| Version | What it contains | Entry point |
|---|---|---|
| **Simple baseline** | Seven steps, English explanations, executed code and outputs | [Notebook](notebooks/01_simple_baseline.ipynb) · [Python script](src/baseline.py) |
| **Extended exploration** | The earlier multi-model project, including clustering, feature engineering, model comparisons and SHAP | [Original notebook](archive/02_original_extended_study.ipynb) · [Scope and limitations](archive/README.md) |
| **Programming supplement** | The supplied two-page PDF snapshot, with code and results | [PDF](docs/programming_sample.pdf) |

The simple baseline is the verified, reproducible entry point. The original extended notebook
is retained as a record of the earlier study; its stored model-comparison scores use a
different evaluation procedure and should be read alongside its methodological notes.

## Reproduce the baseline

From the repository root:

```bash
python -m pip install -r requirements.txt
python src/baseline.py
```

The first run downloads the original UCI dataset, checks its SHA-256 digest and caches it in
`data/`. Results are written to `results/`. No browser upload is needed.

To use a file already on your computer:

```bash
python src/baseline.py --data "/path/to/default of credit card clients.xls"
# CSV exports with either one or two header rows are also accepted.
```

For a notebook, open [01_simple_baseline.ipynb](notebooks/01_simple_baseline.ipynb) in
Jupyter or Colab and run its seven cells in order. Its data-loading cell also works without
the rest of the repository. [中文运行说明](docs/README_zh.md)

## Results from the verified run

| Setup | Value |
|---|---:|
| Records retained | 30,000 / 30,000 |
| Observed default rate | 22.12% |
| Training / test records | 24,000 / 6,000 |
| ROC-AUC | **0.7251** |
| Recall | 0.5652 |
| F1 | 0.5040 |
| Precision | 0.4548 |
| Accuracy | 0.7540 |

The run uses a stratified 80/20 split with seed 42. The model is a logistic regression with
`C=1`, balanced class weights and a fixed 0.5 decision threshold. Standardization and category
encoding are fitted on the training records only. No hyperparameter or threshold selection
uses this test set. Exact metrics and dependency versions are saved in
[run.json](results/run.json) and [metrics.csv](results/metrics.csv).

These are results from one random split on a historical dataset. ROC-AUC measures ranking
discrimination; it is not accuracy. The weighted model's scores have not been calibrated as
default probabilities, and this exercise is not a production lending system.

## Seven-step workflow

| Step | Python work |
|---|---|
| 1. Import | pandas, NumPy, Matplotlib and scikit-learn |
| 2. Ingest | Read the original XLS or CSV; recognize the header layout |
| 3. Types | Parse numeric fields and represent education as a nominal category |
| 4. Wrangle | Validate IDs/labels, handle nonfinite values and count delayed repayment records |
| 5. Define | Write a reusable analysis function |
| 6. Analyze | Fit a training-only pipeline and report held-out metrics |
| 7. Visualize | Inspect the test ROC curve and confusion matrix |

Six numeric predictors are used: credit limit, age, the most recent repayment status,
the most recent bill and payment amounts, and a count of the six monthly records showing a
delay code. Education is one-hot encoded; codes outside 1–3, or missing education values,
are grouped as `Other/unknown`. Client IDs are excluded. The delay count is not a count of
consecutive overdue months.

## Repository contents

| Path | Purpose |
|---|---|
| `src/data.py` | Verified download and robust local-file loading |
| `src/baseline.py` | Cleaning, a reusable model function, metrics and plots |
| `notebooks/01_simple_baseline.ipynb` | Seven separately executed steps with outputs |
| `results/` | Reproduced baseline figure, metrics and run metadata |
| `docs/` | Programming PDF and Chinese instructions |
| `archive/` | Original project and submitted script preserved for context |
| `data/README.md` | Dataset citation, license and input fingerprint |

## Data and project notes

Data: I-Cheng Yeh (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository,
[DOI: 10.24432/C55S3H](https://doi.org/10.24432/C55S3H).
The dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes made for this analysis are described in [data/README.md](data/README.md).

The repository was organized and the reproducible baseline adapted with AI assistance from
the supplied academic project. The original notebook is preserved with its scope documented.
Preprocessing follows the separation described in the
[scikit-learn guidance on data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
