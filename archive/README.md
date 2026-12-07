# Original project materials

This folder preserves the earlier work separately from the verified baseline.

## Original extended study

`02_original_extended_study.ipynb` is the supplied `Untitled40(1).ipynb`, with a scope note
added at the beginning and notebook-level Colab metadata removed. Its code and saved outputs
are otherwise preserved. It contains exploratory plots, interaction features, KMeans,
L1-regularized logistic regression, random forest, XGBoost, a shallow decision tree,
cross-validation summaries, learning curves and SHAP plots.

It has **not** been rerun as part of the repository's baseline validation. Additional
dependencies are in `requirements-extended.txt`. It expects the original Excel file at
`/content/default of credit card clients.xls` when run in Colab.

Before treating its comparison results as independent validation, revise these details:

- Scaling, learned clipping limits, clustering and supervised feature selection are computed
  using all records before the evaluation split or outside cross-validation folds.
- Hyperparameter searches use the full dataset, including records later assigned to the
  nominal test set. The held-out subset therefore did not remain separate from model selection.
- The threshold analysis uses test labels to find the best F1 threshold. It describes the
  viewed test set and does not establish independent performance at the chosen threshold.
- Payment-to-bill ratios use a tiny epsilon for zero bills, producing extremely large values.
  The original saved cluster profiles illustrate this issue. Review the denominator rule
  before interpreting these clusters as customer segments.
- A decision tree fitted with class weights has weighted leaf proportions; these should not
  be described as calibrated customer default probabilities.
- The stored deployment suggestions and causal-sounding coefficient descriptions are
  exploratory interpretations rather than validated operational recommendations.

The main baseline addresses train/test separation for its own fixed model. It does not
retroactively validate or fully repair the extended study.

## Original programming script

`original_programming_supplement.py` preserves the provided final script unchanged. It expects
`default of credit card clients.csv` with a metadata row above the header (`header=1`). A
normal `DataFrame.to_csv(index=False)` export has a single header row and needs `header=0`.
The main loader in `src/data.py` supports both forms; use the main baseline for reproduction.
