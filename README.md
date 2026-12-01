# Do SVM and Random Forest Beat Logistic Regression on Breast Tumor Classification?

ECS 171, Group 1: Eric Kong, Sean Thurman, Jose Rios

Testing a paper's findings by comparing different models on a medical dataset. We focus on calibration, not just AUC, and use cross-validation to fairly compare their performance. We chose SVM and Random Forest because the assigned paper identifies them as two of the most commonly used machine learning methods in clinical research.

**Assigned paper:** Christodoulou et al. (2019), *A systematic review shows no performance benefit of machine learning over logistic regression for clinical prediction models*, J. Clin. Epidemiol. 110, 12-22. https://pubmed.ncbi.nlm.nih.gov/30763612/

**Dataset:** [UCI Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): 569 patients (357 benign, 212 malignant), 30 numeric features.

## Method

All three models use the same 30 features, labels, outer folds, tuning criterion (inner-CV AUC), metrics, and 0.5 classification threshold.

- **Validation:** nested, stratified 5-fold cross-validation (outer seed 42, inner seed 0). Hyperparameters are tuned in an inner 5-fold search on each outer training set; each outer test fold is scored once.
- **Preprocessing:** ID dropped, diagnosis encoded (B = 0, M = 1), all 30 features kept (no feature selection). Features are standardized for LR and SVM inside each training fold; random forest is unscaled.
- **Models:** L2 logistic regression, RBF-kernel SVM with Platt scaling, random forest.
- **Metrics:** AUC, Brier score, calibration curves, and false negatives / false positives at 0.5.

## Results (nested 5-fold CV, mean ± SD over outer folds)

| | LR | SVM (RBF) | RF |
|---|---|---|---|
| AUC | 0.994 ± 0.011 | 0.995 ± 0.006 | 0.992 ± 0.005 |
| Brier score | 0.025 ± 0.011 | 0.021 ± 0.013 | 0.033 ± 0.008 |
| Accuracy | 0.972 ± 0.020 | 0.975 ± 0.026 | 0.958 ± 0.014 |
| Missed cancers / false alarms | 13 / 3 | 8 / 6 | 14 / 10 |

Neither the SVM nor the random forest clearly outperformed logistic regression; differences are smaller than the fold-to-fold variation. See the report for details and limitations.

## Repository contents

| Path | Purpose |
|---|---|
| `wdbc1.data`, `wdbc.names` | Dataset and its description |
| `eda.ipynb` | Exploratory data analysis: data quality, class balance, class separation, correlations (reproduces report Section IV) |
| `figures/` | EDA figures used in the report (`eda_histograms.pdf`, `eda_correlation.pdf`) and two extras |
| `logistic_regression_model.ipynb` | Cleaning, EDA, nested CV, tuning, evaluation, and final model for logistic regression |
| `svm_model.ipynb` | Same pipeline for the SVM |
| `random_forest_model.ipynb` | Same pipeline for the random forest |
| `results/` | Saved out-of-fold predictions and per-fold metrics |
| `models/` | Saved final pipelines (`.joblib`) used by the web demo |
| `app.py`, `predict.py` | Streamlit web demo and inference code |

## Setup

```bash
pip install -r requirements.txt
```

## How to run

1. Run `eda.ipynb`, then each model notebook (`logistic_regression_model.ipynb`, `svm_model.ipynb`, `random_forest_model.ipynb`), from the repository root, top to bottom. The notebooks read `wdbc1.data` from the working directory; the EDA writes figures to `figures/` and the model notebooks write the final model to `models/`. The random forest notebook takes a few minutes because of the nested search.
2. Launch the web demo: `streamlit run app.py`

## Team contributions

Roles from the project proposal. All members collaborated on EDA, preprocessing, and presentation prep.

- **Eric Kong (team lead):** project management, logistic regression implementation, mid-quarter and final reports
- **Sean Thurman:** GitHub repository, random forest implementation and tuning, evaluation plots
- **Jose Rios:** web interface, SVM implementation and tuning
