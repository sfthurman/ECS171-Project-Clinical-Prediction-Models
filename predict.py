"""
predict.py - Final model inference for the ECS 171 breast cancer project.

Loads a saved model (.joblib) and predicts the probability that a tumor is
malignant. The web app (app.py) uses these same functions.

Command-line use (from the repo folder):
    python predict.py                      # SVM, patient row 0
    python predict.py --row 25             # SVM, patient row 25
    python predict.py --model models/logistic_regression_model.joblib --row 25
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent

# The 10 nucleus measurements; each is summarized 3 ways (mean, se, worst).
BASE = ["radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dim"]

# 30 feature names in the SAME ORDER as the columns in wdbc.data:
# 10 means, then 10 standard errors, then 10 "worst" values.
FEATURES = ([f"{b}_mean" for b in BASE]
            + [f"{b}_se" for b in BASE]
            + [f"{b}_worst" for b in BASE])

# Places the data file might be, checked in order.
DATA_CANDIDATES = ["data/wdbc.data", "wdbc1.data", "wdbc.data"]


def find_data_file():
    """Return the path of the first data file that exists in the repo."""
    for name in DATA_CANDIDATES:
        path = REPO_DIR / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find the dataset. Put wdbc.data in one of: {DATA_CANDIDATES}")


def load_wdbc(path=None):
    """Load the dataset. Returns X (30 features) and y (1 = malignant, 0 = benign)."""
    path = Path(path) if path else find_data_file()
    df = pd.read_csv(path, header=None, names=["id", "diagnosis"] + FEATURES)
    X = df[FEATURES]
    y = (df["diagnosis"] == "M").astype(int)
    return X, y


def load_model(path):
    """
    Load a saved model. Returns (model, columns).

    Accepts the team format  joblib.dump({"model": m, "columns": cols}, path)
    or a plain saved model. "columns" are the feature names the model was
    trained with.
    """
    bundle = joblib.load(path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"], bundle.get("columns", FEATURES)
    return bundle, FEATURES


def predict_malignant(model, columns, values):
    """
    Probability that one patient is malignant.

    values: 30 numbers in wdbc.data order (means, then se, then worst).
    The numbers are matched to the model's columns BY POSITION, so this works
    even if a teammate named the columns differently (e.g. "mean_radius"),
    as long as they kept the file's column order.
    """
    values = list(values)
    if len(values) != len(columns):
        raise ValueError(f"Expected {len(columns)} feature values, got {len(values)}")
    row = pd.DataFrame([values], columns=columns)
    return float(model.predict_proba(row)[0, 1])   # column 1 = P(malignant)


def main():
    parser = argparse.ArgumentParser(description="Predict malignancy for one patient.")
    parser.add_argument("--model", default="models/svm_model.joblib",
                        help="path to a saved .joblib model")
    parser.add_argument("--row", type=int, default=0,
                        help="patient row number in the dataset (0-568)")
    args = parser.parse_args()

    model, columns = load_model(REPO_DIR / args.model)
    X, y = load_wdbc()
    p = predict_malignant(model, columns, X.iloc[args.row].values)

    print(f"Patient row {args.row}")
    print(f"  True diagnosis:           {'Malignant' if y.iloc[args.row] else 'Benign'}")
    print(f"  P(malignant):             {p:.3f}")
    print(f"  Prediction (cutoff 0.5):  {'Malignant' if p >= 0.5 else 'Benign'}")


if __name__ == "__main__":
    main()
