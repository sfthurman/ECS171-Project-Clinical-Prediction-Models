"""
app.py - Web demo for the ECS 171 breast cancer project.

Shows the input -> model -> output flow: pick a patient, adjust a few
measurements, and see each model's probability that the tumor is malignant.

Run from the repo folder:
    streamlit run app.py
"""
import pandas as pd
import streamlit as st

from predict import BASE, FEATURES, REPO_DIR, load_model, load_wdbc, predict_malignant

st.set_page_config(page_title="Breast Tumor Model Demo", layout="wide")

# Each model the app looks for. Missing files are skipped, so the app works
# with just the SVM and picks up LR / RF as soon as teammates save them.
MODEL_FILES = {
    "Logistic Regression": "models/logistic_regression_model.joblib",
    "SVM (RBF)":           "models/svm_model.joblib",
    "Random Forest":       "models/random_forest_model.joblib",
}

# Features the user can adjust with sliders (the rest stay at the patient's values).
KEY_FEATURES = {
    "radius_worst":         "Worst radius (nucleus size)",
    "concave_points_worst": "Worst concave points (indented edges)",
    "texture_mean":         "Mean texture (gray-scale variation)",
    "concavity_mean":       "Mean concavity (depth of indents)",
    "smoothness_worst":     "Worst smoothness (edge regularity)",
}


@st.cache_resource          # load models once, not on every slider move
def get_models():
    found, missing = {}, []
    for name, rel_path in MODEL_FILES.items():
        path = REPO_DIR / rel_path
        if path.exists():
            found[name] = load_model(path)          # (model, columns)
        else:
            missing.append(f"{name} ({rel_path})")
    return found, missing


@st.cache_data              # load the dataset once
def get_data():
    return load_wdbc()


models, missing = get_models()
X, y = get_data()

# ------------------------------------------------------------------ Header
st.title("Breast Tumor Classification: Model Demo")
st.caption("ECS 171 project · Logistic Regression vs SVM vs Random Forest · "
           "Wisconsin Diagnostic Breast Cancer data (UCI)")
st.warning("Research demo only. This is **not** a diagnostic tool and must not be "
           "used for medical decisions.")

if not models:
    st.error("No saved models found. Run the model notebooks first so they save "
             "files into the `models/` folder.")
    st.stop()

# ------------------------------------------------------------------ Input
st.sidebar.header("1. Choose a patient")
row = st.sidebar.selectbox(
    "Patient from the dataset",
    options=list(range(len(X))),
    format_func=lambda i: f"Patient {i}  ({'Malignant' if y.iloc[i] else 'Benign'})",
)

st.sidebar.header("2. Adjust measurements")
st.sidebar.caption("Sliders start at this patient's real values. "
                   "All other features stay unchanged.")

values = X.iloc[row].copy()
for feat, label in KEY_FEATURES.items():
    lo, hi = float(X[feat].min()), float(X[feat].max())
    values[feat] = st.sidebar.slider(
        label, min_value=lo, max_value=hi, value=float(X.iloc[row][feat]),
        step=(hi - lo) / 200, format="%.4f" if hi < 1 else "%.2f",
        key=f"{feat}_{row}",          # new patient -> sliders reset
    )

changed = [KEY_FEATURES[f] for f in KEY_FEATURES
           if abs(values[f] - X.iloc[row][f]) > 1e-9]

# ------------------------------------------------------------------ Output
left, right = st.columns([3, 2])

with left:
    st.subheader("Model output: probability of malignant")
    probs = {}
    for name, (model, columns) in models.items():
        p = predict_malignant(model, columns, values[FEATURES].values)
        probs[name] = p
        verdict = "Malignant" if p >= 0.5 else "Benign"
        st.markdown(f"**{name}:** {p:.1%} → **{verdict}**")
        st.progress(p)

    if len(probs) > 1:
        spread = max(probs.values()) - min(probs.values())
        agree = len({p >= 0.5 for p in probs.values()}) == 1
        st.info(f"Models {'agree' if agree else 'disagree'} on the diagnosis. "
                f"Largest gap between their probabilities: {spread:.1%}.")
    if missing:
        st.caption("Not loaded yet: " + ", ".join(missing))

with right:
    st.subheader("This patient")
    truth = "Malignant" if y.iloc[row] else "Benign"
    if changed:
        st.markdown(f"Real diagnosis of patient {row}: **{truth}**")
        st.markdown("You changed: " + ", ".join(changed) +
                    ". The inputs are now hypothetical, so the real diagnosis "
                    "no longer applies to them.")
    else:
        st.markdown(f"Real diagnosis: **{truth}**")
        st.markdown("Inputs are this patient's real measurements.")

with st.expander("All 30 input values"):
    table = pd.DataFrame(
        {stat: [values[f"{b}_{stat}"] for b in BASE] for stat in ["mean", "se", "worst"]},
        index=BASE,
    )
    st.dataframe(table.style.format("{:.4f}"))

with st.expander("How this works"):
    st.markdown(
        "- **Input:** 30 measurements of the cell nuclei in a biopsy image "
        "(10 measurements × mean, standard error, worst).\n"
        "- **Model:** each trained model (scaling + classifier) turns those 30 "
        "numbers into a probability of malignant.\n"
        "- **Output:** the probability, and a diagnosis using a 0.5 cutoff.\n\n"
        "The final models were trained on all 569 patients, so predictions for "
        "patients from this dataset show **how** the models work, not how "
        "accurate they are. Accuracy was measured separately with nested "
        "cross-validation (see the notebooks)."
    )
