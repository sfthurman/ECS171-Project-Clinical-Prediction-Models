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

# Readable names for the 10 measurements and the 3 ways each is summarized.
NICE = {
    "radius": "Radius", "texture": "Texture", "perimeter": "Perimeter",
    "area": "Area", "smoothness": "Smoothness", "compactness": "Compactness",
    "concavity": "Concavity", "concave_points": "Concave points",
    "symmetry": "Symmetry", "fractal_dim": "Fractal dimension",
}
STATS = {"mean": "Mean", "se": "Standard error", "worst": "Worst"}


def label(feat):
    """'concave_points_worst' -> 'Concave points (worst)'."""
    base, stat = feat.rsplit("_", 1)
    return f"{NICE[base]} ({STATS[stat].lower()})"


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
st.sidebar.caption("All 30 features, grouped by how each measurement is summarized. "
                   "Sliders start at this patient's real values; choosing another "
                   "patient resets them.")

values = X.iloc[row].copy()
for stat, title in STATS.items():
    with st.sidebar.expander(f"{title} values (10 features)", expanded=(stat == "mean")):
        for b in BASE:
            feat = f"{b}_{stat}"
            lo, hi = float(X[feat].min()), float(X[feat].max())
            values[feat] = st.slider(
                NICE[b], min_value=lo, max_value=hi, value=float(X.iloc[row][feat]),
                step=(hi - lo) / 200, format="%.4f" if hi < 1 else "%.2f",
                key=f"{feat}_{row}",          # new patient -> sliders reset
            )

changed = [label(f) for f in FEATURES if abs(values[f] - X.iloc[row][f]) > 1e-9]

# ------------------------------------------------------------------ Output
left, right = st.columns([3, 2])

def pct(p):
    """Show a probability as a percent; very small or large values don't round to 0% / 100%."""
    if p < 0.001:
        return "less than 0.1%"
    if p > 0.999:
        return "more than 99.9%"
    return f"{p:.1%}"


truth = "Malignant" if y.iloc[row] else "Benign"

with left:
    st.subheader("What each model predicts")
    st.caption("Each model gives a **predicted probability that this tumor is malignant** "
               "(cancerous), from 0% to 100%. If the probability is **50% or higher**,"
               "the model predicts **Malignant**; otherwise it predicts **Benign**. "
               "The bar shows the probability: empty = 0%, full = 100%.")
    probs = {}
    for name, (model, columns) in models.items():
        p = predict_malignant(model, columns, values[FEATURES].values)
        probs[name] = p
        verdict = "Malignant" if p >= 0.5 else "Benign"
        line = f"**{name}**  \nPredicted probability of malignant: **{pct(p)}** · Prediction: **{verdict}**"
        if not changed:
            line += "  (correct)" if verdict == truth else "  (**incorrect**)"
        st.markdown(line)
        st.progress(p)

    if len(probs) > 1:
        verdicts = {"Malignant" if p >= 0.5 else "Benign" for p in probs.values()}
        spread = (max(probs.values()) - min(probs.values())) * 100
        if len(verdicts) == 1:
            st.info(f"All {len(probs)} models predict **{verdicts.pop()}**. "
                    f"Their probabilities differ by at most {spread:.1f} percentage points.")
        else:
            st.info(f"The models **disagree**: some predict Malignant, some Benign. "
                    f"Their probabilities differ by up to {spread:.1f} percentage points.")
    if missing:
        st.caption("Not loaded yet: " + ", ".join(missing))

with right:
    st.subheader("This patient")
    if changed:
        st.markdown(f"Real diagnosis of patient {row} (from the dataset): **{truth}**")
        st.markdown("You changed: " + ", ".join(changed) +
                    ". The inputs are now hypothetical, so the real diagnosis "
                    "no longer applies and predictions aren't marked correct or incorrect.")
    else:
        st.markdown(f"Real diagnosis (from the dataset): **{truth}**")
        st.markdown("The models are seeing this patient's real measurements, so "
                    "each prediction is marked correct or incorrect.")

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
