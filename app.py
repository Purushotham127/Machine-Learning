"""
ML Assignment 2 - Streamlit Web Application

Features implemented :
  a. Dataset (test data CSV) upload option
  b. Model selection dropdown
  c. Display of evaluation metrics (Accuracy, AUC, Precision, Recall, F1,MCC)
  d. Confusion matrix + classification report

Dataset: Breast Cancer Wisconsin (Diagnostic) — binary classification
 Target column expected in the uploaded CSV: "target" (0 =malignant, 1=benign)
"""
 
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(page_title="ML Assignment 2 - Classification Demo", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest (Ensemble)": "random_forest_ensemble.pkl",
}


@st.cache_resource
def load_model(model_filename):
    path = os.path.join(MODEL_DIR, model_filename)
    return joblib.load(path)


@st.cache_resource
def load_feature_names():
    path = os.path.join(MODEL_DIR, "feature_names.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


@st.cache_resource
def load_target_names():
    path = os.path.join(MODEL_DIR, "target_names.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return ["class_0", "class_1"]

def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_proba),
        "Precision":precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "MCC" : matthews_corrcoef(y_true, y_pred),
    }

def main():
    st.title("🔬 Breast Cancer Classification — Model Demo")
    st.caption(
        "ML Assignment 2 — compare Logistic Regression, Decision Tree, kNN, "
        "Naive Bayes, and Random Forest on the Breast Cancer Wisconsin dataset."
    )
    feature_names = load_feature_names()
    target_names = load_target_names()

    # (a) Dataset upload option

    st.sidebar.header("Upload Test Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload test CSV (must include a 'target' column)", type=["csv"]
    )

    default_path = os.path.join(BASE_DIR, "test_data.csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded uploaded file: {uploaded_file.name}")
    elif os.path.exists(default_path):
        df = pd.read_csv(default_path)
        st.sidebar.info("No file uploaded — using bundled test_data.csv")
    else:
        st.sidebar.warning("Please upload a test CSV file to continue.")
        st.stop()

    if "target" not in df.columns:
        st.error("The uploaded CSV must contain a 'target' column.")
        st.stop()

    X = df.drop(columns=["target"])
    y_true = df["target"]
    if feature_names is not None:
        missing = set(feature_names) - set(X.columns)
        if missing:
            st.error(f"Uploaded CSV is missing required feature columns: {missing}")
            st.stop()
        X = X[feature_names]

    with st.expander("Preview uploaded data", expanded=False):
        st.dataframe(df.head(20))
        st.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    # (b) Model selection dropdown
    st.sidebar.header("Select classification Model")
    model_choice = st.sidebar.selectbox("Choose a classification model", list(MODEL_FILES.keys()))

    compare_all = st.sidebar.checkbox("Compare all models side-by-side", value=False)
    model = load_model(MODEL_FILES[model_choice])
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else y_pred
    # (c) Display of evaluation metrics

    st.subheader(f"Evaluation Metrics — {model_choice}")
    metrics = compute_metrics(y_true, y_pred, y_proba)
    cols = st.columns(len(metrics))
    for col, (name, val) in zip(cols, metrics.items()):
        col.metric(name, f"{val:.4f}")

    # (d) Confusion matrix / classification report
    left, right = st.columns(2)

    with left:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(
            cm, annot=True,fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with right:
        st.subheader("Classification Report")
        report = classification_report(
            y_true, y_pred, target_names=[str(t) for t in target_names], output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose().round(3))

    if compare_all:
        st.subheader("All Models — Side-by-Side Comparison")

        rows = []
        for name, fname in MODEL_FILES.items():
            m = load_model(fname)
            pred = m.predict(X)
            proba = m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else pred
            met = compute_metrics(y_true, pred, proba)
            met["ML Model Name"] = name
            rows.append(met)
        comp_df = pd.DataFrame(rows).set_index("ML Model Name")
        comp_df = comp_df[["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]]
        st.dataframe(comp_df.style.highlight_max(axis=0, color="lightgreen").format("{:.4f}"))

    st.markdown("---")
    st.caption(
        "Dataset: Breast Cancer Wisconsin (Diagnostic) — 30 features, 569 instances, "
        "binary classification (malignant vs. benign)."
    )
if __name__ == "__main__":
    main()