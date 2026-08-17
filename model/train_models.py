"""
ML Assignment 2 - Model Training Script

Dataset: Breast Cancer Wisconsin (Diagnostic) Data Set
Source : UCI Machine Learning Repository / scikit-learn built-in loader
         (https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

- 569 instances  (>= 500 required)
- 30 numeric features (>= 12 required)
- Binary classification target: 0=malignant, 1 = benign

This script:
1. Loads the dataset
2. Splits it into train/test sets
3. Saves the TEST split as test_data.csv (used by the Streamlit app & repo submission)
4. Trains 5 classification models (each wrapped in a StandardScaler + Classifier pipeline
   so that scaling is handled consistently and models can accept raw feature inputs)
5. Computes Accuracy, AUC, Precision, Recall, F1, and MCC for every model
6. Saves each trained pipeline as a .pkl file inside model/
7. Saves a model_comparison.csv summary table
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score, matthews_corrcoef, precision_score, recall_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)

def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    return X, y, list(data.target_names)

def build_models():
    """Each model is wrapped in a Pipeline(StandardScaler -> Classifier) so that
    every saved model accepts RAW (unscaled) feature input, keeping the Streamlit
    app simple and consistent across model types."""
    models = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()),("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),]
        ),
        "Decision Tree": Pipeline(
            [("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=6)),]
        ),
        "kNN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7)), ]
        ),
        "Naive Bayes": Pipeline(
            [("scaler", StandardScaler()), ("clf", GaussianNB()),]
        ),
        "Random Forest (Ensemble)": Pipeline([("scaler", StandardScaler()),( "clf",RandomForestClassifier( n_estimators=300, random_state=RANDOM_STATE),),
            ]
        ),
    }
    return models
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = y_pred
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_proba),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()
    return metrics, cm

def main():
    X, y, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_csv_path = os.path.join(REPO_ROOT, "test_data.csv")
    test_df.to_csv(test_csv_path, index=False)
    print(f"Saved test data -> {test_csv_path}  (shape={test_df.shape})")
    models= build_models()
    results = {}
    comparison_rows = []

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        metrics, cm = evaluate(pipeline, X_test, y_test)
        results[name] = {"metrics": metrics,"confusion_matrix": cm}
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        model_path = os.path.join(BASE_DIR,f"{safe_name}.pkl")
        joblib.dump(pipeline, model_path)
        print(f"Saved model -> {model_path}")
        row = {"ML Model Name": name}
        row.update({k: round(v, 4) for k, v in metrics.items()})
        comparison_rows.append(row)
    joblib.dump(list(X.columns), os.path.join(BASE_DIR, "feature_names.pkl"))
    joblib.dump(target_names, os.path.join(BASE_DIR, "target_names.pkl"))

    # Save comparison table
    comp_df = pd.DataFrame(comparison_rows)
    comp_csv_path = os.path.join(BASE_DIR, "model_comparison.csv")
    comp_df.to_csv(comp_csv_path, index=False)
    print("\n=== Model Comparison ===")
    print(comp_df.to_string(index=False))
    print(f"\nSaved comparison table -> {comp_csv_path}")
    with open(os.path.join(BASE_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()