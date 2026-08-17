# ML Assignment 2 - Breast Cancer Classification with Streamlit

## a. Problem Statement

Breast cancer diagnosis is a critical binary classification problem: given a set
of numeric features computed from a digitized image of a breast mass (fine
needle aspirate), predict whether the mass is **malignant** or **benign**. Early
and accurate classification directly supports faster clinical decision-making.
This project implements and compares five classical machine learning
classifiers on this task and exposes them through an interactive Streamlit web
application so that predictions and evaluation metrics can be explored live.

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository
  (https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
  accessed via `sklearn.datasets.load_breast_cancer`, which ships the identical
  UCI data.
- **Instances:** 569 (≥ 500 required)
- **Features:** 30 numeric features (≥ 12 required) — e.g. `mean radius`,
  `mean texture`, `mean perimeter`, `mean area`, `mean smoothness`,
  `mean concavity`, `worst radius`, `worst texture`, etc. (mean, standard
  error, and "worst" value of 10 real-valued measurements per cell nucleus).
- **Target:** Binary — `0 = malignant`, `1 = benign`
- **Class balance:** 212 malignant / 357 benign
- **Train/Test split:** 80% train (455 rows) / 20% test (114 rows), stratified
  on the target. The **test split** is saved as `test_data.csv` in this repo
  and is the file used by the Streamlit app for live evaluation.

## c. GitHub Repository Link

https://github.com/Purushotham127/Machine-Learning/tree/BITS_Mtech_ML_assignment_2

## d. Models Used

All 5 models below were trained on the **same** dataset/split. Each model is
implemented as a `scikit-learn` `Pipeline` of `StandardScaler → Classifier`,
so every saved model accepts raw (unscaled) feature input directly — this
keeps the Streamlit app simple and behavior consistent across model types.

### Comparison Table (evaluated on the held-out test set, 114 samples)

| ML Model Name             | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|----------------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression        | 0.9825   | 0.9954 | 0.9861    | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree               | 0.9123   | 0.9147 | 0.9559    | 0.9028 | 0.9286 | 0.8174 |
| kNN                         | 0.9737   | 0.9884 | 0.9600    | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes                 | 0.9298   | 0.9868 | 0.9444    | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble)    | 0.9474   | 0.9937 | 0.9583    | 0.9583 | 0.9583 | 0.8869 |

*(Raw values are also available in `model/model_comparison.csv` and
`model/results.json`, regenerated automatically by `model/train_models.py`.)*

### Observations

| ML Model Name              | Observation about model performance |
|-----------------------------|--------------------------------------|
| Logistic Regression         | Best overall performer on this dataset — the classes are close to linearly separable in the scaled feature space, so a simple linear decision boundary generalizes very well. Highest accuracy, F1, and MCC of all models tested. |
| Decision Tree                | Weakest performer. A single tree (even depth-limited) overfits the training split and is sensitive to small variations, giving the lowest accuracy, AUC, and MCC. It's also the least stable across different random seeds. |
| kNN                          | Very strong — achieved perfect recall (1.0), meaning it caught every malignant case in the test set correctly avoided false negatives — though at a very slight cost to precision. Performs well because the classes form fairly compact, well-separated clusters after scaling. |
| Naive Bayes                  | Middle-of-the-pack accuracy despite the (unrealistic) feature-independence assumption — several breast-cancer features are correlated (e.g. radius/area/perimeter), which the Gaussian NB assumption cannot fully exploit, but performance is still solid. |
| Random Forest (Ensemble)     | Consistently strong and robust — clearly outperforms the single Decision Tree by averaging over 300 trees, reducing variance and overfitting. Second-highest AUC overall, confirming ensembling helps generalization. |
| **Overall Winner for your dataset?** | **Logistic Regression** — it achieved the best Accuracy (0.9825), F1 (0.9861), and MCC (0.9623), and its AUC (0.9954) is effectively tied for best. Given that MCC is the most reliable single metric for balanced binary classification, Logistic Regression is the clear winner on this dataset, closely followed by kNN. |

> **Note:** Exact numbers can vary slightly by random seed / scikit-learn
> version. Re-run `python model/train_models.py` to regenerate them
> deterministically (fixed `random_state=42`) if needed.