
"""
Naive Bayes Classification on charges_category.
Uses the training set only for training and cross-validation.
Does not modify the original charges column or affect Regression.
"""

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

NUM_FEATURES = ["age", "bmi", "children"]
CAT_FEATURES = ["gender", "smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

LABELS = ["Low", "Medium", "High"]
BINS = [-np.inf, 10_000, 20_000, np.inf]


def add_category(df):
    df = df.copy()
    df["charges_category"] = pd.cut(
        df["charges"],
        bins=BINS,
        labels=LABELS
    ).astype(str)
    return df


train = add_category(pd.read_csv("train.csv"))

X_train = train[FEATURES]
y_train = train["charges_category"]

print("Train class counts:\n", y_train.value_counts(), "\n")

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), NUM_FEATURES),

    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), CAT_FEATURES),
])

nb_pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", GaussianNB())
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

grid = GridSearchCV(
    nb_pipeline,
    param_grid={
        "model__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 0.3, 1.0]
    },
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "f1_macro": "f1_macro"
    },
    refit="accuracy"
)

grid.fit(X_train, y_train)

best_idx = grid.best_index_
res = grid.cv_results_

print("Best params:", grid.best_params_)

print("CV Accuracy (mean +/- std): %.3f +/- %.3f" % (
    res["mean_test_accuracy"][best_idx],
    res["std_test_accuracy"][best_idx]
))

print("CV F1-macro (mean +/- std): %.3f +/- %.3f" % (
    res["mean_test_f1_macro"][best_idx],
    res["std_test_f1_macro"][best_idx]
))

joblib.dump(grid.best_estimator_, "naive_bayes_pipeline.joblib")
print("Saved: naive_bayes_pipeline.joblib")
