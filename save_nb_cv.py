"""Saves the Naive Bayes cross-validation results (accuracy / F1) to nb_cv_results.csv.
Same setup as train_naive_bayes.py: 5-fold stratified CV on train.csv only."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM, CAT = ["age", "bmi", "children"], ["gender", "smoker", "region"]
train = pd.read_csv("train.csv")
y = pd.cut(train["charges"], [-np.inf, 10_000, 20_000, np.inf],
           labels=["Low", "Medium", "High"]).astype(str)

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(Pipeline([("prep", prep), ("model", GaussianNB())]),
                    {"model__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 0.3, 1.0]}, cv=cv,
                    scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}, refit="accuracy")
grid.fit(train[NUM + CAT], y)
r, i = grid.cv_results_, grid.best_index_
row = {"Model": "Naive Bayes",
       "CV Accuracy mean": r["mean_test_accuracy"][i], "CV Accuracy std": r["std_test_accuracy"][i],
       "CV F1 (macro) mean": r["mean_test_f1_macro"][i], "CV F1 (macro) std": r["std_test_f1_macro"][i],
       "Best params": grid.best_params_}
pd.DataFrame([row]).round(4).to_csv("nb_cv_results.csv", index=False)
print(pd.DataFrame([row]).T)
