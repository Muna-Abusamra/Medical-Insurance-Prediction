"""
Naive Bayes (Classification) على charges_category
- يستخدم نفس train.csv / test.csv (نفس الـ split تبع المشروع، random_state=42)
- ما بيغيّر عمود charges ولا بيمس الـ Regression
- الـ Test Set بينستخدم مرة وحدة فقط بالآخر
شغّليه من نفس المجلد اللي فيه train.csv و test.csv:  python train_naive_bayes.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
NUM_FEATURES = ["age", "bmi", "children"]            # نفس الـ Regression (بدون wellness_score)
CAT_FEATURES = ["gender", "smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES
LABELS = ["Low", "Medium", "High"]
BINS = [-np.inf, 10_000, 20_000, np.inf]             # حدود توضيحية، عدّليها إذا اتفقتوا على غيرها


def add_category(df):
    df = df.copy()
    df["charges_category"] = pd.cut(df["charges"], bins=BINS, labels=LABELS).astype(str)
    return df


train = add_category(pd.read_csv("train.csv"))
test = add_category(pd.read_csv("test.csv"))
train.to_csv("train_with_category.csv", index=False)
test.to_csv("test_with_category.csv", index=False)


X_train, y_train = train[FEATURES], train["charges_category"]
X_test, y_test = test[FEATURES], test["charges_category"]

print("Train class counts:\n", y_train.value_counts(), "\n")

# Preprocessing: نفس خطوات Sara بس مع Imputer لأنه bmi و children فيهم NaN
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), NUM_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
])

nb_pipeline = Pipeline([("prep", preprocessor), ("model", GaussianNB())])

# 5-Fold CV + GridSearchCV على الـ Training فقط
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(
    nb_pipeline,
    param_grid={"model__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 0.3, 1.0]},
    cv=cv, scoring="accuracy",
)
grid.fit(X_train, y_train)

best_idx = grid.best_index_
print("Best params:", grid.best_params_)
print("CV Accuracy (mean +/- std): %.3f +/- %.3f" % (
    grid.cv_results_["mean_test_score"][best_idx],
    grid.cv_results_["std_test_score"][best_idx]))

# التقييم النهائي على الـ Test مرة وحدة
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
print("\nTest Accuracy: %.3f" % accuracy_score(y_test, y_pred))
print("Majority-class baseline: %.3f" % (y_test == y_train.mode()[0]).mean())
print("\n", classification_report(y_test, y_pred, labels=LABELS))
print("Confusion matrix (rows=actual, cols=predicted) [Low, Medium, High]:\n",
      confusion_matrix(y_test, y_pred, labels=LABELS))

joblib.dump(best_model, "naive_bayes_pipeline.joblib")
print("\nSaved: naive_bayes_pipeline.joblib")