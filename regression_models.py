import pandas as pd
import numpy as np
from sklearn.compose import TransformedTargetRegressor

train = pd.read_csv("train.csv")

NUM_FEATURES = ["age", "bmi", "children"]
CAT_FEATURES = ["gender", "smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES

X_train = train[FEATURES]
y_train = train["charges"]

print(X_train.shape, y_train.shape)
print(X_train.isna().sum())

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), NUM_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
])

X_prep = preprocessor.fit_transform(X_train)
print(X_prep.shape)
print(preprocessor.get_feature_names_out())
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from xgboost import XGBRegressor
from sklearn.svm import SVR

cv = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate(name, model):
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    s = cross_validate(pipe, X_train, y_train, cv=cv,
                       scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"})
    rmse, r2 = -s["test_rmse"], s["test_r2"]
    print(f"{name:20s} RMSE {rmse.mean():7.1f} +/- {rmse.std():6.1f} | R2 {r2.mean():.3f} +/- {r2.std():.3f}")

evaluate("Linear Regression", LinearRegression())
evaluate("Decision Tree", DecisionTreeRegressor(random_state=42))
evaluate("Random Forest", RandomForestRegressor(random_state=42))
evaluate("XGBoost", XGBRegressor(random_state=42))

class PolyLinear(Pipeline):
    pass

poly_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("model", LinearRegression()),
])
evaluate("Polynomial (deg 2)", poly_model)
from sklearn.model_selection import GridSearchCV

results = []

def tune(name, model, param_grid, log=False):
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    if log:
        est = TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1)
        grid = {"regressor__" + k: v for k, v in param_grid.items()}
    else:
        est, grid = pipe, param_grid
    gs = GridSearchCV(est, grid, cv=cv,
                      scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    tag = " [log]" if log else ""
    print(f"{name + tag:22s} best: {gs.best_params_}")
    print(f"{'':22s} tuned RMSE {-gs.cv_results_['mean_test_score'][i]:.1f} "
          f"+/- {gs.cv_results_['std_test_score'][i]:.1f}")
    results.append({
        "Model": name,
        "Target": "log(charges)" if log else "charges",
        "CV RMSE mean": -gs.cv_results_["mean_test_score"][i],
        "CV RMSE std": gs.cv_results_["std_test_score"][i],
        "Best params": gs.best_params_,
    })
    return gs

MODELS = {
    "Linear Regression": (LinearRegression(), {}),
    "Polynomial": (Pipeline([
        ("poly", PolynomialFeatures(include_bias=False)),
        ("lin", LinearRegression()),
    ]), {"model__poly__degree": [2, 3]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=42), {
        "model__max_depth": [3, 5, 7, None],
        "model__min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (RandomForestRegressor(random_state=42), {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 5]}),
    "XGBoost": (XGBRegressor(random_state=42), {
        "model__n_estimators": [100, 200],
        "model__max_depth": [2, 3, 5],
        "model__learning_rate": [0.05, 0.1]}),
    "SVR": (SVR(), {
        "model__C": [1000, 10000, 100000],
        "model__kernel":  ["rbf"],
        "model__gamma": [0.01, "scale"]}),
}

SVR_LOG_GRID = {
    "model__C": [1, 10, 100],
    "model__kernel": ["rbf"],
    "model__gamma": [0.01, "scale"]}

for name, (model, grid) in MODELS.items():
    for log in (False, True):
        g = SVR_LOG_GRID if (name == "SVR" and log) else grid
        tune(name, model, g, log=log)

table = pd.DataFrame(results).sort_values("CV RMSE mean")
print(table.drop(columns="Best params").round(1).to_string(index=False))
table.to_csv("cv_results.csv", index=False)