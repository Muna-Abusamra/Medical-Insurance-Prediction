import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FEATURES = ["age", "bmi", "children", "gender", "smoker", "region"]
LABELS = ["Low", "Medium", "High"]
BINS = [-np.inf, 10_000, 20_000, np.inf]

model = joblib.load("naive_bayes_pipeline.joblib")

test = pd.read_csv("test.csv")
test["charges_category"] = pd.cut(test["charges"], bins=BINS, labels=LABELS).astype(str)
X_test, y_test = test[FEATURES], test["charges_category"]

proba = model.predict_proba(X_test)
print("Class order in the model:", list(model.classes_))

auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=model.classes_)
print("Macro AUC (One-vs-Rest): %.3f" % auc)
for i, c in enumerate(model.classes_):
    print("  AUC", c, ": %.3f" % roc_auc_score((y_test == c).astype(int), proba[:, i]))

    # ---------- Plots ----------
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

# 1) ROC curves (one per class, One-vs-Rest)
plt.figure(figsize=(6, 5))
for i, c in enumerate(model.classes_):
    y_bin = (y_test == c).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
    plt.plot(fpr, tpr, label="%s (AUC = %.3f)" % (c, roc_auc_score(y_bin, proba[:, i])))
plt.plot([0, 1], [0, 1], "k--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Naive Bayes - ROC curves (One-vs-Rest)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("nb_roc_curves.png", dpi=150)
plt.close()

# 2) Confusion matrix
y_pred = model.predict(X_test)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=LABELS, cmap="Blues")
plt.title("Naive Bayes - Confusion matrix (test set)")
plt.tight_layout()
plt.savefig("nb_confusion_matrix.png", dpi=150)
plt.close()
print("Saved: nb_roc_curves.png, nb_confusion_matrix.png")
# ---------- Save test results to CSV ----------
from sklearn.metrics import accuracy_score, classification_report

report = classification_report(y_test, y_pred, labels=LABELS, output_dict=True)
rows = []
for c in LABELS:
    rows.append({
        "Class": c,
        "Precision": report[c]["precision"],
        "Recall": report[c]["recall"],
        "F1": report[c]["f1-score"],
        "Support": int(report[c]["support"]),
        "AUC (OvR)": roc_auc_score((y_test == c).astype(int), proba[:, list(model.classes_).index(c)]),
    })
rows.append({
    "Class": "Overall (macro)",
    "Precision": report["macro avg"]["precision"],
    "Recall": report["macro avg"]["recall"],
    "F1": report["macro avg"]["f1-score"],
    "Support": int(report["macro avg"]["support"]),
    "AUC (OvR)": auc,
})
results_df = pd.DataFrame(rows)
results_df["Accuracy"] = accuracy_score(y_test, y_pred)
results_df.round(3).to_csv("nb_test_results.csv", index=False)
print(results_df.round(3).to_string(index=False))
print("Saved: nb_test_results.csv")