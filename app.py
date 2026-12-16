from pathlib import Path

import streamlit.components.v1 as components
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

import theme as T

st.set_page_config(page_title="Insurance ML", page_icon="💎", layout="wide")
T.inject()

BASE = Path(__file__).resolve().parent
OUT = BASE / "regression_outputs"
REG = ["SVM (SVR)", "Random Forest", "XGBoost", "Decision Tree"]
FILES = {"SVM (SVR)": "svm_svr", "Random Forest": "random_forest",
         "XGBoost": "xgboost", "Decision Tree": "decision_tree"}
NB = "Naive Bayes"
FEATS = ["age", "bmi", "children", "gender", "smoker", "region"]
LABELS = ["Low", "Medium", "High"]
BANDS = {"Low": "under $10,000", "Medium": "$10,000 to $20,000", "High": "over $20,000"}


def categorize(s):
    return pd.cut(s, [-np.inf, 10_000, 20_000, np.inf], labels=LABELS).astype(str)


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data():
    df = pd.concat([pd.read_csv(BASE / "train.csv"), pd.read_csv(BASE / "test.csv")], ignore_index=True)
    df["category"] = categorize(df["charges"])
    return df


@st.cache_data
def load_results():
    metrics = pd.read_csv(OUT / "regression_metrics.csv").set_index("Model")
    cv = pd.read_csv(BASE / "cv_results.csv")
    cv = cv[cv["Target"] == "charges"].assign(Model=lambda d: d["Model"].replace({"SVR": "SVM (SVR)"})).set_index("Model")
    fi = pd.read_csv(OUT / "feature_importance.csv")
    # merge one-hot columns back into the original feature (smoker_yes + smoker_no -> smoker)
    fi["Feature"] = fi["Feature"].map(
        lambda f: f.split("__")[1].rsplit("_", 1)[0] if f.startswith("cat__") else f.split("__")[1])
    fi = fi.groupby(["Model", "Feature"], as_index=False)["Importance"].sum()
    preds = pd.read_csv(OUT / "regression_test_predictions.csv")
    nb_cv = pd.read_csv(BASE / "nb_cv_results.csv").iloc[0] if (BASE / "nb_cv_results.csv").exists() else None
    nb_test = pd.read_csv(BASE / "nb_test_results.csv")
    return metrics, cv, fi, preds, nb_cv, nb_test


@st.cache_resource
def load_models():
    models = {NB: joblib.load(BASE / "naive_bayes_pipeline.joblib")}
    for name, f in FILES.items():
        models[name] = joblib.load(OUT / "models" / f"{f}.joblib")
    return models


@st.cache_data
def nb_eval():
    model = load_models()[NB]
    test = pd.read_csv(BASE / "test.csv")
    y = categorize(test["charges"]).to_numpy()
    return y, model.predict(test[FEATS]), model.predict_proba(test[FEATS]), list(model.classes_)


# ---------------------------------------------------------------- pages
def go(page):
    st.session_state["nav"] = page


def page_overview():
    df = load_data()
    metrics, cv, fi, preds, nb_cv, nb_test = load_results()
    smoker = df.loc[df.smoker == "yes", "charges"].mean()
    non = df.loc[df.smoker == "no", "charges"].mean()
    best = metrics["RMSE"].idxmin()

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(f"""<div class="hero">
            <div class="hero-title">Smoking more than doubles the yearly cost of a health policy.</div>
            <p class="hero-sub">Across {len(df):,} policyholders, smokers average ${smoker:,.0f} a year and
            non-smokers ${non:,.0f}. Five models learned this pattern. The most accurate one lands within
            ${metrics.loc[best, "MAE"]:,.0f} of the true charge on average.</p></div>""", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        b1.button("Estimate a policy", type="primary", on_click=go, args=("Estimate a policy",), width="stretch")
        b2.button("Compare the models", on_click=go, args=("Model comparison",), width="stretch")
    with right:
     components.html(
        T.hero_art(smoker, non),
        height=440,
        scrolling=False
    )

    T.stat_strip([("Policyholders", f"{len(df):,}"), ("Best regression model", best),
                  ("Test R²", f"{metrics.loc[best, 'R2']:.3f}"),
                  ("Test RMSE", f"${metrics.loc[best, 'RMSE']:,.0f}"),
                  ("Naive Bayes accuracy", f"{nb_test['Accuracy'].iloc[0]:.1%}")])

    st.subheader("Model leaderboard")
    st.caption("Test error in dollars (RMSE), lower is better. The four models finish close together.")
    ranked = metrics.loc[REG].sort_values("RMSE")
    rows = "".join(
        f'<div class="lb-row{" lb-best" if i == 0 else ""}"><span class="lb-rank">{i + 1}</span>'
        f'<span class="lb-name">{m}</span><span class="lb-bar"><span class="lb-fill" style="width:{r.RMSE / ranked.RMSE.max() * 100:.0f}%"></span></span>'
        f'<span class="lb-val">${r.RMSE:,.0f}</span><span class="lb-r2">R² {r.R2:.3f}</span></div>'
        for i, (m, r) in enumerate(ranked.iterrows()))
    st.markdown(f'<div class="lb">{rows}</div>', unsafe_allow_html=True)

    st.subheader("How the models were built")
    st.markdown("""<div class="steps">
        <div class="step"><b>1. Clean</b><p>Fixed prices stored as text, mixed labels for gender and smoker,
        impossible ages and BMI values, and duplicate rows.</p></div>
        <div class="step"><b>2. Train and tune</b><p>Five-fold cross-validation on 70% of the data, with a grid
        search for every model.</p></div>
        <div class="step"><b>3. Test once</b><p>Each tuned model is scored a single time on the 30% it has
        never seen.</p></div></div>""", unsafe_allow_html=True)


def page_explore():
    df = load_data()
    st.title("Data explorer")
    tabs = st.tabs(["Dataset", "Charges", "Relationships", "Groups", "Class balance"])

    with tabs[0]:
        T.stat_strip([("Rows", f"{len(df):,}"), ("Features", "6"), ("Target", "charges"),
                      ("Missing values", f"{int(df[FEATS].isna().sum().sum())}")])
        st.markdown("**Features:** age, bmi, children (numeric); gender, smoker, region (categorical). "
                    "**Target:** `charges`, the yearly cost of the policy in dollars.")
        missing = pd.DataFrame({"Missing": df[FEATS].isna().sum(),
                                "Labelled unknown": [(df[c] == "unknown").sum() if df[c].dtype == object else 0
                                                     for c in FEATS]})
        c1, c2 = st.columns([1, 1.4])
        c1.caption("Missing and unknown values (handled in the preprocessing pipeline)")
        c1.dataframe(missing, width="stretch")
        c2.caption("Summary of numeric columns")
        c2.dataframe(df[["age", "bmi", "children", "charges"]].describe().round(1), width="stretch")

    with tabs[1]:
        T.show(alt.Chart(df).mark_bar(opacity=.92).encode(
            alt.X("charges:Q", bin=alt.Bin(maxbins=40), title="Annual charges ($)"),
            alt.Y("count()", title="Policyholders"),
            alt.Color("smoker:N", scale=T.SMOKER, title="Smoker")))
        st.caption("Most policies cost under $20,000. The long right tail is almost entirely smokers.")

    with tabs[2]:
        x = st.selectbox("Compare charges against", ["age", "bmi"])
        T.show(alt.Chart(df.dropna(subset=[x])).mark_circle(size=38, opacity=.6).encode(
            alt.X(f"{x}:Q", title=x, scale=alt.Scale(zero=False)),
            alt.Y("charges:Q", title="Annual charges ($)"),
            alt.Color("smoker:N", scale=T.SMOKER, title="Smoker"),
            tooltip=[x, "charges", "smoker"]), height=380)

    with tabs[3]:
        g = st.selectbox("Average charges by", ["smoker", "region", "gender", "children"])
        T.show(alt.Chart(df.dropna(subset=[g])).mark_bar(color=T.GOLD).encode(
            alt.X(f"{g}:N", title=g, axis=alt.Axis(labelAngle=0)),
            alt.Y("mean(charges):Q", title="Average charges ($)"),
            tooltip=[alt.Tooltip("mean(charges):Q", format=",.0f")]))

    with tabs[4]:
        counts = df["category"].value_counts().reindex(LABELS).rename_axis("Category").reset_index(name="Policyholders")
        T.show(alt.Chart(counts).mark_bar(color=T.GOLD).encode(
            alt.X("Category:N", sort=LABELS, axis=alt.Axis(labelAngle=0)), alt.Y("Policyholders:Q"),
            tooltip=["Category", "Policyholders"]), height=300)
        T.note("Naive Bayes needs classes, so charges are grouped into <b>Low</b> (under $10,000), "
               "<b>Medium</b> ($10,000 to $20,000) and <b>High</b> (over $20,000). "
               "Medium is the largest group, so a model that always guessed Medium would already be right "
               f"{counts.Policyholders.max() / counts.Policyholders.sum():.0%} of the time.")


def page_compare():
    metrics, cv, fi, preds, nb_cv, nb_test = load_results()
    st.title("Model comparison")
    st.caption("Cross-validation uses the 70% training split. The test set is scored once, after tuning.")

    table = pd.DataFrame({
        "CV RMSE (mean ± std)": [f"${cv.loc[m, 'CV RMSE mean']:,.0f} ± {cv.loc[m, 'CV RMSE std']:,.0f}" for m in REG],
        "Test RMSE": [f"${metrics.loc[m, 'RMSE']:,.0f}" for m in REG],
        "Test MAE": [f"${metrics.loc[m, 'MAE']:,.0f}" for m in REG],
        "Test R²": [f"{metrics.loc[m, 'R2']:.3f}" for m in REG]}, index=REG)
    st.subheader("Regression models")
    st.dataframe(table, width="stretch")

    long = pd.DataFrame([{"Model": m, "Stage": s, "RMSE": v} for m in REG for s, v in
                         [("Cross-validation", cv.loc[m, "CV RMSE mean"]), ("Test", metrics.loc[m, "RMSE"])]])
    T.show(alt.Chart(long).mark_bar().encode(
        alt.X("Model:N", sort=REG, axis=alt.Axis(labelAngle=0), title=None),
        alt.Y("RMSE:Q", title="RMSE ($), lower is better"),
        alt.Color("Stage:N", scale=alt.Scale(domain=["Cross-validation", "Test"], range=[T.STEEL, T.GOLD]), title=None),
        xOffset="Stage:N", tooltip=["Model", "Stage", alt.Tooltip("RMSE:Q", format=",.0f")]))

    best_test, best_cv = metrics["RMSE"].idxmin(), cv.loc[REG, "CV RMSE mean"].idxmin()
    spread = cv.loc[best_cv, "CV RMSE std"]
    extra = ""
    if best_cv != best_test:
        gap = cv.loc[best_test, "CV RMSE mean"] - cv.loc[best_cv, "CV RMSE mean"]
        extra = (f" {best_cv} had the lowest cross-validation error, but only ${gap:,.0f} ahead of {best_test}, "
                 f"far less than the fold-to-fold spread of about ±${spread:,.0f}. The top models are close to a tie.")
    T.note(f"<b>Best model: {best_test}.</b> It has the lowest test error (RMSE ${metrics.loc[best_test, 'RMSE']:,.0f}, "
           f"R² {metrics.loc[best_test, 'R2']:.3f}).{extra}")

    st.subheader("Naive Bayes (classification)")
    t = nb_test.set_index("Class")
    cvrow = nb_cv
    items = []
    if cvrow is not None:
        items += [("CV accuracy", f"{cvrow['CV Accuracy mean']:.3f} ± {cvrow['CV Accuracy std']:.3f}"),
                  ("CV F1 (macro)", f"{cvrow['CV F1 (macro) mean']:.3f} ± {cvrow['CV F1 (macro) std']:.3f}")]
    items += [("Test accuracy", f"{t['Accuracy'].iloc[0]:.3f}"), ("Test F1 (macro)", f"{t.loc['Overall (macro)', 'F1']:.3f}"),
              ("Test AUC (macro)", f"{t.loc['Overall (macro)', 'AUC (OvR)']:.3f}")]
    T.stat_strip(items)
    st.caption("Naive Bayes predicts a cost band, so it is scored with accuracy and F1 rather than RMSE and cannot be ranked against the four regressors.")


def page_details():
    metrics, cv, fi, preds, nb_cv, nb_test = load_results()
    st.title("Model details")
    name = st.selectbox("Model", REG + [NB])

    if name == NB:
        y, pred, proba, classes = nb_eval()
        t = nb_test.set_index("Class")
        T.stat_strip([("Test accuracy", f"{t['Accuracy'].iloc[0]:.1%}"), ("F1 (macro)", f"{t.loc['Overall (macro)', 'F1']:.3f}"),
                      ("AUC (macro)", f"{t.loc['Overall (macro)', 'AUC (OvR)']:.3f}")])
        cm = confusion_matrix(y, pred, labels=LABELS)
        cmdf = pd.DataFrame([{"Actual": a, "Predicted": p, "Count": int(cm[i, j])}
                             for i, a in enumerate(LABELS) for j, p in enumerate(LABELS)])
        base = alt.Chart(cmdf).encode(alt.X("Predicted:N", sort=LABELS, axis=alt.Axis(labelAngle=0)), alt.Y("Actual:N", sort=LABELS))
        heat = base.mark_rect().encode(alt.Color("Count:Q", scale=alt.Scale(range=["#141C40", T.GOLD]), legend=None))
        txt = base.mark_text(fontSize=20, fontWeight=600).encode(
            text="Count:Q", color=alt.condition(alt.datum.Count > cm.max() / 2, alt.value(T.NAVY), alt.value(T.IVORY)))
        rocs, auc_label = [], {}
        for i, c in enumerate(classes):
            yb = (y == c).astype(int)
            fpr, tpr, _ = roc_curve(yb, proba[:, i])
            auc_label[c] = f"{c} (AUC {roc_auc_score(yb, proba[:, i]):.3f})"
            rocs.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Class": auc_label[c]}))
        order = [auc_label[c] for c in LABELS]
        line = alt.Chart(pd.concat(rocs)).mark_line(strokeWidth=2.5).encode(
            alt.X("FPR:Q", title="False positive rate"), alt.Y("TPR:Q", title="True positive rate"),
            alt.Color("Class:N", scale=alt.Scale(domain=order, range=[T.STEEL, T.IVORY, T.GOLD]), title=None))
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 5], color=T.MUTED).encode(x="x", y="y")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Confusion matrix")
            T.show(heat + txt, 340)
        with c2:
            st.subheader("ROC curves")
            T.show(line + diag, 340)
        st.subheader("Per-class results")
        st.dataframe(nb_test.drop(columns="Accuracy").set_index("Class").round(3), width="stretch")
        return

    m = metrics.loc[name]
    T.stat_strip([("Test RMSE", f"${m['RMSE']:,.0f}"), ("Test MAE", f"${m['MAE']:,.0f}"), ("Test R²", f"{m['R2']:.3f}"),
                  ("CV RMSE", f"${cv.loc[name, 'CV RMSE mean']:,.0f}")])
    pcol = f"{name} prediction"
    pdf = pd.DataFrame({"Actual": preds["Actual charges"], "Predicted": preds[pcol]})
    pdf["Residual"] = pdf["Actual"] - pdf["Predicted"]
    top = float(max(pdf.Actual.max(), pdf.Predicted.max()))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Predicted against actual")
        pts = alt.Chart(pdf).mark_circle(size=34, opacity=.65, color=T.GOLD).encode(
            alt.X("Actual:Q", title="Actual charges ($)"), alt.Y("Predicted:Q", title="Predicted charges ($)"))
        ref = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(strokeDash=[5, 5], color=T.MUTED).encode(x="x", y="y")
        T.show(pts + ref, 340)
        st.caption("Points on the dashed line are perfect predictions.")
    with c2:
        st.subheader("Residuals")
        T.show(alt.Chart(pdf).mark_bar(color=T.STEEL).encode(
            alt.X("Residual:Q", bin=alt.Bin(maxbins=35), title="Actual minus predicted ($)"), alt.Y("count()", title="Policyholders")), 340)
        st.caption("A centred, narrow bell shape means errors are small and unbiased.")

    st.subheader("Feature importance")
    f = fi[fi.Model == name].sort_values("Importance", ascending=False)
    if f.empty:
        T.note("SVM does not produce built-in feature importance. See the tree-based models for the "
               "features that drive the predictions.")
    else:
        T.show(alt.Chart(f).mark_bar(color=T.GOLD).encode(
            alt.X("Importance:Q", title="Share of importance"), alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".1%")]), 260)
        T.note(f"<b>{f.Feature.iloc[0]}</b> carries {f.Importance.iloc[0]:.0%} of this model's importance, followed by "
               f"<b>{f.Feature.iloc[1]}</b> ({f.Importance.iloc[1]:.0%}). Smoking status is the strongest signal: "
               "it separates the expensive policies from the rest. Age and BMI refine the estimate within each group.")


def page_predict():
    models = load_models()
    metrics = load_results()[0]
    st.title("Estimate a policy")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        name = st.selectbox("Model", REG + [NB])
        age = st.slider("Age", 18, 64, 35)
        bmi = st.number_input("BMI", 16.0, 48.5, 28.5, 0.1)
        children = st.slider("Children", 0, 5, 1)
        a, b = st.columns(2)
        gender = a.selectbox("Gender", ["female", "male"])
        smoker = b.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    row = pd.DataFrame([{"age": age, "bmi": bmi, "children": children, "gender": gender, "smoker": smoker, "region": region}])

    with right:
        if name == NB:
            model = models[NB]
            label = model.predict(row)[0]
            st.markdown(f"""<div class="result"><div class="result-label">Predicted cost band</div>
                <div class="big-number">{label}</div>
                <div class="result-note">Yearly charges {BANDS[label]}.</div></div>""", unsafe_allow_html=True)
            probs = pd.DataFrame({"Band": model.classes_, "Probability": model.predict_proba(row)[0]})
            T.show(alt.Chart(probs).mark_bar(color=T.GOLD).encode(
                alt.X("Probability:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                alt.Y("Band:N", sort=LABELS, title=None), tooltip=["Band", alt.Tooltip("Probability:Q", format=".1%")]), 170)
        else:
            value = models[name].predict(row)[0]
            st.markdown(f"""<div class="result"><div class="result-label">Estimated yearly charges</div>
                <div class="big-number">${value:,.0f}</div>
                <div class="result-note">Typical error for {name} on unseen data: about ${metrics.loc[name, 'MAE']:,.0f}.</div></div>""",
                        unsafe_allow_html=True)

    st.subheader("All models on this policyholder")
    summary = {m: f"${models[m].predict(row)[0]:,.0f}" for m in REG}
    summary[NB] = f"{models[NB].predict(row)[0]} band"
    st.dataframe(pd.DataFrame({"Estimate": summary}), width="stretch")


# ---------------------------------------------------------------- navigation
st.sidebar.markdown('<div class="brand">Insurance ML</div><div class="brand-sub">An-Najah National University</div>',
                    unsafe_allow_html=True)
PAGES = {"Overview": page_overview, "Data explorer": page_explore, "Model comparison": page_compare,
         "Model details": page_details, "Estimate a policy": page_predict}
choice = st.sidebar.radio("Navigate", list(PAGES), key="nav", label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Medical insurance cost prediction. Five models, one honest test.")
PAGES[choice]()