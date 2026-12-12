
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ---------------- Page Configuration ----------------

st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="💎",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "regression_outputs" / "models"


# ---------------- Custom Styling ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg, #0B1426 0%, #1A1F3A 50%, #0B1426 100%
    );
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #16213E 0%, #0B1426 100%
    );
    border-right: 1px solid #D4AF3740;
}

.main-title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(
        90deg, #D4AF37, #F5E6A8, #D4AF37
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    color: #A0A8C0;
    font-size: 1.1rem;
    margin-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)


# ---------------- Load Models ----------------

@st.cache_resource
def load_models():

    models = {}

    # Classification Model
    models["Naive Bayes"] = joblib.load(
        BASE_DIR / "naive_bayes_pipeline.joblib"
    )

    # Best Regression Model
    models["SVM (SVR)"] = joblib.load(
        MODELS_DIR / "svm_svr.joblib"
    )

    return models


# ---------------- Header ----------------

st.markdown(
    '<div class="main-title">'
    '💎 Medical Insurance Cost Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning System · Classification & Regression'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- Sidebar ----------------

st.sidebar.markdown("## 💎 Insurance ML")
st.sidebar.markdown("---")

prediction_type = st.sidebar.radio(
    "Choose Prediction Type",
    [
        "Classification",
        "Regression"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "An-Najah National University · ML Project"
)


# ---------------- Input Section ----------------

st.header("👤 Policyholder Information")

st.write(
    "Enter the policyholder's information "
    "to make an insurance prediction."
)

col1, col2 = st.columns(2)

with col1:

    age = st.slider(
        "Age",
        18, 64, 30
    )

    bmi = st.number_input(
        "BMI",
        min_value=16.0,
        max_value=48.5,
        value=30.0,
        step=0.1
    )

    children = st.slider(
        "Number of children",
        0, 5, 0
    )


with col2:

    gender = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    smoker = st.selectbox(
        "Smoker",
        ["no", "yes"]
    )

    region = st.selectbox(
        "Region",
        [
            "northeast",
            "northwest",
            "southeast",
            "southwest"
        ]
    )


# ---------------- Prepare Input ----------------

input_df = pd.DataFrame([{
    "age": age,
    "bmi": bmi,
    "children": children,
    "gender": gender,
    "smoker": smoker,
    "region": region
}])


# ---------------- Display Input ----------------

st.subheader("Policyholder Data")

st.dataframe(
    input_df,
    hide_index=True,
    use_container_width=True
)

st.markdown("---")


# ---------------- Prediction Section ----------------

if prediction_type == "Classification":

    st.subheader("🔮 Insurance Category Prediction")

    st.info(
        "Naive Bayes will classify the insurance "
        "charges into Low, Medium, or High."
    )

    button_label = "Predict Insurance Category"


else:

    st.subheader("🔮 Insurance Cost Prediction")

    st.info(
        "Using the best performing Regression model: SVM (SVR)."
    )

    button_label = "Predict Insurance Cost"


# ---------------- Run Prediction ----------------

if st.button(button_label, type="primary"):

    try:

        models = load_models()

        # -------- Classification --------

        if prediction_type == "Classification":

            model = models["Naive Bayes"]

            prediction = model.predict(input_df)[0]

            st.success(
                "Prediction completed successfully!"
            )

            st.markdown(
                "### Predicted Insurance Category"
            )

            if prediction == "Low":

                st.success(
                    "🟢 Low Insurance Charges"
                )

            elif prediction == "Medium":

                st.warning(
                    "🟡 Medium Insurance Charges"
                )

            else:

                st.error(
                    "🔴 High Insurance Charges"
                )

            # Class Probabilities

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                st.markdown(
                    "### Class Probabilities"
                )

                probability_df = pd.DataFrame({
                    "Category": model.classes_,
                    "Probability": probabilities
                })

                probability_df["Probability"] = (
                    probability_df["Probability"] * 100
                ).round(2).astype(str) + "%"

                st.dataframe(
                    probability_df,
                    hide_index=True,
                    use_container_width=True
                )


        # -------- Regression --------

        else:

            # Best Regression Model: SVR

            model = models["SVM (SVR)"]

            prediction = model.predict(
                input_df
            )[0]

            st.success(
                "Prediction completed successfully!"
            )

            st.markdown(
                "### Estimated Insurance Charges"
            )

            st.metric(
                label="Predicted Annual Charges",
                value=f"${prediction:,.2f}"
            )

            st.caption(
                "Prediction generated using SVM (SVR), "
                "the best performing Regression model."
            )


    except FileNotFoundError as e:

        st.error(
            f"Model file not found: {e}"
        )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )
