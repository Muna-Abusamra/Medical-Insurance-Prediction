import streamlit as st
import pandas as pd
st.set_page_config(page_title="Insurance Cost Predictor", page_icon="💎", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0B1426 0%, #1A1F3A 50%, #0B1426 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #16213E 0%, #0B1426 100%);
    border-right: 1px solid #D4AF3740;
}
.main-title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #D4AF37, #F5E6A8, #D4AF37);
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

st.markdown('<div class="main-title">💎 Medical Insurance Cost Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Machine Learning System · Regression Models</div>', unsafe_allow_html=True)
# ---------- Sidebar ----------
st.sidebar.markdown("## 💎 Insurance ML")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
     "🔮 Predict Insurance Cost"]
)

st.sidebar.markdown("---")
st.sidebar.caption("An-Najah National University · ML Project")

if page == "🔮 Predict Insurance Cost":
    st.header("🔮 Predict Insurance Cost")
    st.write("Enter the policyholder's information to estimate their annual medical insurance charges.")

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 64, 30)
        bmi = st.number_input("BMI", min_value=16.0, max_value=48.5, value=30.0, step=0.1)
        children = st.slider("Number of children", 0, 5, 0)
    with col2:
        gender = st.selectbox("Gender", ["male", "female"])
        smoker = st.selectbox("Smoker", ["no", "yes"])
        region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

    input_df = pd.DataFrame([{
        "age": age, "bmi": bmi, "children": children,
        "gender": gender, "smoker": smoker, "region": region
    }])

    st.subheader("Policyholder data")
    st.dataframe(input_df, hide_index=True)
    st.markdown("---")

if st.button("🔮 Predict Insurance Cost"):
    # Load the trained model
    # Make prediction
    # Display the predicted charges

    pass