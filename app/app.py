import streamlit as st
import pandas as pd
from pathlib import Path
import joblib

st.set_page_config(page_title="Stroke Prediction App", page_icon="🧠", layout="centered")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


@st.cache_resource
def load_models():
    """Loads the model and scaler into cache only once on app startup."""
    model = joblib.load(MODEL_DIR / "logistic_regression.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    return model, scaler

model, scaler = load_models()

st.title("🧠 Stroke Risk Calculator")
st.write("Enter patient data to assess stroke risk using machine learning.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Demographic Data")
    age = st.slider("Age", 0, 100, 50)
    
    # User-friendly text options instead of 0s and 1s
    ever_married_text = st.selectbox("Ever Married?", ["No", "Yes"])
    work_type_text = st.selectbox("Work Type", [
        "Private Sector", 
        "Self-Employed", 
        "Government Job", 
        "Child", 
        "Never Worked"
    ])

with col2:
    st.subheader("🩺 Health Data")
    hypertension_text = st.selectbox("Hypertension", ["No", "Yes"])
    heart_disease_text = st.selectbox("Heart Disease", ["No", "Yes"])
    
    avg_glucose_level = st.number_input("Average Glucose Level", value=100.0, step=10.0)
    bmi = st.number_input("BMI", value=25.0, step=1.0)

yes_no_map = {"No": 0, "Yes": 1}
work_type_map = {
    "Private Sector": 3, 
    "Self-Employed": 4, 
    "Government Job": 2, 
    "Child": 0, 
    "Never Worked": 1
}


if st.button("Calculate Stroke Risk", type="primary", use_container_width=True):
    
    input_data = pd.DataFrame({
        'age': [age],
        'hypertension': [yes_no_map[hypertension_text]],
        'heart_disease': [yes_no_map[heart_disease_text]],
        'ever_married': [yes_no_map[ever_married_text]],
        'work_type': [work_type_map[work_type_text]],
        'avg_glucose_level': [avg_glucose_level],
        'bmi': [bmi]
    })

    try:
        input_scaled = scaler.transform(input_data)

        # Predict using a custom recall-focused threshold 
        # CUSTOM_THRESHOLD = 0.3
        # probability = model.predict_proba(input_scaled)[0][1]
        # prediction = 1 if probability >= CUSTOM_THRESHOLD else 0

        # Predict using the model's default threshold
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        st.markdown("---")
        st.subheader("📊 Analysis Result")

        if prediction == 1:
            st.error("⚠️ Warning: **Elevated stroke risk detected**.")
            #st.write(f"Probability calculated by the model: **{probability:.2%}** (Alert Threshold: {CUSTOM_THRESHOLD:.0%})")
            st.info("A consultation with a medical professional is highly recommended.")
        else:
            st.success("✅ Low stroke risk.")
            st.write(f"Probability calculated by the model: **{probability:.2%}**")

    except ValueError as e:
        # Catches the error if the Streamlit input columns don't match the training data columns
        st.error(f"Data shape error: {e}")
        st.write("Make sure that the data you feed to the app has EXACTLY the same columns (in the same order) that you used when training the model, including the One-Hot Encoded columns!")