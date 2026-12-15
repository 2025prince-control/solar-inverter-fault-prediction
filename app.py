
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier


# -------------------------------
# Project paths
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "inverter_model.pkl"
DATA_PATH = BASE_DIR / "data" / "inverter_data.csv"
ALERT_THRESHOLD = 0.40


# -------------------------------
# Page configuration
# -------------------------------

st.set_page_config(
    page_title="Solar Inverter Fault Prediction",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Solar Inverter Fault Prediction")

st.write(
    "Predict whether a solar inverter will "
    "experience a fault on the next day."
)


# -------------------------------
# Load model and dataset
# -------------------------------

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        # Fallback if the pickled model was built with a different scikit-learn version
        data = pd.read_csv(DATA_PATH)
        features = ["temperature", "voltage_ripple", "load_percent", "unit_age"]
        train_end = int(len(data) * 0.70)
        clf = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        clf.fit(data[features].iloc[:train_end], data["fault_next_day"].iloc[:train_end])
        return clf


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    df = load_dataset()

    st.success("Trained model loaded successfully!")

except Exception as e:
    st.error(f"Could not load model or dataset: {e}")
    st.stop()


# -------------------------------
# Prediction section
# -------------------------------

st.header("Enter Sensor Readings")

with st.form("prediction_form"):

    col1, col2 = st.columns(2, gap="large")

    with col1:
        temperature = st.slider(
            "Temperature (°C)",
            min_value=20.0,
            max_value=110.0,
            value=65.0,
            step=0.5
        )

        load_percent = st.slider(
            "Load Percentage (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=1.0
        )

    with col2:
        voltage_ripple = st.slider(
            "Voltage Ripple (V)",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.1
        )

        unit_age = st.slider(
            "Unit Age (Years)",
            min_value=1.0,
            max_value=25.0,
            value=8.0,
            step=1.0
        )

    submitted = st.form_submit_button("Predict Fault", type="primary")


# -------------------------------
# Display prediction
# -------------------------------

if submitted:

    input_data = pd.DataFrame(
        [[
            temperature,
            voltage_ripple,
            load_percent,
            unit_age
        ]],
        columns=[
            "temperature",
            "voltage_ripple",
            "load_percent",
            "unit_age"
        ]
    )

    try:
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Fault Probability",
            f"{probability * 100:.2f}%",
            delta=f"Threshold: {ALERT_THRESHOLD * 100:.0f}%",
            delta_color="off"
        )

        if probability >= ALERT_THRESHOLD:
            st.error(
                f"⚠️ Fault Alert: Predicted fault probability ({probability * 100:.2f}%) "
                f"is at or above the {ALERT_THRESHOLD * 100:.0f}% alert level. Dispatch technician."
            )
        else:
            st.success(
                f"✅ Normal Operation: Predicted fault probability ({probability * 100:.2f}%) "
                f"is below the {ALERT_THRESHOLD * 100:.0f}% alert level."
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# -------------------------------
# Dataset preview
# -------------------------------

st.divider()

st.header("Dataset Preview")

st.write(f"Total records: {len(df):,}")

st.dataframe(
    df.head(10),
    width="stretch"
)
