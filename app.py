import streamlit as st
import pandas as pd
import joblib

# Set up the page
st.set_page_config(page_title="Predictive Maintenance", layout="wide")
st.title("Predictive Maintenance Dashboard")

# Load the model and data
model = joblib.load("failure_model.pkl")
df = pd.read_csv("sensor_data.csv")

# Get the most recent reading
latest = df.iloc[-1:]
features = ["temperature", "vibration", "pressure", "current", "rpm"]

# Make a prediction
prob = model.predict_proba(latest[features])[0][1]

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Live Failure Probability")
    st.metric(label="Probability (Next 24h)", value=f"{prob:.1%}")
    
    if prob > 0.7:
        st.error("ALERT: Failure probability exceeds 70% threshold! Send email!")
    else:
        st.success("Equipment operating normally")

with col2:
    st.subheader("Sensor Readings (Last 200 samples)")
    st.line_chart(df.set_index("timestamp")[features].tail(200))

st.caption(f"Last reading at: {latest['timestamp'].values[0]}")