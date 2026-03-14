import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AgriSense AI",
    page_icon="🌾",
    layout="wide"
)

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("final_dataset.csv")

# Convert columns to numeric
df["Rainfall"] = pd.to_numeric(df["Rainfall"], errors="coerce")
df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
df["Pesticides"] = pd.to_numeric(df["Pesticides"], errors="coerce")
df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

df.dropna(inplace=True)

# -----------------------------
# MODEL TRAINING
# -----------------------------
X = df[["Rainfall","Temperature","Pesticides"]]
y = df["Yield"]

model = RandomForestRegressor()
model.fit(X, y)

# -----------------------------
# HEADER
# -----------------------------
st.title("🌾 AgriSense AI")
st.subheader("Smart Crop Yield Prediction Platform")

st.write(
"""
AgriSense AI uses **Machine Learning** to predict crop yield based on
environmental factors like rainfall, temperature, and pesticide usage.

This system helps farmers and agricultural planners make **data-driven decisions**.
"""
)

st.markdown("---")

# -----------------------------
# INPUT SECTION
# -----------------------------
st.header("Enter Agricultural Data")

col1, col2, col3 = st.columns(3)

with col1:
    rainfall = st.number_input("🌧 Rainfall (mm)", min_value=0.0)

with col2:
    temperature = st.number_input("🌡 Temperature (°C)", min_value=-10.0)

with col3:
    pesticides = st.number_input("🧪 Pesticides Usage", min_value=0.0)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🚀 Predict Crop Yield"):

    prediction = model.predict([[rainfall, temperature, pesticides]])

    st.success(f"🌱 Predicted Crop Yield: **{round(prediction[0],2)}**")

from sklearn.metrics import r2_score, mean_absolute_error

y_pred = model.predict(X)

st.markdown("### Model Performance")

st.write("Mean Absolute Error:", round(mean_absolute_error(y, y_pred),2))
st.write("R2 Score:", round(r2_score(y, y_pred),2))

# -----------------------------
# DATA VISUALIZATION
# -----------------------------
st.markdown("---")
st.header("Agricultural Data Insights")

st.line_chart(df[["Rainfall","Temperature","Pesticides"]])

st.markdown("### Dataset Preview")

st.dataframe(df.head())

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.write("Developed by **Shrutika Darade** | AI & Data Science Internship Project")
if st.button("Predict Yield"):
    prediction = model.predict([[rainfall, temperature, pesticides]])
    st.success(f"Predicted Crop Yield: {round(prediction[0],2)}")


