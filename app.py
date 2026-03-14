import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("final_dataset.csv")

# Convert to numeric
df["Rainfall"] = pd.to_numeric(df["Rainfall"], errors="coerce")
df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
df["Pesticides"] = pd.to_numeric(df["Pesticides"], errors="coerce")
df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

df.dropna(inplace=True)

# Features and target
X = df[["Rainfall","Temperature","Pesticides"]]
y = df["Yield"]

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🌾 Crop Yield Prediction System")

st.write("Predict crop yield using rainfall, temperature and pesticide usage.")

rainfall = st.number_input("Enter Rainfall")
temperature = st.number_input("Enter Temperature")
pesticides = st.number_input("Enter Pesticides Usage")

if st.button("Predict Yield"):
    prediction = model.predict([[rainfall, temperature, pesticides]])
    st.success(f"Predicted Crop Yield: {round(prediction[0],2)}")