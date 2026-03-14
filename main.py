import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# LOAD DATASETS
# -----------------------------
rainfall = pd.read_csv("rainfall.csv")
temp = pd.read_csv("temp.csv")
pesticides = pd.read_csv("pesticides.csv")
yield_data = pd.read_csv("yield.csv")

# Remove hidden spaces
rainfall.columns = rainfall.columns.str.strip()
temp.columns = temp.columns.str.strip()
pesticides.columns = pesticides.columns.str.strip()
yield_data.columns = yield_data.columns.str.strip()

# Rename columns
rainfall.rename(columns={
    "Area": "Country",
    "Year": "Year",
    "average_rain_fall_mm_per_year": "Rainfall"
}, inplace=True)

temp.rename(columns={
    "country": "Country",
    "year": "Year",
    "avg_temp": "Temperature"
}, inplace=True)

pesticides.rename(columns={
    "Area": "Country",
    "Year": "Year",
    "Value": "Pesticides"
}, inplace=True)

yield_data.rename(columns={
    "Area": "Country",
    "Year": "Year",
    "Item": "Crop",
    "Value": "Yield"
}, inplace=True)

# Keep only useful columns
rainfall = rainfall[["Country","Year","Rainfall"]]
temp = temp[["Country","Year","Temperature"]]
pesticides = pesticides[["Country","Year","Pesticides"]]
yield_data = yield_data[["Country","Year","Crop","Yield"]]

# -----------------------------
# MERGE DATASETS
# -----------------------------
df = yield_data.merge(rainfall, on=["Country","Year"], how="left")
df = df.merge(temp, on=["Country","Year"], how="left")
df = df.merge(pesticides, on=["Country","Year"], how="left")

df.dropna(inplace=True)

print(df.head())
print("Shape:", df.shape)

# Save dataset
df.to_csv("final_dataset.csv", index=False)

# -----------------------------
# CLEAN NUMERIC DATA
# -----------------------------
df["Rainfall"] = pd.to_numeric(df["Rainfall"], errors="coerce")
df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
df["Pesticides"] = pd.to_numeric(df["Pesticides"], errors="coerce")
df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

df.dropna(inplace=True)
print("Cleaned dataset shape:", df.shape)

# -----------------------------
# MACHINE LEARNING MODEL
# -----------------------------
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("\nTraining Machine Learning Model...")

X = df[["Rainfall","Temperature","Pesticides"]]
y = df["Yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# -----------------------------
# VISUALIZATION (AUTO CLOSE)
# -----------------------------
def show_graph(x, y, title):
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=x, y=y)
    plt.title(title)
    plt.show(block=False)
    plt.pause(2)
    plt.close()

show_graph(df["Rainfall"], df["Yield"], "Rainfall vs Crop Yield")
show_graph(df["Temperature"], df["Yield"], "Temperature vs Crop Yield")
show_graph(df["Pesticides"], df["Yield"], "Pesticides vs Crop Yield")

# -----------------------------
# DEMO PREDICTION SYSTEM
# -----------------------------
print("\n--- Crop Yield Prediction Demo ---")

rain = float(input("Enter Rainfall: "))
temp = float(input("Enter Temperature: "))
pest = float(input("Enter Pesticides usage: "))

prediction = model.predict([[rain, temp, pest]])
print("Predicted Crop Yield:", round(prediction[0],2))