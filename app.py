import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# ---------------------------
# Load and prepare the data
# ---------------------------
# Replace with your dataset path
data = pd.read_csv("C:/Users/USER/Desktop/JUST/bmi_train.csv")   # File should have Height, Weight, Index (+ optional Gender)

# If Gender column not present in your dataset, generate synthetic one for demo
if "Gender" not in data.columns:
    import numpy as np
    np.random.seed(42)
    data["Gender"] = np.random.choice(["Male", "Female"], size=len(data))

# Encode gender
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

X = data[["Gender", "Height", "Weight"]]
y = data["Index"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump((model, le), "bmi_model.pkl")

# ---------------------------
# Streamlit App
# ---------------------------
st.title("BMI Prediction App 🏃‍♂️🍎")

# User inputs
gender = st.selectbox("Select Gender", ["Male", "Female"])
height = st.number_input("Enter Height (cm)", min_value=100, max_value=250, step=1)
weight = st.number_input("Enter Weight (kg)", min_value=20, max_value=200, step=1)

if st.button("Predict BMI Category"):
    # Load model
    model, le = joblib.load("bmi_model.pkl")

    # Encode gender
    gender_encoded = le.transform([gender])[0]

    # Make prediction
    input_data = pd.DataFrame([[gender_encoded, height, weight]], columns=["Gender", "Height", "Weight"])
    prediction = model.predict(input_data)[0]

    # BMI Index meaning (as per dataset)
    categories = {
        0: "Extremely Weak",
        1: "Weak",
        2: "Normal",
        3: "Overweight",
        4: "Obesity",
        5: "Extreme Obesity"
    }

    st.success(f"Predicted BMI Category: {categories.get(prediction, 'Unknown')} ✅")
