import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ---------------------------
# Load dataset
# ---------------------------
@st.cache_data
def load_data():
    # Make sure bmi.csv is in the same folder as app.py
    df = pd.read_csv("bmi.csv")
    if "Gender" not in df.columns:
        import numpy as np
        np.random.seed(42)
        df["Gender"] = np.random.choice(["Male", "Female"], size=len(df))
    return df

data = load_data()

# Encode gender
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])

X = data[["Gender", "Height", "Weight"]]
y = data["Index"]

# Train model (once, not every button click)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# ---------------------------
# Streamlit App UI
# ---------------------------
st.title("BMI Prediction App 🏃‍♂️🍎")

# User input
gender = st.selectbox("Select Gender", ["Male", "Female"])
height = st.number_input("Enter Height (cm)", min_value=100, max_value=250, step=1)
weight = st.number_input("Enter Weight (kg)", min_value=20, max_value=200, step=1)

# Predict
if st.button("Predict BMI Category"):
    gender_encoded = le.transform([gender])[0]
    input_data = pd.DataFrame([[gender_encoded, height, weight]], 
                              columns=["Gender", "Height", "Weight"])
    prediction = model.predict(input_data)[0]

    categories = {
        0: "Extremely Weak",
        1: "Weak",
        2: "Normal",
        3: "Overweight",
        4: "Obesity",
        5: "Extreme Obesity"
    }

    st.success(f"Predicted BMI Category: {categories.get(prediction, 'Unknown')} ✅")

# Show dataset preview
with st.expander("📊 Preview Dataset"):
    st.dataframe(data.head())
