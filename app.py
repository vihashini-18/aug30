import streamlit as st
import pandas as pd
import pickle

# Load trained models
with open("models.pkl", "rb") as f:
    models = pickle.load(f)

# Load feature columns
feature_cols = pd.read_csv("feature_cols.csv")['col'].tolist()

# Define numerical and categorical columns
numerical_cols = ['number of adults', 'number of children', 'number of weekend nights', 
                  'number of week nights', 'special requests', 'lead time', 'average price', 'repeated', 'P-C', 'P-not-C', 'car parking space']

categorical_cols = {
    'type of meal': ['Meal Plan 1', 'Meal Plan 2', 'Meal Plan 3', 'Not Selected'],
    'room type': ['Room_Type 1','Room_Type 2','Room_Type 4','Room_Type 5','Room_Type 6','Room_Type 7'],
    'market segment type': ['Complementary','Corporate','Offline','Online']
}

st.title("Hotel Booking Prediction")

# Collect numerical input
user_input = {}
for col in numerical_cols:
    user_input[col] = st.number_input(col, value=0.0)

# Collect categorical input
for col, cats in categorical_cols.items():
    user_input[col] = st.selectbox(col, cats)

# Convert to DataFrame
input_df = pd.DataFrame([user_input])

# One-hot encode categorical columns like training
input_encoded = pd.get_dummies(input_df, columns=categorical_cols.keys())

# Add missing columns from training
for col in feature_cols:
    if col not in input_encoded.columns:
        input_encoded[col] = 0
# Keep column order same as training
input_encoded = input_encoded[feature_cols]

st.subheader("Model Predictions")

# Predict with each model
for name, model in models.items():
    if st.button(f"Predict with {name}"):
        pred = model.predict(input_encoded)[0]
        st.write(f"{name} Prediction:", "Canceled" if pred == 1 else "Not Canceled")
