# app.py

import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("🏠 House Price Predictor (India)")
st.markdown("Estimate house prices based on size, BHK, and bathrooms")

# Input fields
sqft = st.number_input("Enter Total Square Feet", min_value=300, max_value=10000, value=1000)
bath = st.number_input("Enter Number of Bathrooms", min_value=1, max_value=10, value=2)
bhk = st.number_input("Enter Number of Bedrooms (BHK)", min_value=1, max_value=10, value=2)

# Predict button
if st.button("Predict Price"):
    input_data = np.array([[sqft, bath, bhk]])
    prediction = model.predict(input_data)[0]
    st.success(f"💰 Estimated Price: ₹{prediction:.2f} Lakhs")
