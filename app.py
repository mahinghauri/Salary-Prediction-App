import streamlit as st
import pandas as pd
import joblib

# ✅ Load your trained model
model = joblib.load(r"C:\MAHIN\ML\linear_regression_model.pkl")

# 🏷️ Title
st.title("💼 Profit Prediction App")
st.write("Predict profit based on R&D Spend, Administration, Marketing Spend, and State")

# 📥 User inputs
rd = st.number_input("R&D Spend", min_value=0.0, format="%.2f")
admin = st.number_input("Administration", min_value=0.0, format="%.2f")
marketing = st.number_input("Marketing Spend", min_value=0.0, format="%.2f")
state = st.selectbox("State", ["California", "Florida", "New York"])

# 🎯 Convert selected state to match model training columns
florida = 1 if state == "Florida" else 0
newyork = 1 if state == "New York" else 0

# ✅ Create DataFrame with correct feature names
Xnew = pd.DataFrame(
    [[rd, admin, marketing, florida, newyork]],
    columns=['R&D Spend', 'Administration', 'Marketing Spend', 'Florida', 'New York']
)

# 📊 Predict
if st.button("Predict Profit"):
    pred = model.predict(Xnew)[0]
    st.success(f"💰 Predicted Profit: ${pred:,.2f}")
