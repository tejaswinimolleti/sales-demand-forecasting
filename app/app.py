import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("../notebook/sales_forecast_model.pkl")

# Title
st.title("Sales Demand Forecasting")

st.write("Enter the details below:")

# Inputs
store = st.number_input("Store", min_value=1)

holiday = st.selectbox(
    "Holiday Flag",
    [0, 1]
)

temperature = st.number_input("Temperature")

fuel_price = st.number_input("Fuel Price")

cpi = st.number_input("CPI")

unemployment = st.number_input("Unemployment")

year = st.number_input(
    "Year",
    min_value=2010,
    max_value=2030,
    value=2012
)

month = st.number_input(
    "Month",
    min_value=1,
    max_value=12,
    value=1
)

week = st.number_input(
    "Week",
    min_value=1,
    max_value=53,
    value=1
)

# Prediction
if st.button("Predict Sales"):

    input_data = pd.DataFrame({
        "Store": [store],
        "Holiday_Flag": [holiday],
        "Temperature": [temperature],
        "Fuel_Price": [fuel_price],
        "CPI": [cpi],
        "Unemployment": [unemployment],
        "Year": [year],
        "Month": [month],
        "Week": [week]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Weekly Sales: ₹ {prediction[0]:,.2f}"
    )