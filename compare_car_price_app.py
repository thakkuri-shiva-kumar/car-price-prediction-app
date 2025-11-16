
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

# --- Page Config ---
st.set_page_config(page_title='Car Price Predictor', page_icon='🚗', layout='wide')

# --- Custom CSS ---
page_bg = '''
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(120deg, #e0f7fa, #e3f2fd, #f3e5f5);
    color: #000;
}
button[kind="primary"] {
    background-color: #1d4ed8 !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: bold;
}
[data-testid="stHeader"] {background: rgba(0,0,0,0);}
</style>
'''
st.markdown(page_bg, unsafe_allow_html=True)

# --- Title ---
st.title("🚗 Car Price Prediction & Comparison App")
st.markdown("### Predict or Compare car prices using an AI-powered model 🤖")

# --- Dataset ---
data = pd.DataFrame({
    'Year': [2015, 2012, 2018, 2019, 2014, 2016, 2011, 2013, 2020, 2017],
    'Mileage': [15, 18, 22, 25, 16, 20, 17, 19, 30, 21],
    'Fuel_Type': ['Petrol', 'Diesel', 'Petrol', 'Diesel', 'Petrol', 'Diesel', 'Petrol', 'Diesel', 'Petrol', 'Diesel'],
    'Transmission': ['Manual', 'Automatic', 'Manual', 'Automatic', 'Manual', 'Automatic', 'Manual', 'Automatic', 'Manual', 'Automatic'],
    'Engine_Power': [120, 150, 130, 140, 110, 160, 100, 155, 170, 135],
    'Selling_Price': [5.5, 6.8, 7.2, 8.5, 4.2, 7.8, 3.5, 6.0, 9.5, 7.0]
})

# --- Train Model ---
data = pd.get_dummies(data, columns=['Fuel_Type', 'Transmission'], drop_first=True)
X = data.drop('Selling_Price', axis=1)
y = data['Selling_Price']

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2)),
    ("model", LinearRegression())
])
pipeline.fit(X, y)

# --- Sidebar Info ---
st.sidebar.header("⚙️ Model Information")
st.sidebar.write("**Algorithm:** Polynomial Linear Regression")
st.sidebar.write(f"**R² Score:** {pipeline.score(X, y)*100:.2f}%")
st.sidebar.write("**Features:** " + ", ".join(list(X.columns)))

# --- Tabs ---
tabs = st.tabs(["🔮 Predict Single Car", "⚖️ Compare Two Cars"])

# --- Single Prediction ---
with tabs[0]:
    st.subheader("🔮 Predict a Single Car Price")
    col1, col2 = st.columns(2)
    with col1:
        year = st.number_input("Year of Manufacture", 2000, 2025, 2018)
        engine_power = st.number_input("Engine Power (HP)", 50, 300, 130)
    with col2:
        mileage = st.number_input("Mileage (km/l)", 0, 32, 20)
        fuel = st.radio("Fuel Type", ["Petrol", "Diesel"])
        transmission = st.radio("Transmission", ["Manual", "Automatic"])

    if st.button("🚀 Predict Price"):
        fuel_diesel = 1 if fuel == "Diesel" else 0
        trans_auto = 1 if transmission == "Automatic" else 0
        pred = pipeline.predict([[year, mileage, engine_power, fuel_diesel, trans_auto]])[0]
        pred = max(pred, 0)
        st.success(f"💰 Estimated Selling Price: ₹{pred:.2f} Lakh")

# --- Comparison Tab ---
with tabs[1]:
    st.subheader("⚖️ Compare Two Cars Side by Side")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🚗 Car A Details")
        year_a = st.number_input("Year (Car A)", 2000, 2025, 2018)
        power_a = st.number_input("Engine Power (HP) - A", 50, 300, 130)
        mileage_a = st.number_input("Mileage (km/l) - A", 0, 32, 20)
        fuel_a = st.selectbox("Fuel - A", ["Petrol", "Diesel"])
        trans_a = st.selectbox("Transmission - A", ["Manual", "Automatic"])

    with col2:
        st.markdown("### 🚘 Car B Details")
        year_b = st.number_input("Year (Car B)", 2000, 2025, 2019)
        power_b = st.number_input("Engine Power (HP) - B", 50, 300, 150)
        mileage_b = st.number_input("Mileage (km/l) - B", 0, 32, 20)
        fuel_b = st.selectbox("Fuel - B", ["Petrol", "Diesel"])
        trans_b = st.selectbox("Transmission - B", ["Manual", "Automatic"])

    if st.button("🔍 Compare Prices"):
        fuel_a_val = 1 if fuel_a == "Diesel" else 0
        trans_a_val = 1 if trans_a == "Automatic" else 0
        fuel_b_val = 1 if fuel_b == "Diesel" else 0
        trans_b_val = 1 if trans_b == "Automatic" else 0

        pred_a = max(pipeline.predict([[year_a, mileage_a, power_a, fuel_a_val, trans_a_val]])[0], 0)
        pred_b = max(pipeline.predict([[year_b, mileage_b, power_b, fuel_b_val, trans_b_val]])[0], 0)

        st.success(f"🚗 Car A Price : ₹{pred_a:.2f} Lakh")
        st.success(f"🚘 Car B Price : ₹{pred_b:.2f} Lakh")

        diff = abs(pred_a - pred_b)
        if pred_a > pred_b:
            st.info(f"✅ Car A is costlier by ₹{diff:.2f} Lakh")
        elif pred_b > pred_a:
            st.info(f"✅ Car B is costlier by ₹{diff:.2f} Lakh")
        else:
            st.info("💡 Both cars are approximately priced the same!")

        st.markdown("### 📊 Price Comparison Chart")
        fig, ax = plt.subplots()
        ax.bar(["Car A", "Car B"], [pred_a, pred_b])
        ax.set_ylabel("Price (in Lakh ₹)")
        ax.set_title("Car Price Comparison")
        st.pyplot(fig)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit + Cloudflare | Universal Edition | GPT-5 Design")
