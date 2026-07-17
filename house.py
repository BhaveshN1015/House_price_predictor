import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="House Price Predictor", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load("house_price_model.pkl")
    columns = joblib.load("feature_columns.pkl")
    return model, columns


try:
    model, feature_columns = load_model()
except FileNotFoundError:
    st.error("Model files not found. Make sure house_price_model.pkl and feature_columns.pkl are in this folder.")
    st.stop()

st.title("🏡 House Price Predictor")
st.write("Enter the property details below to get an instant estimate.")
st.caption("Note: based on the training data's coordinates, this dataset reflects a US housing market, so prices are shown in USD ($), not ₹.")

col1, col2, col3 = st.columns(3)

with col1:
    bedrooms = st.number_input("Bedrooms", min_value=0, step=1, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=0.0, step=0.25, value=2.0)
    living_area = st.number_input("Living area (sq ft)", min_value=0.0, value=1800.0)
    lot_area = st.number_input("Lot area (sq ft)", min_value=0.0, value=5000.0)
    floors = st.number_input("Floors", min_value=0.0, step=0.5, value=1.0)

with col2:
    waterfront = st.selectbox("Waterfront present?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    condition = st.slider("Condition (1-5)", 1, 5, 3)
    grade = st.slider("Grade (1-13)", 1, 13, 7)
    area_excl_basement = st.number_input("Area excl. basement", min_value=0.0, value=1500.0)
    area_basement = st.number_input("Basement area", min_value=0.0, value=300.0)

with col3:
    built_year = st.number_input("Built year", min_value=1800, max_value=2025, step=1, value=2005)
    renov_year = st.number_input("Renovation year (0 if never)", min_value=0, max_value=2025, step=1, value=0)
    living_area_renov = st.number_input("Living area after renovation", min_value=0.0, value=1800.0)
    lot_area_renov = st.number_input("Lot area after renovation", min_value=0.0, value=5000.0)
    schools_nearby = st.number_input("Schools nearby", min_value=0, step=1, value=2)
    distance_airport = st.number_input("Distance to airport (km)", min_value=0.0, value=60.0)

predict = st.button("💰 Predict Price", type="primary")

if predict:
    input_dict = {
        "number of bedrooms": bedrooms,
        "number of bathrooms": bathrooms,
        "living area": living_area,
        "lot area": lot_area,
        "number of floors": floors,
        "waterfront present": waterfront,
        "condition of the house": condition,
        "grade of the house": grade,
        "Area of the house(excluding basement)": area_excl_basement,
        "Area of the basement": area_basement,
        "Built Year": built_year,
        "Renovation Year": renov_year,
        "living_area_renov": living_area_renov,
        "lot_area_renov": lot_area_renov,
        "Number of schools nearby": schools_nearby,
        "Distance from the airport": distance_airport,
    }

    input_df = pd.DataFrame([input_dict])[feature_columns]

    try:
        price = float(model.predict(input_df)[0])
        st.success(f"Estimated Price: ₹{price:,.0f}")
        st.caption("This is an estimate based on the trained model.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
