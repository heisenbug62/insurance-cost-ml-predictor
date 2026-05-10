import streamlit as st
import joblib
import pandas as pd

# load model + features
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

st.title("💰 Insurance Cost Predictor")

st.write("Enter details below:")

# user inputs
age = st.number_input("Age", min_value=1, max_value=100, value=25)
bmi = st.number_input("BMI", min_value=1.0, max_value=60.0, value=25.0)
children = st.number_input("Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])

# convert
smoker_yes = 1 if smoker == "yes" else 0

# button
if st.button("Predict Insurance Cost"):

    data = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "smoker_yes": smoker_yes
    }])

    # match training features
    data = data.reindex(columns=features, fill_value=0)

    result = model.predict(data)[0]

    st.success(f"Predicted Insurance Cost: {round(result, 2)}")