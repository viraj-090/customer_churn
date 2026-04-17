import streamlit as st
from src.predict import load_model, predict

model, preprocessor = load_model()

st.title("Customer Churn Prediction")

# Inputs
credit_score = st.number_input("Credit Score")
country = st.selectbox("Country", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age")
tenure = st.number_input("Tenure")
balance = st.number_input("Balance")
products_number = st.number_input("Products Number")
credit_card = st.selectbox("Has Credit Card", [0, 1])
active_member = st.selectbox("Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary")

if st.button("Predict"):
    data = {
        'credit_score': credit_score,
        'country': country,
        'gender': gender,
        'age': age,
        'tenure': tenure,
        'balance': balance,
        'products_number': products_number,
        'credit_card': credit_card,
        'active_member': active_member,
        'estimated_salary': estimated_salary
    }
    
    prob = predict(data,preprocessor, model)

    st.write(f"Churn Probability: {prob:.2f}")
    
    if prob > 0.5:
        st.error("⚠️ High Risk Customer")
    else:
        st.success("✅ Low Risk Customer")