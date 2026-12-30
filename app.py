import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time
import requests

try:
    from streamlit_lottie import st_lottie
except ImportError:
    st_lottie = None

with open("CustomerChurn.pkl", "rb") as f:
    Final_model = pickle.load(f)

st.set_page_config(
    page_title="Customer Churn Analysis & Prediction",
    page_icon="👥",
    layout="wide"
)

with st.sidebar:
    st.image("https://static.vecteezy.com/system/resources/previews/031/651/760/original/customer-churn-icon-design-vector.jpg")
    page = st.radio("Navigation", ["Home", "Customer Churn Prediction", "About"])

if page == 'Home':
    st.title("CUSTOMER CHURN ANALYSIS & PREDICTION")
    st.markdown("## :orange[Retaining existing customers is more profitable than acquiring new ones............]")
    st.image("https://bradenkelley.com/wp-content/uploads/2026/05/Customer-Churn-Gemini.jpg")
    st.text("Churn isn’t just a number; it’s a signal telling you where trust slipped through the cracks")

if page == 'Customer Churn Prediction':
    st.image('https://cdn.vectorstock.com/i/500p/37/70/customer-retention-infographics-in-3d-style-vector-42693770.jpg')

    st.write("Enter the details of Customer")

    with st.form("CUSTOMER CHURN ANALYSIS & PREDICTION FORM"):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            SeniorCitizen = st.selectbox("Senior Citizen(0 : No, 1 : Yes)", [0, 1])
            Partner = st.selectbox("Partner", ["Yes", "No"])
            Dependents = st.selectbox("Dependents", ["Yes", "No"])
            PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
            MultipleLines = st.selectbox("Multiple Lines", ['No phone service', 'No', 'Yes'])
            tenure = st.number_input("Tenure", min_value=0, max_value=100, value=3, step=1)

        with c2:
            InternetService = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
            OnlineSecurity = st.selectbox("Online Security", ['No', 'Yes', 'No internet service'])
            OnlineBackup = st.selectbox("Online Backup", ['No', 'Yes', 'No internet service'])
            DeviceProtection = st.selectbox("Device Protection", ['No', 'Yes', 'No internet service'])
            TechSupport = st.selectbox("Tech Support", ['No', 'Yes', 'No internet service'])
            StreamingTV = st.selectbox("Streaming TV", ['No', 'Yes', 'No internet service'])
            StreamingMovies = st.selectbox("Streaming Movies", ['No', 'Yes', 'No internet service'])

        with c3:
            Contract = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])
            PaperlessBilling = st.selectbox("Paperless Billing", ['Yes', 'No'])
            PaymentMethod = st.selectbox(
                "Payment Method",
                ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
            )
            MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=150.0, value=20.0, step=0.1)
            TotalCharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=2000.0, step=0.1)

        submit = st.form_submit_button("PREDICT")

    if submit:
        input_data = pd.DataFrame({
            'gender': [gender],
            'SeniorCitizen': [SeniorCitizen],
            'Partner': [Partner],
            'Dependents': [Dependents],
            'tenure': [tenure],
            'PhoneService': [PhoneService],
            'MultipleLines': [MultipleLines],
            'InternetService': [InternetService],
            'OnlineSecurity': [OnlineSecurity],
            'OnlineBackup': [OnlineBackup],
            'DeviceProtection': [DeviceProtection],
            'TechSupport': [TechSupport],
            'StreamingTV': [StreamingTV],
            'StreamingMovies': [StreamingMovies],
            'Contract': [Contract],
            'PaperlessBilling': [PaperlessBilling],
            'PaymentMethod': [PaymentMethod],
            'MonthlyCharges': [MonthlyCharges],
            'TotalCharges': [TotalCharges]
        })

        st.write("Predicting the Retention")
        time.sleep(3)
        progress = st.progress(0)
        status = st.empty()
        for i in range(100):
            progress.progress(i + 1)
            status.write(f"Analysing profile of customer.....{i + 1}%")
            time.sleep(0.01)
        status.success("Analysis Complete ✅")
        st.write("Processing Results ⏳")
        time.sleep(5)

        def load_lottie(url):
            try:
                r = requests.get(url, timeout=5)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                return None

        success_anim = load_lottie("https://assets9.lottiefiles.com/packages/lf20_jbrw3hcz.json")
        if success_anim and st_lottie is not None:
            st_lottie(success_anim, height=150)

        if Final_model.predict(input_data)[0] == 0:
            st.success("Good News!! 👤 Customer will not Churn (Retained)")
        else:
            st.error("Alert!!! 👤 Customer Is Likely To Churn")

elif page == 'About':
    st.title("About")
    st.image('https://repository-images.githubusercontent.com/682936386/edca204b-c489-40b3-b8e6-64512513af51')
    st.write("""
    This project is created by Arya Gupta which predicts Customer Churn.\nRetaining existing customers is far more cost-effective than acquiring new ones. This interactive web application uses a trained Scikit-Learn machine learning pipeline to predict customer churn risk in real time based on demographics, account tenure, service usage, and billing details.\nWhat You Can Do Here:\n-Predict Churn Risk: Adjust customer attributes to generate an instant churn probability score and risk classification.\n-Identify Key Drivers: See which contract, billing, or usage factors contribute most to customer attrition.\n-Support Retention Decisions: Prioritize high-risk accounts for targeted retention offers before cancellation occurs.
    """)