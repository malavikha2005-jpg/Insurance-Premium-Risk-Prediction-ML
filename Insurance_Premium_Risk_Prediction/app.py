import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load model

model = joblib.load("models/random_forest_model.pkl")

# Load dataset for exploration
data = pd.read_csv("data/processed/insurance_premium_risk_final.csv")

# Page settings

st.set_page_config(
    page_title="Insurance Risk Prediction",
    layout="wide"
)

# Sidebar Navigation

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Project Overview",
        "Dataset Explorer",
        "Risk Prediction Tool",
        "Model Insights"
    ]
)

# PAGE 1 — PROJECT OVERVIEW

if page == "Project Overview":

    st.title("Insurance Premium Risk Prediction System")

    st.write("""
    This project predicts insurance risk levels using healthcare utilization data.
    
    The system analyzes provider activity patterns and classifies risk into:
    
    - Low Risk
    - Medium Risk
    - High Risk
    
    Insurance companies can use this system to support underwriting and premium decisions.
    """)

    st.subheader("Machine Learning Models Used")

    st.write("""
    - Logistic Regression (baseline model)
    - Random Forest (final model)
    """)

# PAGE 2 — DATASET EXPLORER

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.subheader("Preview of Processed Dataset")

    st.dataframe(data.head())

    st.subheader("Dataset Statistics")

    st.write(data.describe())

    st.subheader("Risk Distribution")

    fig, ax = plt.subplots()

    sns.countplot(x="Risk_Level", data=data, ax=ax)

    st.pyplot(fig)

# PAGE 3 — RISK PREDICTION TOOL

elif page == "Risk Prediction Tool":

    st.title("Insurance Risk Prediction Tool")

    st.write("Adjust the sliders to simulate provider utilization patterns.")

    # Feature sliders

    count = st.slider(
        "Utilization Count",
        0, 5000, 500
    )

    percentile = st.slider(
        "Utilization Percentile",
        0, 100, 50
    )

    diversity = st.slider(
        "Procedure Diversity",
        0, 50, 10
    )


    # Prediction


    if st.button("Predict Risk"):

        input_data = pd.DataFrame({
            "Count":[count],
            "Percentile":[percentile],
            "Procedure_Diversity":[diversity]
        })

        prediction = model.predict(input_data)

        prob = model.predict_proba(input_data)

        confidence = np.max(prob)

        # Risk mapping

        if prediction[0] == 0:
            risk = "High"
        elif prediction[0] == 1:
            risk = "Low"
        else:
            risk = "Medium"

        # Premium recommendation

        if risk == "Low":
            premium = "Standard Premium"
        elif risk == "Medium":
            premium = "Premium +10%"
        else:
            premium = "Premium +25%"

        st.success(f"Predicted Risk Level: {risk}")

        st.info(f"Recommended Premium Adjustment: {premium}")

        st.write("Prediction Confidence:", round(confidence*100,2), "%")

        # Risk Score Visualization
        

        risk_score = (count + percentile + diversity) / 3

        st.subheader("Risk Score Indicator")

        st.progress(min(risk_score/100,1.0))

# PAGE 4 — MODEL INSIGHTS

elif page == "Model Insights":

    st.title("Model Insights")

    st.write("""
    Random Forest was selected because it captures nonlinear relationships
    between utilization patterns and insurance risk.
    """)

    st.subheader("Feature Importance")

    importances = model.feature_importances_

    features = [
        "Utilization Count",
        "Percentile",
        "Procedure Diversity"
    ]

    fig, ax = plt.subplots()

    sns.barplot(
        x=importances,
        y=features,
        ax=ax
    )

    st.pyplot(fig)