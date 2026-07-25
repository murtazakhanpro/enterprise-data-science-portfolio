"""
Project 1: Interactive Streamlit Web UI Dashboard
Author: Murtaza Ali Khan
Description: Enterprise Customer Risk Evaluation & Churn Scoring Portal
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Prediction Engine", layout="wide", page_icon="⚡")

st.markdown("""
    <style>
    .main { background-color: #0F172A; color: #F8FAFC; }
    .stMetric { background-color: #1E293B; border-radius: 8px; padding: 12px; border: 1px solid #334155; }
    </style>
""", unsafe_allow_html=True)

st.title("⚡ Enterprise Customer Churn Prediction & Retention Engine")
st.caption("Powered by Scikit-Learn Pipelines & Isotonic Probability Calibration | Developed by Murtaza Ali Khan")

st.sidebar.header("Customer Profile Input")
tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 20.0, 150.0, 75.0)
total_charges = tenure * monthly_charges
support_tickets = st.sidebar.slider("Support Tickets / Month", 0, 10, 2)
payment_changes = st.sidebar.selectbox("Payment Method Changes", [0, 1, 2, 3])
usage_drop_ratio = st.sidebar.slider("30-Day Usage Drop Ratio", 0.0, 1.0, 0.25)
contract_type = st.sidebar.selectbox("Contract Type", ['Month-to-Month', 'One-Year', 'Two-Year'])
payment_method = st.sidebar.selectbox("Payment Method", ['Credit Card', 'Bank Transfer', 'Electronic Check'])

try:
    model = joblib.load("projects/01_customer_churn/churn_model.joblib")
    
    input_data = pd.DataFrame([{
        'Tenure_Months': tenure,
        'Monthly_Charges': monthly_charges,
        'Total_Charges': total_charges,
        'Support_Tickets_Per_Month': support_tickets,
        'Payment_Method_Change_Count': payment_changes,
        'Usage_Drop_Ratio_30d': usage_drop_ratio,
        'Contract_Type': contract_type,
        'Payment_Method': payment_method
    }])
    
    churn_prob = model.predict_proba(input_data)[0][1]
    churn_score = int(churn_prob * 100)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Calibrated Churn Risk", f"{churn_score}%", delta="-3.2% vs last month")
    with col2:
        risk_level = "High Risk" if churn_score > 70 else ("Medium Risk" if churn_score > 40 else "Low Risk")
        st.metric("Risk Classification", risk_level)
    with col3:
        st.metric("Estimated Monthly ARR Loss", f"${monthly_charges:.2f}")
        
    st.subheader("Retention Recommendation Engine")
    if churn_score > 70:
        st.error("🚨 HIGH CHURN RISK: Trigger immediate Customer Success Rep call and offer 20% annual contract upgrade discount.")
    elif churn_score > 40:
        st.warning("⚠️ MODERATE RISK: Send targeted product re-engagement email sequence & support survey.")
    else:
        st.success("✅ LOW RISK: Subscriber is healthy. Target for upsell / add-on features.")
        
except Exception as e:
    st.info("Run `python3 projects/01_customer_churn/churn_pipeline.py` first to train and save the model binary.")
