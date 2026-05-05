import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(
    page_title="FinRaksha AI",
    page_icon="🛡️",
    layout="wide"
)

# Load Model
with open(r'R:\FinRaksha_AI\finraksha_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Header
st.title("🛡️ FinRaksha AI")
st.subheader("AI Powered Fraud Detection Dashboard")
st.markdown("**Founder: Reddy Prakash | Raksha for Every Rupee**")
st.divider()

# Metrics Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model Accuracy", "99%", "↑ Great!")
with col2:
    st.metric("Transactions Trained", "2,84,807", "Real Data")
with col3:
    st.metric("Fraud Recall", "86%", "↑ Improving")
with col4:
    st.metric("Status", "🟢 Live", "Running")

st.divider()

# Load Data
st.subheader("📊 Dataset Overview")
df = pd.read_csv(r'R:\FinRaksha_AI\creditcard.csv')

col1, col2 = st.columns(2)

with col1:
    st.write("**Transaction Distribution**")
    fig, ax = plt.subplots()
    df['Class'].value_counts().plot(
        kind='bar',
        color=['green', 'red'],
        ax=ax
    )
    ax.set_title('Normal vs Fraud')
    ax.set_xlabel('0=Normal, 1=Fraud')
    ax.set_ylabel('Count')
    st.pyplot(fig)

with col2:
    st.write("**Dataset Statistics**")
    st.dataframe(df[['Amount', 'Class']].describe())

st.divider()

# Live Prediction
st.subheader("🔍 Live Fraud Detection")
st.write("Test a transaction below:")

# Simple test
test_index = st.slider(
    "Select Transaction Number",
    0, 100, 0
)

if st.button("🔍 Check Transaction"):
    transaction = df.drop('Class', axis=1).iloc[test_index].values.reshape(1, -1)
    prediction = model.predict(transaction)
    actual = df['Class'].iloc[test_index]

    col1, col2 = st.columns(2)
    with col1:
        if prediction[0] == 0:
            st.success("✅ NORMAL — Payment Approved!")
        else:
            st.error("🚨 FRAUD DETECTED — Payment Blocked!")
    with col2:
        st.info(f"Actual Label: {'🔴 Fraud' if actual == 1 else '🟢 Normal'}")

st.divider()
st.caption("🛡️ FinRaksha AI — Raksha for Every Rupee | Founder: Reddy Prakash")