import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
from datetime import datetime
import requests  # ← NEW: to call Flask API

st.set_page_config(page_title='FinRaksha AI', layout='wide')

# ─────────────────────────────────────────────
# Load Model (still used as backup)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(r'R:\FinRaksha_AI\finraksha_model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

# ─────────────────────────────────────────────
# Flask API URL
# ─────────────────────────────────────────────
FLASK_API = "http://localhost:5000"

# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title('🛡️ FinRaksha AI - Credit Card Fraud Detection')
st.markdown('Built by **A. Reddy Prakash** | XGBoost | ROC-AUC: 0.9962 | Raksha for Every Rupee')
st.divider()

# ─────────────────────────────────────────────
# API Status Check
# ─────────────────────────────────────────────
try:
    health = requests.get(f"{FLASK_API}/health", timeout=2).json()
    st.success(f"🟢 Flask API Connected | SHAP: {health.get('shap','–')}")
except:
    st.warning("🔴 Flask API Offline — running on local model only")

st.divider()

# ─────────────────────────────────────────────
# Sidebar — Transaction Input
# ─────────────────────────────────────────────
st.sidebar.header('🔍 Enter Transaction')
amount = st.sidebar.number_input('Amount (Rs)', min_value=0.0, value=100.0)
v14    = st.sidebar.slider('V14', -20.0, 20.0, 0.0)
v4     = st.sidebar.slider('V4',  -20.0, 20.0, 0.0)
v12    = st.sidebar.slider('V12', -20.0, 20.0, 0.0)
v17    = st.sidebar.slider('V17', -20.0, 20.0, 0.0)

# ─────────────────────────────────────────────
# Analyse Button
# ─────────────────────────────────────────────
if st.sidebar.button('🔎 Analyse Transaction'):

    # Build 30-feature array (same as your original)
    features      = np.zeros(30)
    features[29]  = amount
    features[13]  = v14
    features[3]   = v4
    features[11]  = v12
    features[16]  = v17

    # ── Call Flask API /predict/explain ────────
    shap_result  = None
    top_5        = []
    api_used     = False

    try:
        response = requests.post(
            f"{FLASK_API}/predict/explain",
            json={"transaction": features.tolist()},
            timeout=10
        )
        shap_result = response.json()
        prob        = shap_result['fraud_probability'] / 100
        pred        = 1 if shap_result['status'] == 'FRAUD' else 0
        top_5       = shap_result.get('top_5_reasons', [])
        api_used    = True

    except:
        # Fallback to local model if API is offline
        prob  = float(model.predict_proba([features])[0][1])
        pred  = int(model.predict([features])[0])

    risk = 'HIGH' if prob > 0.7 else 'MEDIUM' if prob > 0.3 else 'LOW'

    # ── Save to history ────────────────────────
    st.session_state.history.append({
        'Time'       : datetime.now().strftime('%H:%M:%S'),
        'Amount'     : amount,
        'Probability': round(prob, 4),
        'Risk'       : risk,
        'Result'     : 'FRAUD' if pred == 1 else 'LEGIT'
    })

    # ── Show Result ────────────────────────────
    st.divider()
    if pred == 1:
        st.error(f"🚨 FRAUD DETECTED! — Fraud Probability: {round(prob*100, 2)}% | Risk: {risk}")
    else:
        st.success(f"✅ LEGITIMATE TRANSACTION — Fraud Probability: {round(prob*100, 2)}% | Risk: {risk}")

    # ── Show SHAP Explanation ──────────────────
    if api_used and top_5:
        st.subheader("🔍 Why did the AI decide this? (SHAP Explanation)")
        st.markdown("These are the **top 5 features** that influenced this decision:")

        for i, reason in enumerate(top_5, 1):
            if "lowered fraud risk" in reason:
                st.success(f"**{i}.** {reason}")
            else:
                st.error(f"**{i}.** {reason}")

        # ── SHAP Bar Chart ─────────────────────
        if shap_result and 'all_shap_contributions' in shap_result:
            shap_df = pd.DataFrame(shap_result['all_shap_contributions'])
            shap_df = shap_df.head(15)  # top 15 features
            shap_df['color'] = shap_df['shap_value'].apply(
                lambda x: '🔴 Fraud Risk' if x > 0 else '🟢 Normal'
            )

            fig_shap = px.bar(
                shap_df,
                x='shap_value',
                y='feature',
                orientation='h',
                color='color',
                color_discrete_map={
                    '🔴 Fraud Risk': '#e74c3c',
                    '🟢 Normal'    : '#2ecc71'
                },
                title='SHAP Feature Impact (Top 15)',
                labels={'shap_value': 'SHAP Value', 'feature': 'Feature'}
            )
            fig_shap.update_layout(
                height=500,
                yaxis={'categoryorder': 'total ascending'}
            )
            st.plotly_chart(fig_shap, use_container_width=True)

    elif not api_used:
        st.info("ℹ️ SHAP explanation unavailable — Flask API is offline. Running on local model.")

# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
st.divider()
total  = len(st.session_state.history)
frauds = sum(1 for h in st.session_state.history if h['Result'] == 'FRAUD')
legit  = total - frauds

col1, col2, col3 = st.columns(3)
col1.metric('Total Transactions', total)
col2.metric('🚨 Frauds Detected', frauds)
col3.metric('✅ Legitimate', legit)

st.divider()

# ─────────────────────────────────────────────
# Charts + History
# ─────────────────────────────────────────────
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader('Fraud vs Legit')
        fig1 = px.pie(
            names=['Legit', 'Fraud'],
            values=[legit, frauds],
            color_discrete_sequence=['#2ecc71', '#e74c3c']
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col_b:
        st.subheader('Fraud Probability Over Time')
        fig2 = px.line(
            df, x='Time', y='Probability',
            markers=True,
            color_discrete_sequence=['#e74c3c']
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader('📋 Transaction History')
    st.dataframe(df, use_container_width=True)

else:
    st.info('👈 Use the sidebar to enter a transaction and click Analyse!')

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.caption('🛡️ FinRaksha AI 2025 | A. Reddy Prakash | Raksha for Every Rupee')