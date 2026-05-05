from flask import Flask, request, jsonify
import pickle
import numpy as np
import shap
import pandas as pd
import os

# ─────────────────────────────────────────────
# Initialize Flask App
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
# Load FinRaksha AI Model
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, 'finraksha_model.pkl'), 'rb') as f:
    model = pickle.load(f)

print("✅ FinRaksha AI Model Loaded!")

# ─────────────────────────────────────────────
# Initialize SHAP Explainer (TreeExplainer for XGBoost — fastest)
# ─────────────────────────────────────────────
explainer = shap.TreeExplainer(model)
print("✅ SHAP Explainer Ready!")

# ─────────────────────────────────────────────
# Feature names — must match your training columns exactly
# (30 features: Time, V1-V28, Amount)
# ─────────────────────────────────────────────
FEATURE_NAMES = (
    ['Time'] +
    [f'V{i}' for i in range(1, 29)] +
    ['Amount']
)

# ─────────────────────────────────────────────
# Home Route
# ─────────────────────────────────────────────
@app.route('/')
def home():
    return """
    <h1>🛡️ FinRaksha AI</h1>
    <h2>AI Powered Fraud Detection API</h2>
    <p>Status: ✅ Running</p>
    <p>Founder: Reddy Prakash</p>
    <hr>
    <h3>Available Endpoints:</h3>
    <ul>
        <li><b>POST /predict</b> — Fraud prediction only (fast)</li>
        <li><b>POST /predict/explain</b> — Prediction + SHAP explanation (detailed)</li>
    </ul>
    """

# ─────────────────────────────────────────────
# Route 1: /predict — Fast prediction
# ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        transaction = np.array(data['transaction']).reshape(1, -1)
        prediction = model.predict(transaction)
        probability = model.predict_proba(transaction)[0]

        if prediction[0] == 0:
            result = "NORMAL"
            message = "✅ Payment Approved!"
        else:
            result = "FRAUD"
            message = "🚨 Payment Blocked!"

        return jsonify({
            'status': result,
            'message': message,
            'fraud_probability': round(float(probability[1]) * 100, 2),
            'startup': 'FinRaksha AI'
        })

    except Exception as e:
        return jsonify({'error': str(e)})


# ─────────────────────────────────────────────
# Route 2: /predict/explain — Prediction + SHAP Explanation
# ─────────────────────────────────────────────
@app.route('/predict/explain', methods=['POST'])
def predict_explain():
    try:
        data = request.get_json()
        transaction_values = np.array(data['transaction']).reshape(1, -1)

        if transaction_values.shape[1] != len(FEATURE_NAMES):
            return jsonify({
                'error': f"Expected {len(FEATURE_NAMES)} features, got {transaction_values.shape[1]}"
            })

        prediction = model.predict(transaction_values)[0]
        probability = model.predict_proba(transaction_values)[0]

        result  = "FRAUD"  if prediction == 1 else "NORMAL"
        message = "🚨 Payment Blocked!" if prediction == 1 else "✅ Payment Approved!"

        transaction_df = pd.DataFrame(transaction_values, columns=FEATURE_NAMES)
        shap_values    = explainer.shap_values(transaction_df)

        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        contributions = []
        for name, value, shap_val in zip(FEATURE_NAMES, transaction_values[0], sv):
            contributions.append({
                'feature'   : name,
                'value'     : round(float(value), 6),
                'shap_value': round(float(shap_val), 6),
                'impact'    : 'pushes_toward_fraud' if shap_val > 0 else 'pushes_toward_normal'
            })

        contributions.sort(key=lambda x: abs(x['shap_value']), reverse=True)

        top_reasons = []
        for c in contributions[:5]:
            direction = "↑ raised fraud risk" if c['shap_value'] > 0 else "↓ lowered fraud risk"
            top_reasons.append(
                f"{c['feature']} = {c['value']} → {direction} "
                f"(SHAP: {c['shap_value']:+.4f})"
            )

        return jsonify({
            'status'                : result,
            'message'               : message,
            'fraud_probability'     : round(float(probability[1]) * 100, 2),
            'normal_probability'    : round(float(probability[0]) * 100, 2),
            'base_fraud_rate'       : round(float(explainer.expected_value), 6),
            'top_5_reasons'         : top_reasons,
            'all_shap_contributions': contributions,
            'startup'               : 'FinRaksha AI 🛡️'
        })

    except Exception as e:
        return jsonify({'error': str(e)})


# ─────────────────────────────────────────────
# Route 3: /health — Quick health check
# ─────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status' : '🟢 Live',
        'model'  : 'XGBoost — FinRaksha AI',
        'shap'   : '✅ Explainer Active',
        'founder': 'Reddy Prakash'
    })


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)