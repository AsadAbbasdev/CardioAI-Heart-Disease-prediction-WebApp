from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import json

app = Flask(__name__)

# Load model
model = joblib.load('../models/heart_disease_model.pkl')
scaler = joblib.load('../models/scaler.pkl')
with open('../models/feature_columns.json', 'r') as f:
    features = json.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_df = pd.DataFrame([data])
    input_df = input_df[features]
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0].tolist()
    
    return jsonify({
        'prediction': int(prediction),
        'probability': probability,
        'risk': 'High' if prediction == 1 else 'Low'
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_accuracy': 82.61})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
