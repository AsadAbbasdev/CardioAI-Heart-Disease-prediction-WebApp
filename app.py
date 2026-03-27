# app.py - Professional Heart Disease Predictor
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
from streamlit_option_menu import option_menu
import time

# Page config
st.set_page_config(
    page_title="CardioAI - Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Main container */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Custom card style */
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 20px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    
    /* Gradient text */
    .gradient-text {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: bold;
    }
    
    /* Stats card */
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    
    /* Result card */
    .result-high {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        animation: pulse 2s infinite;
    }
    
    .result-low {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    /* Input fields */
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        padding: 10px;
    }
    
    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.2rem;
        font-weight: bold;
        border-radius: 50px;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    
    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    model = joblib.load('models/heart_disease_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    with open('models/feature_columns.json', 'r') as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, features = load_model()

# Sidebar
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: white;'>❤️ CardioAI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Advanced Heart Disease Predictor</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Model stats
    st.markdown("<h3 style='color: white;'>📊 Model Stats</h3>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<p style='color: white;'>Accuracy</p>", unsafe_allow_html=True)
        st.markdown("<h2 style='color: #4facfe;'>82.6%</h2>", unsafe_allow_html=True)
    with col2:
        st.markdown("<p style='color: white;'>AUC-ROC</p>", unsafe_allow_html=True)
        st.markdown("<h2 style='color: #4facfe;'>89.9%</h2>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Risk factors
    st.markdown("<h3 style='color: white;'>⚠️ Risk Factors</h3>", unsafe_allow_html=True)
    st.markdown("""
    <ul style='color: #e0e0e0;'>
        <li>High Blood Pressure</li>
        <li>High Cholesterol</li>
        <li>Smoking</li>
        <li>Diabetes</li>
        <li>Obesity</li>
        <li>Stress</li>
    </ul>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("<p style='text-align: center; color: gray;'>Made with ❤️ by Asad Abbas</p>", unsafe_allow_html=True)

# Main content
# Hero section
col_hero1, col_hero2, col_hero3 = st.columns([1, 2, 1])
with col_hero2:
    st.markdown("<h1 class='gradient-text' style='text-align: center;'>Heart Disease Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.2rem; color: #666;'>AI-Powered Health Risk Assessment Tool</p>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# Input section
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<h2 style='text-align: center;'>📝 Patient Information</h2>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("<h3>👤 Personal Details</h3>", unsafe_allow_html=True)
    age = st.slider("Age", 20, 100, 50, help="Patient's age in years")
    
    sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
    sex_val = 1 if sex == "Male" else 0
    
    cp = st.selectbox(
        "Chest Pain Type",
        ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"],
        help="Type of chest pain experienced"
    )
    cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
    cp_val = cp_map[cp]

with col2:
    st.markdown("<h3>🩺 Clinical Measurements</h3>", unsafe_allow_html=True)
    trestbps = st.number_input("Blood Pressure (mm Hg)", 80, 200, 120, help="Resting blood pressure")
    chol = st.number_input("Cholesterol (mg/dl)", 100, 400, 200, help="Serum cholesterol")
    thalch = st.number_input("Max Heart Rate", 60, 220, 150, help="Maximum heart rate achieved")
    oldpeak = st.slider("ST Depression", 0.0, 6.0, 1.0, 0.1, help="ST depression induced by exercise")

# Advanced options
with st.expander("🔬 Advanced Clinical Parameters", expanded=False):
    col_adv1, col_adv2 = st.columns(2)
    
    with col_adv1:
        fbs = st.radio("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"], horizontal=True)
        fbs_val = 1 if fbs == "Yes" else 0
        
        restecg = st.selectbox(
            "Resting ECG Results",
            ["Normal", "ST-T Abnormality", "LV Hypertrophy"]
        )
        restecg_map = {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2}
        restecg_val = restecg_map[restecg]
        
        exang = st.radio("Exercise Induced Angina", ["No", "Yes"], horizontal=True)
        exang_val = 1 if exang == "Yes" else 0
    
    with col_adv2:
        slope = st.selectbox("ST Segment Slope", ["Upsloping", "Flat", "Downsloping"])
        slope_map = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
        slope_val = slope_map[slope]
        
        ca = st.selectbox("Major Vessels", [0, 1, 2, 3], help="Number of major vessels colored by fluoroscopy")
        
        thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect"])
        thal_map = {"Normal": 0, "Fixed Defect": 1, "Reversible Defect": 2}
        thal_val = thal_map[thal]

st.markdown("</div>", unsafe_allow_html=True)

# Predict button
st.markdown("<br>", unsafe_allow_html=True)
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_btn = st.button("🔍 PREDICT HEART DISEASE RISK", use_container_width=True)

# Prediction
if predict_btn:
    with st.spinner("Analyzing patient data..."):
        time.sleep(1)
        
        # Create features
        data = {
            'age': age, 'trestbps': trestbps, 'chol': chol, 'thalch': thalch, 'oldpeak': oldpeak,
            'sex': sex_val, 'cp': cp_val, 'fbs': fbs_val, 'restecg': restecg_val, 'exang': exang_val,
            'slope': slope_val, 'ca': ca, 'thal': thal_val,
            'age_group': int(age // 10),
            'bp_risk': 1 if trestbps > 140 else 0,
            'chol_risk': 1 if chol > 240 else 0,
            'oldpeak_risk': 1 if oldpeak > 2 else 0,
            'heart_rate_risk': 1 if thalch < 100 else 0,
            'cp_severe': 1 if cp_val == 3 else 0,
            'age_bp_interaction': age * trestbps / 1000,
            'age_chol_interaction': age * chol / 1000,
            'bp_chol_interaction': trestbps * chol / 10000,
            'risk_score': 0
        }
        
        data['risk_score'] = (data['cp_severe'] + data['bp_risk'] + data['chol_risk'] + 
                              data['oldpeak_risk'] + data['heart_rate_risk'])
        
        input_df = pd.DataFrame([data])
        
        for col in features:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[features]
        
        num_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 
                    'age_bp_interaction', 'age_chol_interaction', 'bp_chol_interaction']
        input_df[num_cols] = scaler.transform(input_df[num_cols])
        
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0][1]
    
    # Results section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center;'>📊 Prediction Results</h2>", unsafe_allow_html=True)
    
    # Metrics row
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    with col_m1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("<p style='color: #666;'>Risk Level</p>", unsafe_allow_html=True)
        risk_color = "🔴 HIGH" if pred == 1 else "🟢 LOW"
        st.markdown(f"<h2 style='color: {'#ff4757' if pred == 1 else '#00b894'};'>{risk_color}</h2>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col_m2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("<p style='color: #666;'>Probability</p>", unsafe_allow_html=True)
        st.markdown(f"<h2 style='color: #4facfe;'>{proba*100:.1f}%</h2>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col_m3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("<p style='color: #666;'>Model Accuracy</p>", unsafe_allow_html=True)
        st.markdown("<h2 style='color: #4facfe;'>82.6%</h2>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col_m4:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("<p style='color: #666;'>Confidence</p>", unsafe_allow_html=True)
        confidence = proba*100 if pred == 1 else (1-proba)*100
        st.markdown(f"<h2 style='color: #4facfe;'>{confidence:.1f}%</h2>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    # Result card
    if pred == 1:
        st.markdown("""
        <div class='result-high'>
            <h1>⚠️ HIGH RISK DETECTED</h1>
            <p style='font-size: 1.2rem;'>The AI model predicts a high probability of heart disease.</p>
            <p style='font-size: 1rem; margin-top: 1rem;'>Please consult a healthcare professional immediately for proper diagnosis and treatment.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='result-low'>
            <h1>✅ LOW RISK DETECTED</h1>
            <p style='font-size: 1.2rem;'>The AI model predicts a low probability of heart disease.</p>
            <p style='font-size: 1rem; margin-top: 1rem;'>Continue maintaining a healthy lifestyle and regular checkups.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Risk gauge
    st.markdown("<br>", unsafe_allow_html=True)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=proba*100,
        title={"text": "Risk Probability Gauge", "font": {"size": 24}},
        delta={"reference": 50, "increasing": {"color": "red"}, "decreasing": {"color": "green"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkblue"},
            "bar": {"color": "red" if pred == 1 else "green"},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
            "steps": [
                {"range": [0, 30], "color": "lightgreen"},
                {"range": [30, 70], "color": "yellow"},
                {"range": [70, 100], "color": "salmon"}
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": proba*100
            }
        }
    ))
    fig.update_layout(height=350, margin=dict(l=50, r=50, t=50, b=50))
    st.plotly_chart(fig, use_container_width=True)
    
    # Recommendations
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<h3>💡 Recommendations</h3>", unsafe_allow_html=True)
    
    if pred == 1:
        col_rec1, col_rec2 = st.columns(2)
        with col_rec1:
            st.markdown("""
            **Immediate Actions:**
            - 🏥 Schedule cardiologist appointment
            - 📊 Get complete lipid profile
            - 🩸 Monitor blood pressure daily
            - 💊 Follow prescribed medication
            """)
        with col_rec2:
            st.markdown("""
            **Lifestyle Changes:**
            - 🥗 Low salt, low fat diet
            - 🚭 Quit smoking immediately
            - 🏃 Light exercise after consultation
            - 😴 7-8 hours quality sleep
            """)
    else:
        col_rec1, col_rec2 = st.columns(2)
        with col_rec1:
            st.markdown("""
            **Preventive Measures:**
            - 🥗 Balanced diet with fruits & vegetables
            - 🏃 30 min exercise daily
            - 🧘 Stress management techniques
            - 📅 Annual health checkup
            """)
        with col_rec2:
            st.markdown("""
            **Healthy Habits:**
            - 🚫 Limit alcohol consumption
            - 💧 Stay hydrated
            - 🏋️ Maintain healthy weight
            - 😊 Stay positive
            """)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='background: #f8f9fa; padding: 1rem; border-radius: 10px; text-align: center;'>
        <p style='color: #666; font-size: 0.8rem;'>⚠️ Disclaimer: This is an AI-based prediction tool. 
        Not a substitute for professional medical diagnosis. Always consult a qualified healthcare provider.</p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>© 2024 CardioAI | Advanced Heart Disease Prediction System</p>", unsafe_allow_html=True)