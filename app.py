import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ---- Page Config ----
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="wide"
)

# ---- Custom CSS ----
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a1628 0%, #0d2137 50%, #0a1628 100%);
    }

    /* Header banner */
    .main-header {
        background: linear-gradient(135deg, #1a4a1a 0%, #2d7a2d 50%, #1a6b1a 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid #3d9e3d;
        box-shadow: 0 8px 32px rgba(45, 122, 45, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.5);
    }
    .main-header p {
        color: #a8e6a8;
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a3a1a, #2d5a2d);
        border: 1px solid #3d9e3d;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 4px 16px rgba(45, 122, 45, 0.2);
    }
    div[data-testid="metric-container"] label {
        color: #a8e6a8 !important;
        font-size: 0.9rem !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }

    /* Predict button */
    div.stButton > button {
        background: linear-gradient(135deg, #1a6b1a, #2d9e2d);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2rem;
        font-size: 1.2rem;
        font-weight: 700;
        width: 100%;
        cursor: pointer;
        box-shadow: 0 4px 16px rgba(45, 158, 45, 0.4);
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #2d9e2d, #3dbf3d);
        box-shadow: 0 6px 24px rgba(45, 158, 45, 0.6);
        transform: translateY(-2px);
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #1a4a1a, transparent);
        border-left: 4px solid #3d9e3d;
        padding: 0.8rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 1.5rem 0 1rem 0;
        color: #a8e6a8;
        font-size: 1.3rem;
        font-weight: 700;
    }

    /* Input labels */
    label {
        color: #a8e6a8 !important;
        font-weight: 600 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2a0d, #1a3a1a);
        border-right: 1px solid #3d9e3d;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #5a8a5a;
        font-size: 0.85rem;
        margin-top: 2rem;
        padding: 1rem;
        border-top: 1px solid #1a4a1a;
    }

    /* Result box */
    .result-box {
        background: linear-gradient(135deg, #0d2a0d, #1a4a1a);
        border: 2px solid #3d9e3d;
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(45, 122, 45, 0.2);
    }

    /* Stats card */
    .stats-card {
        background: linear-gradient(135deg, #1a3a1a, #0d2a0d);
        border: 1px solid #2d6a2d;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        color: #a8e6a8;
    }
</style>
""", unsafe_allow_html=True)

# ---- Load Model ----
@st.cache_resource
def load_model():
    with open('crop_yield_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    with open('feature_info.json', 'r') as f:
        feature_info = json.load(f)
    return model, encoders, feature_info

@st.cache_data
def load_data():
    df = pd.read_csv('crop_yield.csv')
    df = df.dropna(subset=['Yield'])
    df = df[df['Yield'] < 10000]
    df = df[df['Yield'] > 0]
    return df

model, encoders, feature_info = load_model()

# ---- Header ----
st.markdown("""
<div class="main-header">
    <h1>🌾 Crop Yield Prediction System</h1>
    <p>AI-powered forecasting using LightGBM — trained on real Government of India data | Built by Kunal Rawat</p>
</div>
""", unsafe_allow_html=True)

# ---- Sidebar ----
with st.sidebar:
    st.markdown("## 🌱 Navigation")
    page = st.radio("", ["🔍 Predict Yield", "📊 Data Insights", "ℹ️ About"])
    st.markdown("---")
    st.markdown("""
    <div style='color: #a8e6a8; font-size: 0.9rem;'>
    <b>👨‍💻 Developer</b><br>Kunal Rawat<br>BSc Data Science & AI<br><br>
    <b>🤖 Model</b><br>LightGBM<br><br>
    <b>📈 Accuracy</b><br>R² = 90%<br><br>
    <b>🌍 Coverage</b><br>55 Crops · 30 States<br>1997 – 2020<br><br>
    <b>📦 Data Source</b><br>Government of India
    </div>
    """, unsafe_allow_html=True)

# ==============================
# PAGE 1 — PREDICT
# ==============================
if page == "🔍 Predict Yield":

    st.markdown('<div class="section-header">🌱 Enter Crop Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        crop   = st.selectbox("🌱 Crop", feature_info['crops'])
        state  = st.selectbox("📍 State", feature_info['states'])
    with col2:
        season = st.selectbox("🗓️ Season", feature_info['seasons'])
        year   = st.slider("📅 Year", min_value=feature_info['year_min'],
                           max_value=2025, value=2020)
    with col3:
        area      = st.number_input("🌍 Area (hectares)", min_value=1.0,
                                     max_value=500000.0, value=1000.0)
        rainfall  = st.number_input("🌧️ Annual Rainfall (mm)", min_value=0.0,
                                     max_value=5000.0, value=1000.0)

    col4, col5 = st.columns(2)
    with col4:
        fertilizer = st.number_input("🧪 Fertilizer (kg)", min_value=0.0,
                                      max_value=10000000.0, value=500000.0)
    with col5:
        pesticide  = st.number_input("🐛 Pesticide (kg)", min_value=0.0,
                                      max_value=100000.0, value=1000.0)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 Predict Yield"):

        crop_enc   = encoders['le_crop'].transform([crop])[0]
        season_enc = encoders['le_season'].transform([season])[0]
        state_enc  = encoders['le_state'].transform([state])[0]

        input_data = np.array([[crop_enc, year, season_enc, state_enc,
                                 area, rainfall, fertilizer, pesticide]])

        pred_log   = model.predict(input_data)[0]
        pred_yield = np.expm1(pred_log)
        total_prod = pred_yield * area
        tonnes     = total_prod / 1000

        if pred_yield < 1:
            category, emoji = "Very Low", "🔴"
        elif pred_yield < 3:
            category, emoji = "Low", "🟠"
        elif pred_yield < 6:
            category, emoji = "Medium", "🟡"
        elif pred_yield < 10:
            category, emoji = "High", "🟢"
        else:
            category, emoji = "Very High", "✅"

        st.markdown('<div class="section-header">📊 Prediction Results</div>',
                    unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("🌾 Predicted Yield", f"{pred_yield:.2f} kg/ha")
        r2.metric("📦 Total Production", f"{total_prod:,.0f} kg")
        r3.metric("🚛 In Tonnes", f"{tonnes:,.1f} T")
        r4.metric("📊 Yield Category", f"{emoji} {category}")

        st.markdown("---")
        st.markdown('<div class="section-header">🔍 Why did the model predict this?</div>',
                    unsafe_allow_html=True)

        feature_names = ['Crop', 'Crop_Year', 'Season', 'State',
                         'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
        input_df    = pd.DataFrame(input_data, columns=feature_names)
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)

        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#0d2a0d')
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=input_df.iloc[0],
                feature_names=feature_names
            ), show=False
        )
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("🔴 Red = pushed yield UP | 🔵 Blue = pushed yield DOWN")

        st.markdown("---")
        st.markdown('<div class="section-header">📋 Prediction Summary</div>',
                    unsafe_allow_html=True)
        summary = pd.DataFrame({
            'Input': ['Crop', 'State', 'Season', 'Year',
                      'Area', 'Rainfall', 'Fertilizer', 'Pesticide'],
            'Value': [crop, state, season, year,
                      f"{area:,.0f} ha", f"{rainfall} mm",
                      f"{fertilizer:,.0f} kg", f"{pesticide:,.0f} kg"]
        })
        st.table(summary)

# ==============================
# PAGE 2 — EDA CHARTS
# ==============================
elif page == "📊 Data Insights":

    st.markdown('<div class="section-header">📊 Data Insights — India Crop Yield Analysis</div>',
                unsafe_allow_html=True)

    try:
        df = load_data()

        # Chart 1 — Top 10 crops by average yield
        st.markdown("#### 🌱 Top 10 Crops by Average Yield")
        top_crops = df.groupby('Crop')['Yield'].mean().nlargest(10).reset_index()
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        fig1.patch.set_facecolor('#0d2a0d')
        ax1.set_facecolor('#0d2a0d')
        bars = ax1.barh(top_crops['Crop'], top_crops['Yield'],
                        color='#3d9e3d', edgecolor='#5abf5a')
        ax1.set_xlabel('Average Yield (kg/hectare)', color='#a8e6a8')
        ax1.tick_params(colors='#a8e6a8')
        ax1.spines['bottom'].set_color('#2d6a2d')
        ax1.spines['left'].set_color('#2d6a2d')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig1)

        # Chart 2 — Yield trend over years
        st.markdown("#### 📅 Average Yield Trend Over Years")
        yearly = df.groupby('Crop_Year')['Yield'].mean().reset_index()
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        fig2.patch.set_facecolor('#0d2a0d')
        ax2.set_facecolor('#0d2a0d')
        ax2.plot(yearly['Crop_Year'], yearly['Yield'],
                 color='#3d9e3d', linewidth=2.5, marker='o', markersize=4)
        ax2.fill_between(yearly['Crop_Year'], yearly['Yield'],
                         alpha=0.2, color='#3d9e3d')
        ax2.set_xlabel('Year', color='#a8e6a8')
        ax2.set_ylabel('Average Yield (kg/ha)', color='#a8e6a8')
        ax2.tick_params(colors='#a8e6a8')
        ax2.spines['bottom'].set_color('#2d6a2d')
        ax2.spines['left'].set_color('#2d6a2d')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2)

        # Chart 3 — Top 10 states by yield
        st.markdown("#### 📍 Top 10 States by Average Yield")
        top_states = df.groupby('State')['Yield'].mean().nlargest(10).reset_index()
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        fig3.patch.set_facecolor('#0d2a0d')
        ax3.set_facecolor('#0d2a0d')
        colors = ['#5abf5a', '#3d9e3d', '#2d7a2d', '#1a5a1a',
                  '#6bcf6b', '#4db04d', '#3a9e3a', '#2a8a2a',
                  '#7adf7a', '#5abf5a']
        ax3.bar(top_states['State'], top_states['Yield'],
                color=colors, edgecolor='#1a4a1a')
        ax3.set_xlabel('State', color='#a8e6a8')
        ax3.set_ylabel('Average Yield (kg/ha)', color='#a8e6a8')
        ax3.tick_params(colors='#a8e6a8', axis='x', rotation=45)
        ax3.tick_params(colors='#a8e6a8', axis='y')
        ax3.spines['bottom'].set_color('#2d6a2d')
        ax3.spines['left'].set_color('#2d6a2d')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig3)

        # Chart 4 — Season distribution
        st.markdown("#### 🗓️ Yield by Season")
        season_avg = df.groupby('Season')['Yield'].mean().reset_index()
        fig4, ax4 = plt.subplots(figsize=(8, 4))
        fig4.patch.set_facecolor('#0d2a0d')
        ax4.set_facecolor('#0d2a0d')
        ax4.bar(season_avg['Season'], season_avg['Yield'],
                color='#3d9e3d', edgecolor='#5abf5a')
        ax4.set_xlabel('Season', color='#a8e6a8')
        ax4.set_ylabel('Average Yield (kg/ha)', color='#a8e6a8')
        ax4.tick_params(colors='#a8e6a8', axis='x', rotation=30)
        ax4.tick_params(colors='#a8e6a8', axis='y')
        ax4.spines['bottom'].set_color('#2d6a2d')
        ax4.spines['left'].set_color('#2d6a2d')
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig4)

    except Exception as e:
        st.error(f"Upload crop_yield.csv to the app folder to see charts. Error: {e}")

# ==============================
# PAGE 3 — ABOUT
# ==============================
elif page == "ℹ️ About":

    st.markdown('<div class="section-header">ℹ️ About This Project</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style='color: #a8e6a8; line-height: 1.8; font-size: 1.05rem;'>

    <h3 style='color: #5abf5a;'>🎯 Project Goal</h3>
    Predict crop yield in kg per hectare for any Indian state, crop, and season
    using machine learning — helping farmers and government bodies make
    data-driven agricultural decisions.

    <h3 style='color: #5abf5a;'>📦 Dataset</h3>
    Real data from the <b>Government of India</b> covering 19,513 records
    across 55 crops and 30 states from 1997 to 2020. Features include
    annual rainfall, fertilizer usage, pesticide consumption, area, and season.

    <h3 style='color: #5abf5a;'>🤖 Model</h3>
    Three models were trained and compared:<br>
    • Random Forest — R² 0.9856<br>
    • XGBoost — R² 0.9861<br>
    • <b>LightGBM — R² 0.9879 ✅ Selected</b><br><br>
    Log transformation applied to handle skewed yield distribution.
    Final model achieves <b>R² = 0.90 (90% accuracy)</b> on held-out test data.

    <h3 style='color: #5abf5a;'>🔍 Explainability</h3>
    SHAP (SHapley Additive exPlanations) is used to explain every prediction —
    showing exactly which features pushed the yield up or down and by how much.

    <h3 style='color: #5abf5a;'>👨‍💻 Developer</h3>
    <b>Kunal Rawat</b><br>
    BSc Data Science & Artificial Intelligence

    </div>
    """, unsafe_allow_html=True)

# ---- Footer ----
st.markdown("""
<div class="footer">
    🌾 Crop Yield Prediction System | Built by Kunal Rawat | BSc Data Science & AI |
    Data: Government of India
</div>
""", unsafe_allow_html=True)
