import os
import sys
import base64
import yaml
import httpx
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from explainer.plots import waterfall_plot
from api.predictor import COLUMNS
from dashboard.export import generate_pdf_report

def load_config(config_path: str = "config.yaml") -> dict:
    """Loads configuration parameters from a YAML file.

    Args:
        config_path: Path to the yaml config file.

    Returns:
        Dictionary of configuration parameters.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# Page configuration
st.set_page_config(
    page_title="Clinical Risk Prediction Engine",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"  # Collapse sidebar for full EHR split layout
)

# Custom premium styling for dark EHR medical telemetry interface
st.markdown("""
<style>
    /* Force overall dark background for app and content area */
    .stApp {
        background-color: #080D1A;
        color: #E2E8F0;
    }
    
    /* Set color for regular text and headers */
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: #E2E8F0 !important;
        font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }
    
    /* Clinical Card Container */
    .clinical-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    
    /* Telemetry Header */
    .telemetry-header {
        font-family: monospace;
        font-size: 0.85rem;
        color: #38BDF8 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 8px;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 4px;
    }
    
    /* Status Badge styling */
    .status-badge {
        font-family: monospace;
        font-size: 0.75rem;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        display: inline-block;
        margin-bottom: 15px;
    }
    .status-critical {
        background-color: rgba(239, 68, 68, 0.15);
        color: #F87171 !important;
        border: 1px solid #EF4444;
    }
    .status-elevated {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24 !important;
        border: 1px solid #F59E0B;
    }
    .status-stable {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399 !important;
        border: 1px solid #10B981;
    }
    
    /* Metrics display */
    .telemetry-val {
        font-family: monospace;
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -0.02em;
        margin-bottom: 5px;
    }
    .telemetry-critical { color: #F87171 !important; }
    .telemetry-elevated { color: #FBBF24 !important; }
    .telemetry-stable { color: #34D399 !important; }
    
    .telemetry-label {
        font-size: 0.9rem;
        color: #94A3B8 !important;
        font-weight: 600;
        margin-bottom: 15px;
    }
    
    /* Narrative styling */
    .narrative-box {
        font-size: 0.95rem;
        line-height: 1.6;
        color: #CBD5E1 !important;
        background-color: #090D16;
        border-left: 3px solid #38BDF8;
        padding: 12px;
        border-radius: 0 4px 4px 0;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Load configuration
config_file = "config.yaml"
if not os.path.exists(config_file):
    config_file = "../config.yaml"
config = load_config(config_file)

# API Endpoint URL
api_port = config["api"].get("port", 8000)
API_URL = f"http://127.0.0.1:{api_port}"

# Header bar
st.markdown("""
<div style="border-bottom: 2px solid #38BDF8; padding-bottom: 10px; margin-bottom: 25px; display: flex; justify-content: space-between; align-items: center;">
    <div>
        <span style="font-family: monospace; font-size: 0.8rem; color: #38BDF8; font-weight: bold; letter-spacing: 0.2em; text-transform: uppercase;">ICU DECISION SUPPORT SYSTEM</span>
        <h2 style="margin: 0; padding: 0; font-weight: 800; letter-spacing: -0.01em;">CLINICAL RISK ENGINE</h2>
    </div>
    <div style="text-align: right; font-family: monospace; font-size: 0.8rem; color: #64748B;">
        STATUS: <span style="color: #34D399; font-weight: bold;">TELEMETRY ACTIVE</span><br/>
        SYSTEM PORT: 8000
    </div>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([2, 3])

with col_right:
    st.markdown("""<div class="telemetry-header">PATIENT PHYSIOLOGY INPUT CHART</div>""", unsafe_allow_html=True)
    
    # Input panels organized into medical tabs
    tab_vitals, tab_labs, tab_history = st.tabs([
        "🩺 Severity & Vitals", 
        "🧪 Laboratory Panels", 
        "📋 History & Interventions"
    ])
    
    with tab_vitals:
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            apache_score = st.slider("APACHE II Severity Score", min_value=0.0, max_value=150.0, value=55.0, step=1.0)
            gcs_score = st.slider("Glasgow Coma Scale (GCS)", min_value=3, max_value=15, value=15, step=1)
            heart_rate = st.slider("Heart Rate (bpm)", min_value=30.0, max_value=200.0, value=85.0, step=1.0)
            systolic_bp = st.slider("Systolic BP (mmHg)", min_value=50.0, max_value=220.0, value=115.0, step=1.0)
        with col_v2:
            diastolic_bp = st.slider("Diastolic BP (mmHg)", min_value=30.0, max_value=120.0, value=75.0, step=1.0)
            respiratory_rate = st.slider("Respiratory Rate (breaths/min)", min_value=8.0, max_value=50.0, value=18.0, step=1.0)
            temperature = st.slider("Temperature (°C)", min_value=30.0, max_value=43.0, value=36.8, step=0.1)
            spo2 = st.slider("Oxygen Saturation (SpO2 %)", min_value=50.0, max_value=100.0, value=96.0, step=1.0)

    with tab_labs:
        col_l1, col_l2 = st.columns(2)
        with col_l1:
            creatinine = st.slider("Serum Creatinine (mg/dL)", min_value=0.1, max_value=15.0, value=0.9, step=0.1)
            bun = st.slider("BUN (mg/dL)", min_value=1.0, max_value=150.0, value=18.0, step=1.0)
            sodium = st.slider("Sodium (mEq/L)", min_value=100.0, max_value=160.0, value=139.0, step=1.0)
        with col_l2:
            wbc = st.slider("WBC Count (x10^3/mcL)", min_value=1.0, max_value=100.0, value=7.8, step=0.5)
            hemoglobin = st.slider("Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, value=13.5, step=0.1)
            platelet_count = st.slider("Platelet Count (x10^3/mcL)", min_value=10.0, max_value=1000.0, value=240.0, step=10.0)

    with tab_history:
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            age = st.slider("Age (years)", min_value=18, max_value=100, value=62, step=1)
            gender = st.selectbox("Biological Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male (1)", index=1)
            comorbidity_count = st.slider("Comorbidities Count", min_value=0, max_value=15, value=2, step=1)
        with col_h2:
            icu_los_hours = st.slider("ICU Length of Stay (hours)", min_value=0.0, max_value=720.0, value=24.0, step=1.0)
            ventilated = st.selectbox("Mechanical Ventilation", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes (1)", index=0)
            vasopressor_use = st.selectbox("Vasopressor Interventions", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes (1)", index=0)

    # Compile payload
    patient_data = {
        "age": age,
        "gender": gender,
        "apache_score": apache_score,
        "gcs_score": gcs_score,
        "heart_rate": heart_rate,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "respiratory_rate": respiratory_rate,
        "temperature": temperature,
        "spo2": spo2,
        "creatinine": creatinine,
        "bun": bun,
        "sodium": sodium,
        "wbc": wbc,
        "hemoglobin": hemoglobin,
        "platelet_count": platelet_count,
        "icu_los_hours": icu_los_hours,
        "comorbidity_count": comorbidity_count,
        "ventilated": ventilated,
        "vasopressor_use": vasopressor_use
    }

# Action Trigger in left column
with col_left:
    st.markdown("""<div class="telemetry-header">DIAGNOSTIC CONTROLS</div>""", unsafe_allow_html=True)
    predict_clicked = st.button("⚡ EXECUTE RISK ANALYSIS", type="primary", use_container_width=True)

# Helper function to request prediction from API
def fetch_prediction(payload):
    try:
        response = httpx.post(f"{API_URL}/predict", json=payload, timeout=60.0)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error ({response.status_code}): {response.text}")
            return None
    except Exception as e:
        st.error(f"Failed to connect to FastAPI backend at {API_URL}. Ensure port {api_port} is running. Error: {str(e)}")
        return None

# Check state
if predict_clicked or "prediction_result" in st.session_state:
    if predict_clicked:
        with st.spinner("Executing neural inference and computing SHAP explanation gradients..."):
            res = fetch_prediction(patient_data)
            if res:
                st.session_state["prediction_result"] = res
                st.session_state["inputs_for_pred"] = patient_data
                
    if "prediction_result" in st.session_state:
        res = st.session_state["prediction_result"]
        inputs = st.session_state["inputs_for_pred"]
        
        risk_score = res["risk_score"]
        risk_label = res["risk_label"]
        shap_vals = np.array(res["shap_values"])
        base_value = res["base_value"]
        top_factors = res["top_factors"]
        plain_english = res["plain_english"]
        
        # Color coding configuration
        if risk_label == "Low Risk":
            badge_class = "status-stable"
            badge_text = "Stable Clinical Status"
            val_class = "telemetry-stable"
        elif risk_label == "Medium Risk":
            badge_class = "status-elevated"
            badge_text = "Elevated Risk Status"
            val_class = "telemetry-elevated"
        else:
            badge_class = "status-critical"
            badge_text = "Critical Hazard Detected"
            val_class = "telemetry-critical"
            
        with col_left:
            # 1. RISK TELEMETRY CARD (Strictly rendered as standalone HTML via st.markdown)
            telemetry_html = f"""
            <div class="clinical-card">
                <div class="telemetry-header">RISK TELEMETRY</div>
                <div class="status-badge {badge_class}">{badge_text}</div>
                <div class="telemetry-val {val_class}">{risk_score * 100:.1f}%</div>
                <div class="telemetry-label">ESTIMATED 30-DAY ICU MORTALITY PROBABILITY</div>
            </div>
            """
            st.markdown(telemetry_html, unsafe_allow_html=True)
            
            # 2. CLINICAL NARRATIVE SUMMARY BOX (Strictly rendered as standalone HTML via st.markdown)
            narrative_html = f"""
            <div class="narrative-box" style="margin-bottom: 20px;">
                <strong>Clinical Narrative Summary:</strong><br/>
                {plain_english}
            </div>
            """
            st.markdown(narrative_html, unsafe_allow_html=True)
            
            # 3. LOCAL DRIVER ANALYSIS TABLE (Styled dataframe using Pandas Styler)
            st.markdown("""<div class="telemetry-header">LOCAL DRIVER ANALYSIS (TOP 10 FACTORS)</div>""", unsafe_allow_html=True)
            
            # Sort top 10 factors by absolute SHAP values for tabular visualization
            abs_shaps = np.abs(shap_vals)
            sorted_idx = np.argsort(abs_shaps)[::-1][:10]
            
            feature_names = []
            patient_values = []
            top_shap_vals = []
            
            for idx in sorted_idx:
                feat_name = COLUMNS[idx]
                feat_shap = shap_vals[idx]
                raw_val = inputs[feat_name]
                
                # Format patient value
                if isinstance(raw_val, float):
                    raw_val_str = f"{raw_val:.2f}"
                else:
                    raw_val_str = str(raw_val)
                    
                feature_name_clean = feat_name.replace("_", " ").title()
                feature_names.append(feature_name_clean)
                patient_values.append(raw_val_str)
                top_shap_vals.append(feat_shap)
                
            df = pd.DataFrame({
                "Clinical Feature": feature_names,
                "Patient Value": patient_values,
                "SHAP Impact": top_shap_vals,
                "Direction": ["↑ Increases Risk" if v > 0 
                              else "↓ Decreases Risk" for v in top_shap_vals]
            })

            def color_direction(val):
                if "Increases" in str(val):
                    return "background-color: rgba(239,68,68,0.15); color: #EF4444"
                elif "Decreases" in str(val):
                    return "background-color: rgba(16,185,129,0.15); color: #34D399"
                return ""

            def color_shap(val):
                try:
                    if float(val) > 0:
                        return "color: #EF4444; font-weight: bold"
                    elif float(val) < 0:
                        return "color: #34D399; font-weight: bold"
                except:
                    pass
                return ""

            # Compatibility styling (map for pandas >= 2.1.0, applymap for older)
            pd_version = tuple(map(int, pd.__version__.split('.')[:2]))
            if pd_version >= (2, 1):
                styled_df = (
                    df.style
                      .map(color_direction, subset=["Direction"])
                      .map(color_shap, subset=["SHAP Impact"])
                      .format({"SHAP Impact": "{:+.4f}"})
                      .set_properties(**{
                          "font-size": "13px",
                          "border": "1px solid rgba(255,255,255,0.05)"
                      })
                      .hide(axis="index")
                )
            else:
                styled_df = (
                    df.style
                      .applymap(color_direction, subset=["Direction"])
                      .applymap(color_shap, subset=["SHAP Impact"])
                      .format({"SHAP Impact": "{:+.4f}"})
                      .set_properties(**{
                          "font-size": "13px",
                          "border": "1px solid rgba(255,255,255,0.05)"
                      })
                      .hide(axis="index")
                )

            st.dataframe(styled_df, use_container_width=True, height=350)
            
            # 4. PREDICTION UNCERTAINTY BAND
            st.markdown("""<div class="telemetry-header" style="margin-top: 20px;">PREDICTION UNCERTAINTY</div>""", unsafe_allow_html=True)
            
            mean_risk = res.get("mc_dropout_mean", risk_score)
            std_risk = res.get("mc_dropout_std", 0.0)
            
            lower_bound = max(0.0, mean_risk - 2 * std_risk)
            upper_bound = min(1.0, mean_risk + 2 * std_risk)
            
            col_u1, col_u2, col_u3 = st.columns(3)
            col_u1.metric("Point Estimate", f"{mean_risk:.1%}")
            col_u2.metric("Lower Bound (95%)", f"{lower_bound:.1%}")
            col_u3.metric("Upper Bound (95%)", f"{upper_bound:.1%}")
            
            st.caption("Uncertainty estimated via Monte Carlo Dropout (50 samples). "
                       "Wide intervals indicate the model is less confident about this patient's profile.")
            
        with col_right:
            st.markdown("""<div class="telemetry-header" style="margin-top: 25px;">GRADIENT EXPLANATION SHAP WATERFALL</div>""", unsafe_allow_html=True)
            
            # Generate and render custom waterfall plot with dark mode and base_value
            patient_series = pd.Series(inputs)
            fig = waterfall_plot(shap_vals, COLUMNS, patient_series, dark_mode=True, base_value=base_value)
            st.pyplot(fig)
            plt.close(fig)
            
            st.markdown("""
            <div style="font-size: 0.8rem; color: #64748B; margin-top: -10px; text-align: center; font-style: italic; font-family: monospace;">
                SHAP values indicate the direction and magnitude of a feature's effect relative to the model's base rate expectation (base_value).
            </div>
            """, unsafe_allow_html=True)
            
    # Collapsible Global Feature Importance panel at the bottom
    st.markdown("---")
    st.markdown("""<div class="telemetry-header">GLOBAL EXPLAINABILITY REPORT</div>""", unsafe_allow_html=True)
    with st.expander("📊 Global Model Feature Importance (Beeswarm View)"):
        st.markdown("Retrieving overall model behavior over the clinical test dataset population:")
        try:
            # Query /feature-importance
            importance_response = httpx.get(f"{API_URL}/feature-importance", timeout=10.0)
            if importance_response.status_code == 200:
                img_data = importance_response.json()["image"]
                decoded_image = base64.b64decode(img_data)
                st.image(decoded_image, use_container_width=True)
            else:
                st.info("Global feature importance plot is loading or currently unavailable. Ensure the API started correctly.")
        except Exception as e:
            st.warning(f"Unable to connect to API to fetch global beeswarm plot: {str(e)}")
            
    # Report Export Button Section (Full width, bottom of the page)
    st.markdown("---")
    st.markdown("""<div class="telemetry-header">REPORT GENERATION</div>""", unsafe_allow_html=True)
    try:
        pdf_path = generate_pdf_report(
            patient_data=inputs,
            risk_score=risk_score,
            risk_label=risk_label,
            shap_values=shap_vals.tolist(),
            feature_names=COLUMNS,
            narrative=plain_english,
            top_factors=top_factors
        )
        
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
            
        st.download_button(
            label="⬇ Export Clinical Patient Report (PDF)",
            data=pdf_bytes,
            file_name="clinical_patient_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    except Exception as e:
        st.error(f"Error compiling clinical report: {str(e)}")
else:
    with col_left:
        st.info("👈 Enter patient measurements and execute the risk analysis diagnostics.")
