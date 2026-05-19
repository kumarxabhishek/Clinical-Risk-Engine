import os
import sys
import yaml
import joblib
import numpy as np
import pandas as pd
import torch

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.model import ClinicalRiskMLP
from explainer.shap_explainer import ClinicalSHAPExplainer
from api.schemas import PatientFeatures, RiskPredictionResponse, TopFactor

# Features list in exact order
COLUMNS = [
    "age", "gender", "apache_score", "gcs_score", "heart_rate",
    "systolic_bp", "diastolic_bp", "respiratory_rate", "temperature", "spo2",
    "creatinine", "bun", "sodium", "wbc", "hemoglobin", "platelet_count",
    "icu_los_hours", "comorbidity_count", "ventilated", "vasopressor_use"
]

class ClinicalRiskPredictor:
    """Class coordinating data scaling, model inference, and SHAP explanations

    for single patient records.
    """
    def __init__(self, config_path: str = "config.yaml"):
        """Initializes the predictor by loading configuration, model, scaler, and SHAP.

        Args:
            config_path: Path to the configuration YAML file.
        """
        # Load config
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        checkpoint_dir = self.config["paths"]["checkpoint_dir"]
        model_path = os.path.join(checkpoint_dir, "best_model.pt")
        scaler_path = self.config["paths"]["scaler_path"]
        background_path = self.config["paths"]["background_data"]
        
        # Load scaler
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found at {scaler_path}. Please run preprocess.py first.")
        self.scaler = joblib.load(scaler_path)
        
        # Load PyTorch model (runs on CPU)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Please run train.py first.")
            
        self.device = torch.device("cpu")
        self.model = ClinicalRiskMLP(
            input_dim=self.config["model"]["input_dim"],
            hidden_dims=self.config["model"]["hidden_dims"],
            dropout=self.config["model"]["dropout"]
        ).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        # Load SHAP background data and initialize explainer
        if not os.path.exists(background_path):
            raise FileNotFoundError(f"SHAP background data not found at {background_path}. Please run train.py first.")
        self.background_data = np.load(background_path)
        
        self.shap_explainer = ClinicalSHAPExplainer(self.model, self.background_data)
        
    def predict_and_explain(self, patient: PatientFeatures) -> RiskPredictionResponse:
        """Scales inputs, computes risk score, runs SHAP explanations, and builds response.

        Args:
            patient: Pydantic PatientFeatures instance containing patient measurements.

        Returns:
            RiskPredictionResponse containing risk score, explanations, and plain English summary.
        """
        # 1. Convert patient features to dictionary and then DataFrame with correct order
        patient_dict = patient.model_dump()
        df_raw = pd.DataFrame([patient_dict])[COLUMNS]
        
        # 2. Scale features using scaler fitted during preprocessing
        x_scaled = self.scaler.transform(df_raw)
        
        # 3. Model Inference (Risk Score probability)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(x_tensor)
            risk_score = float(torch.sigmoid(logits).cpu().numpy()[0, 0])
            
        # 3b. Monte Carlo Dropout uncertainty estimation
        # Keep the model in eval mode, but explicitly enable dropout layers to active training mode
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
                
        mc_risks = []
        with torch.no_grad():
            for _ in range(50):
                logits_mc = self.model(x_tensor)
                risk_mc = float(torch.sigmoid(logits_mc).cpu().numpy()[0, 0])
                mc_risks.append(risk_mc)
        # Restore evaluation mode for all layers
        self.model.eval()
        
        mc_dropout_mean = float(np.mean(mc_risks))
        mc_dropout_std = float(np.std(mc_risks))
            
        # 4. Determine risk label tier
        if risk_score < 0.3:
            risk_label = "Low Risk"
        elif risk_score <= 0.6:
            risk_label = "Medium Risk"
        else:
            risk_label = "High Risk"
            
        # 5. Compute SHAP explanations
        shap_values, expected_value = self.shap_explainer.explain_patient(x_scaled[0])
        
        # 6. Extract top contributing factors (top 3 in absolute SHAP value)
        abs_shap_values = np.abs(shap_values)
        top_3_indices = np.argsort(abs_shap_values)[::-1][:3]
        
        top_factors = []
        for idx in top_3_indices:
            feature_name = COLUMNS[idx]
            shap_val = float(shap_values[idx])
            direction = "increases risk" if shap_val >= 0 else "decreases risk"
            
            top_factors.append(TopFactor(
                feature=feature_name,
                shap_value=shap_val,
                direction=direction
            ))
            
        # 7. Generate plain English explanation summary
        # Human-readable format of top features
        factor_desc = []
        for tf in top_factors:
            clean_name = tf.feature.replace("_", " ").upper()
            dir_str = "elevated/increased" if tf.shap_value >= 0 else "reduced/improved"
            # Special phrasing for common features
            if tf.feature == "gcs_score":
                dir_str = "low GCS (neurological impairment)" if tf.shap_value >= 0 else "high GCS"
            elif tf.feature == "age":
                dir_str = "advanced age" if tf.shap_value >= 0 else "younger age"
            elif tf.feature == "ventilated":
                val = patient_dict[tf.feature]
                dir_str = "mechanical ventilation" if val == 1 else "no mechanical ventilation"
            elif tf.feature == "vasopressor_use":
                val = patient_dict[tf.feature]
                dir_str = "use of vasopressors" if val == 1 else "no vasopressor use"
            else:
                val = patient_dict[tf.feature]
                formatted_val = f"{val:.1f}" if isinstance(val, float) else str(val)
                dir_str = f"{dir_str} {clean_name} ({formatted_val})"
            factor_desc.append(dir_str)
            
        plain_english = (
            f"This patient has a {risk_label.upper()} of mortality ({risk_score * 100:.1f}%). "
            f"The primary drivers are {factor_desc[0]}, followed by {factor_desc[1]}, and {factor_desc[2]}."
        )
        
        return RiskPredictionResponse(
            risk_score=risk_score,
            risk_label=risk_label,
            shap_values=shap_values.tolist(),
            base_value=expected_value,
            top_factors=top_factors,
            plain_english=plain_english,
            mc_dropout_mean=mc_dropout_mean,
            mc_dropout_std=mc_dropout_std
        )
