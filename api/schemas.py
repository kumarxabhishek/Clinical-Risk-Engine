from pydantic import BaseModel, Field
from typing import List

class PatientFeatures(BaseModel):
    """Pydantic model validating the 20 clinical features required for prediction."""
    age: int = Field(..., description="Age of the patient (years)", ge=18, le=100)
    gender: int = Field(..., description="Gender (0 = Female, 1 = Male)", ge=0, le=1)
    apache_score: float = Field(..., description="APACHE severity score", ge=0.0, le=150.0)
    gcs_score: int = Field(..., description="Glasgow Coma Scale score", ge=3, le=15)
    heart_rate: float = Field(..., description="Heart rate (bpm)", ge=30.0, le=200.0)
    systolic_bp: float = Field(..., description="Systolic blood pressure (mmHg)", ge=50.0, le=220.0)
    diastolic_bp: float = Field(..., description="Diastolic blood pressure (mmHg)", ge=30.0, le=120.0)
    respiratory_rate: float = Field(..., description="Respiratory rate (breaths/min)", ge=8.0, le=50.0)
    temperature: float = Field(..., description="Temperature (degrees Celsius)", ge=30.0, le=43.0)
    spo2: float = Field(..., description="Oxygen saturation (%)", ge=50.0, le=100.0)
    creatinine: float = Field(..., description="Creatinine level (mg/dL)", ge=0.1, le=15.0)
    bun: float = Field(..., description="Blood urea nitrogen (mg/dL)", ge=1.0, le=150.0)
    sodium: float = Field(..., description="Sodium level (mEq/L)", ge=100.0, le=160.0)
    wbc: float = Field(..., description="White blood cell count (x10^3/mcL)", ge=1.0, le=100.0)
    hemoglobin: float = Field(..., description="Hemoglobin level (g/dL)", ge=5.0, le=20.0)
    platelet_count: float = Field(..., description="Platelet count (x10^3/mcL)", ge=10.0, le=1000.0)
    icu_los_hours: float = Field(..., description="ICU length of stay (hours)", ge=0.0, le=720.0)
    comorbidity_count: int = Field(..., description="Number of chronic comorbidities", ge=0, le=15)
    ventilated: int = Field(..., description="Mechanical ventilation status (0 = No, 1 = Yes)", ge=0, le=1)
    vasopressor_use: int = Field(..., description="Vasopressor medication use (0 = No, 1 = Yes)", ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 65,
                "gender": 1,
                "apache_score": 75.0,
                "gcs_score": 12,
                "heart_rate": 90.0,
                "systolic_bp": 115.0,
                "diastolic_bp": 65.0,
                "respiratory_rate": 22.0,
                "temperature": 37.8,
                "spo2": 93.0,
                "creatinine": 1.8,
                "bun": 32.0,
                "sodium": 136.0,
                "wbc": 14.5,
                "hemoglobin": 10.2,
                "platelet_count": 180.0,
                "icu_los_hours": 36.0,
                "comorbidity_count": 3,
                "ventilated": 1,
                "vasopressor_use": 1
            }
        }
    }

class TopFactor(BaseModel):
    """Pydantic model representing a single major contributor to risk."""
    feature: str = Field(..., description="Name of the clinical feature")
    shap_value: float = Field(..., description="SHAP value indicating the impact size")
    direction: str = Field(..., description="Impact direction ('increases risk' or 'decreases risk')")

class RiskPredictionResponse(BaseModel):
    """Pydantic model containing the final prediction and explanations."""
    risk_score: float = Field(..., description="Predicted mortality risk probability (0.0 to 1.0)", ge=0.0, le=1.0)
    risk_label: str = Field(..., description="Risk tier ('Low Risk', 'Medium Risk', or 'High Risk')")
    shap_values: List[float] = Field(..., description="List of SHAP values for each of the 20 features in order")
    base_value: float = Field(..., description="SHAP expected value (base rate probability)")
    top_factors: List[TopFactor] = Field(..., description="Top 3 features contributing to the prediction")
    plain_english: str = Field(..., description="Textual explanation of the risk prediction and its main drivers")
    mc_dropout_mean: float = Field(0.0, description="Mean risk probability from MC Dropout")
    mc_dropout_std: float = Field(0.0, description="Standard deviation from MC Dropout")
