# Clinical Risk Prediction Engine

An explainable AI (XAI) system that predicts ICU patient 30-day mortality risk and provides per-patient SHAP explanations via an interactive clinician-facing dashboard.

---

## Architecture Overview

Below is the conceptual architecture of the engine:

```
              ┌──────────────────────────┐
              │  Physiological Inputs    │
              │  (Age, Vitals, Labs)     │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │      StandardScaler      │
              │       (scaler.pkl)       │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │    PyTorch MLP Model     │
              │     (best_model.pt)      │
              └──────┬────────────┬──────┘
                     │            │
         (Logits)    │            │ (Perturbed Features)
                     ▼            ▼
              ┌───────────┐  ┌───────────┐
              │  Sigmoid  │  │   SHAP    │
              │ Activation│  │  Kernel   │
              └──────┬────┘  │ Explainer │
                     │       └────┬──────
                     │            │
                     ▼            ▼
             ┌──────────────────────────┐
             │       FastAPI API        │
             │      (api/main.py)       │
             └─────────────┬────────────┘
                           │
                     (JSON Response)
                           │
                           ▼
             ┌──────────────────────────┐
             │    Streamlit Dashboard   │
             │    (dashboard/app.py)    │
             └──────────────────────────┘
```

---

## Directory Structure

```
clinical-risk-engine/
├── data/
│   ├── raw/                  # Raw patient CSVs (simulated or real)
│   ├── processed/            # Cleaned, imputed, scaled splits
│   └── preprocess.py         # Full data simulation and preprocessing pipeline
├── model/
│   ├── train.py              # PyTorch MLP training loop
│   ├── evaluate.py           # Evaluation script generating curves & metrics
│   ├── model.py              # PyTorch model definition
│   └── checkpoints/          # Saved model.pt, scaler.pkl, and evaluation charts
├── explainer/
│   ├── shap_explainer.py     # Wrapper class for SHAP KernelExplainer
│   └── plots.py              # Waterfall, force, and beeswarm generators
├── api/
│   ├── main.py               # FastAPI server
│   ├── schemas.py            # Pydantic request/response schemas
│   └── predictor.py          # Prediction coordinator running scaling + inference + SHAP
├── dashboard/
│   └── app.py                # Streamlit UI dashboard
├── requirements.txt          # Package dependencies
├── README.md                 # System overview and usage instructions
└── config.yaml               # Hyperparameters, settings, and filesystem paths
```

---

## Setup and Installation

### 1. Prerequisites
- Python 3.10 or newer

### 2. Environment Setup
Clone or copy the directory and set up a virtual environment:

```bash
# Navigate to the workspace directory
cd clinical-risk-engine

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install the dependencies
pip install -r requirements.txt
```

---

## Workflow Execution

Follow these steps in order to run the full pipeline:

### Step 1: Preprocess Data
Runs the simulation (generating 5,000 realistic ICU records if the raw file is not present), performs imputation, outlier clipping, scales numerical inputs, and saves train/val/test splits.

```bash
python data/preprocess.py
```

### Step 2: Train Model
Trains the PyTorch MLP on the processed training set, automatically calculates class imbalance weighting (`pos_weight`), and monitors validation AUC. Early stopping is applied, and the best checkpoint is saved.

```bash
python model/train.py
```

### Step 3: Evaluate Model
Generates performance metrics (AUC-ROC, AUC-PR, F1-Score, Brier Score, and Confusion Matrix) on the test dataset and saves evaluation charts.

```bash
python model/evaluate.py
```

### Step 4: Run FastAPI Backend
Launches the FastAPI server to expose prediction and health endpoints. During startup, the server automatically loads model weights and precomputes population-level SHAP feature importances.

```bash
python api/main.py
```
*The API is hosted on `http://localhost:8000`.*

### Step 5: Start Streamlit Dashboard
Starts the clinical user interface in the browser.

```bash
streamlit run dashboard/app.py
```
*Access the interface at `http://localhost:8501`.*

---

## API Documentation

### POST /predict
Predicts 30-day mortality risk score and returns individual SHAP values and top clinical drivers.

#### Sample Request
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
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
     }'
```

#### Sample Response
```json
{
  "risk_score": 0.542,
  "risk_label": "Medium Risk",
  "shap_values": [0.015, -0.002, 0.184, 0.082, 0.011, -0.005, 0.002, 0.018, 0.005, 0.024, 0.091, 0.008, 0.003, 0.002, -0.001, -0.002, 0.012, 0.045, 0.032, 0.015],
  "base_value": 0.126,
  "top_factors": [
    {"feature": "apache_score", "shap_value": 0.184, "direction": "increases risk"},
    {"feature": "creatinine", "shap_value": 0.091, "direction": "increases risk"},
    {"feature": "gcs_score", "shap_value": 0.082, "direction": "increases risk"}
  ],
  "plain_english": "This patient has a MEDIUM RISK of mortality (54.2%). The primary drivers are elevated APACHE SCORE, elevated CREATININE (1.8), and low GCS (neurological impairment)."
}
```

### GET /health
Returns `{"status": "ok"}` when the engine is loaded.

### GET /feature-importance
Returns the global beeswarm plot of model feature importance as a base64 encoded PNG.

---

## Dataset Citation
This system is configured to simulate dataset specifications mimicking variables from the **eICU Collaborative Research Database (eICU-CRD)**:

> *Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation [Online]. 101 (23), pp. e215–e220.*
