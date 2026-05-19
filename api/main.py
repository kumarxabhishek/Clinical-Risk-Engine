import os
import sys
import io
import base64
import logging
import yaml
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import matplotlib
# Use non-interactive backend for matplotlib in FastAPI service to prevent GUI errors
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.schemas import PatientFeatures, RiskPredictionResponse
from api.predictor import ClinicalRiskPredictor, COLUMNS
from explainer.plots import beeswarm_plot

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("clinical_risk_api")

# Global predictor and beeswarm image base64 cache
predictor = None
global_beeswarm_base64 = ""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager that handles startup resource loading

    and precomputes the global feature importance beeswarm plot.
    """
    global predictor, global_beeswarm_base64
    logger.info("Initializing Clinical Risk Prediction Engine resources...")
    
    try:
        # 1. Load the predictor (loads model, scaler, and SHAP background)
        config_path = "config.yaml"
        if not os.path.exists(config_path):
            config_path = "../config.yaml"
        predictor = ClinicalRiskPredictor(config_path=config_path)
        logger.info("Predictor loaded successfully.")
        
        # 2. Precompute Global Beeswarm Plot on test data to speed up API responses
        processed_dir = predictor.config["paths"]["processed_dir"]
        test_path = os.path.join(processed_dir, "test.csv")
        
        if os.path.exists(test_path):
            logger.info("Precomputing global SHAP feature importance on test set...")
            test_df = pd.read_csv(test_path).head(100) # Use 100 test patients for speed
            X_test_scaled = test_df.drop(columns=["hospital_expire_flag"]).values
            
            # Compute SHAP values for test rows in batch
            # We use 100 samples per calculation for speed
            # KernelExplainer.shap_values can accept 2D array
            logger.info("Running SHAP explanations on test subset...")
            shap_values_list = []
            
            # Explain patient records one by one or in small batches to monitor progress
            for i, row in enumerate(X_test_scaled):
                # Using smaller nsamples (e.g. 50) for the global beeswarm precomputation
                # to ensure startup is fast and fits within time constraints.
                shap_vals, _ = predictor.shap_explainer.explain_patient(row, nsamples=50)
                shap_values_list.append(shap_vals)
                if (i + 1) % 25 == 0:
                    logger.info(f"Computed SHAP values for {i + 1}/100 patients.")
                    
            shap_values_matrix = np.array(shap_values_list)
            
            # Generate the beeswarm plot
            logger.info("Generating global beeswarm plot...")
            fig = beeswarm_plot(shap_values_matrix, COLUMNS, dark_mode=True)
            
            # Convert plot to base64 PNG
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
            buf.seek(0)
            global_beeswarm_base64 = base64.b64encode(buf.read()).decode("utf-8")
            plt.close(fig)
            logger.info("Global beeswarm plot successfully cached in memory.")
        else:
            logger.warning(f"Test dataset not found at {test_path}. Global feature importance plot will not be available.")
            
    except Exception as e:
        logger.error(f"Startup error: {str(e)}", exc_info=True)
        # We don't crash the server, but prediction endpoints will fail if predictor is None
        
    yield
    
    # Clean up resources (if any)
    logger.info("Shutting down and cleaning resources...")

# Create FastAPI application
app = FastAPI(
    title="Clinical Risk Prediction Engine API",
    description="Explainable AI API for ICU Patient Mortality Risk Prediction using PyTorch and SHAP.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware (Allow all origins for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    """Health check endpoint to verify backend operational status."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor resources not initialized.")
    return {"status": "ok"}

@app.post("/predict", response_model=RiskPredictionResponse)
def predict_risk(patient: PatientFeatures):
    """Calculates mortality risk score and returns feature contributions (SHAP) for a patient.

    Args:
        patient: PatientFeatures schema validated input.

    Returns:
        RiskPredictionResponse JSON object.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model predictor is not initialized.")
        
    try:
        response = predictor.predict_and_explain(patient)
        return response
    except FileNotFoundError as e:
        logger.error(f"Inference dependency error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model files missing: {str(e)}")
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"An internal error occurred during prediction: {str(e)}")

@app.get("/feature-importance")
def get_global_importance():
    """Returns the precomputed global feature importance beeswarm plot as a base64 encoded PNG.

    Returns:
        JSON with the base64 encoded image string.
    """
    if not global_beeswarm_base64:
        raise HTTPException(
            status_code=404, 
            detail="Global beeswarm plot is not available. Ensure preprocess.py and train.py have run, and test.csv exists."
        )
    return {"image": global_beeswarm_base64}

if __name__ == "__main__":
    import uvicorn
    # Load settings from config
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        config_path = "../config.yaml"
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    host = config["api"].get("host", "0.0.0.0")
    port = config["api"].get("port", 8000)
    
    uvicorn.run(app, host=host, port=port)
