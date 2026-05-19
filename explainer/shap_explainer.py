import os
import sys
import yaml
import numpy as np
import torch
import shap

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class ClinicalSHAPExplainer:
    """Wrapper class for shap.KernelExplainer to explain predictions

    from the PyTorch ClinicalRiskMLP model.
    """
    def __init__(self, model: torch.nn.Module, background_data: np.ndarray):
        """Initializes the SHAP KernelExplainer.

        Args:
            model: Trained PyTorch MLP model.
            background_data: Pre-scaled numpy array of shape (N, 20) representing
                the background reference dataset.
        """
        self.model = model
        self.background_data = background_data
        
        # Define prediction function for SHAP.
        # It takes a 2D numpy array of features, runs PyTorch model inference,
        # applies sigmoid, and returns a 1D numpy array of probabilities.
        def predict_fn(x: np.ndarray) -> np.ndarray:
            self.model.eval()
            x_tensor = torch.tensor(x, dtype=torch.float32)
            with torch.no_grad():
                logits = self.model(x_tensor)
                probs = torch.sigmoid(logits).cpu().numpy()
            # If batch size is 1, ensure output is 1D array.
            return probs.squeeze(axis=-1)
            
        # Initialize model-agnostic KernelExplainer
        self.explainer = shap.KernelExplainer(predict_fn, self.background_data)
        
    def explain_patient(self, patient_features_scaled: np.ndarray, nsamples: int = 100) -> tuple:
        """Computes SHAP values for a single patient's scaled features.

        Args:
            patient_features_scaled: 1D or 2D numpy array of scaled features (shape (20,) or (1, 20)).
            nsamples: Number of samples to draw for SHAP computation. Lower numbers are faster.

        Returns:
            A tuple (shap_values_array, expected_value) where:
            - shap_values_array is a 1D numpy array of shape (20,) representing feature contributions.
            - expected_value is a float representing the base rate (average prediction on background data).
        """
        # Ensure 2D input
        if patient_features_scaled.ndim == 1:
            x_in = patient_features_scaled.reshape(1, -1)
        else:
            x_in = patient_features_scaled
            
        # Compute SHAP values
        shap_vals = self.explainer.shap_values(x_in, nsamples=nsamples)
        expected_val = self.explainer.expected_value
        
        # Handle list returns or extra dimensions from KernelExplainer
        if isinstance(shap_vals, list):
            # For some SHAP versions, binary classification returns list of two arrays
            # [neg_class_shap, pos_class_shap]. We want the positive class (index 1 or index 0 if only one is returned).
            if len(shap_vals) > 1:
                shap_vals = shap_vals[1]
            else:
                shap_vals = shap_vals[0]
                
        # Squeeze down to 1D array (20,)
        if isinstance(shap_vals, np.ndarray) and shap_vals.ndim > 1:
            shap_vals = shap_vals.squeeze(axis=0)
            
        if isinstance(expected_val, (list, np.ndarray)):
            if len(expected_val) > 1:
                expected_val = float(expected_val[1])
            else:
                expected_val = float(expected_val[0])
        else:
            expected_val = float(expected_val)
            
        return shap_vals, expected_val
