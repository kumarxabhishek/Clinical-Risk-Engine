import os
import sys
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    f1_score, accuracy_score, brier_score_loss, confusion_matrix,
    roc_auc_score
)
from sklearn.calibration import calibration_curve

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from model.model import ClinicalRiskMLP
except (ImportError, ModuleNotFoundError):
    from model import ClinicalRiskMLP

def load_config(config_path: str = "config.yaml") -> dict:
    """Loads configuration parameters from a YAML file.

    Args:
        config_path: Path to the yaml config file.

    Returns:
        Dictionary of configuration parameters.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def evaluate_model(config_path: str = "config.yaml") -> None:
    """Evaluates the trained ClinicalRiskMLP model on the test dataset.

    Computes performance metrics (AUC-ROC, AUC-PR, F1, Accuracy, Brier Score),
    prints the confusion matrix, and saves ROC, PR, and calibration curves.

    Args:
        config_path: Path to the yaml config file.
    """
    config = load_config(config_path)
    processed_dir = config["paths"]["processed_dir"]
    checkpoint_dir = config["paths"]["checkpoint_dir"]
    model_path = os.path.join(checkpoint_dir, "best_model.pt")
    plot_save_path = os.path.join(checkpoint_dir, "evaluation_metrics.png")
    
    # 1. Load test dataset
    test_path = os.path.join(processed_dir, "test.csv")
    if not os.path.exists(test_path):
        print(f"Test dataset not found at {test_path}. Please run preprocess.py first.")
        return
        
    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=["hospital_expire_flag"]).values
    y_test = test_df["hospital_expire_flag"].values
    
    # 2. Load model
    if not os.path.exists(model_path):
        print(f"Model checkpoint not found at {model_path}. Please run train.py first.")
        return
        
    device = torch.device("cpu")
    model = ClinicalRiskMLP(
        input_dim=config["model"]["input_dim"],
        hidden_dims=config["model"]["hidden_dims"],
        dropout=config["model"]["dropout"]
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 3. Predict on test dataset
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(X_test_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().squeeze()
        
    # Predict binary labels (threshold = 0.5)
    preds = (probs >= 0.5).astype(int)
    
    # 4. Calculate metrics
    auc_roc = roc_auc_score(y_test, probs)
    auc_pr = average_precision_score(y_test, probs)
    f1 = f1_score(y_test, preds)
    accuracy = accuracy_score(y_test, preds)
    brier = brier_score_loss(y_test, probs)
    cm = confusion_matrix(y_test, preds)
    
    print("\n" + "="*40)
    print("CLINICAL RISK MODEL EVALUATION ON TEST SET")
    print("="*40)
    print(f"AUC-ROC (Area under ROC Curve):     {auc_roc:.4f}")
    print(f"AUC-PR (Area under PR Curve):       {auc_pr:.4f}")
    print(f"F1-Score (Threshold = 0.5):        {f1:.4f}")
    print(f"Accuracy:                           {accuracy:.4f}")
    print(f"Brier Score (Calibration error):    {brier:.4f}")
    print("-"*40)
    print("Confusion Matrix:")
    print(f"True Negative (Survived):  {cm[0, 0]:<5} | False Positive (Pred Died): {cm[0, 1]}")
    print(f"False Negative (Pred Surv): {cm[1, 0]:<5} | True Positive (Died):       {cm[1, 1]}")
    print("="*40)
    
    # 5. Plot curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    axes[0].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {auc_roc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Receiver Operating Characteristic (ROC)")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    
    # Plot 2: Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, probs)
    axes[1].plot(recall, precision, color="blue", lw=2, label=f"PR Curve (AUC = {auc_pr:.3f})")
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall (PR) Curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    
    # Plot 3: Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
    axes[2].plot(prob_pred, prob_true, marker="o", linewidth=2, color="green", label="Model Calibration")
    axes[2].plot([0, 1], [0, 1], color="navy", linestyle="--", label="Perfect Calibration")
    axes[2].set_xlim([0.0, 1.0])
    axes[2].set_ylim([0.0, 1.05])
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].set_title("Calibration Curve (Reliability Diagram)")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(plot_save_path, dpi=300)
    plt.close()
    print(f"Evaluation plots saved to {plot_save_path}.")

if __name__ == "__main__":
    config_file = "config.yaml"
    if not os.path.exists(config_file):
        config_file = "../config.yaml"
    evaluate_model(config_file)
