import os
import sys
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score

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

def train_model(config_path: str = "config.yaml") -> None:
    """Trains the ClinicalRiskMLP model and saves the best checkpoint

    along with background data for SHAP.

    Args:
        config_path: Path to the yaml config file.
    """
    config = load_config(config_path)
    
    # Load configuration parameters
    processed_dir = config["paths"]["processed_dir"]
    checkpoint_dir = config["paths"]["checkpoint_dir"]
    model_path = os.path.join(checkpoint_dir, "best_model.pt")
    background_path = config["paths"]["background_data"]
    
    epochs = config["model"]["epochs"]
    batch_size = config["model"]["batch_size"]
    lr = config["model"]["lr"]
    weight_decay = config["model"]["weight_decay"]
    patience = config["model"]["patience"]
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 1. Load processed train and validation datasets
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    
    X_train = train_df.drop(columns=["hospital_expire_flag"]).values
    y_train = train_df["hospital_expire_flag"].values
    
    X_val = val_df.drop(columns=["hospital_expire_flag"]).values
    y_val = val_df["hospital_expire_flag"].values
    
    # Save a random sample of 100 scaled training rows for SHAP background data
    np.random.seed(42)
    bg_indices = np.random.choice(len(X_train), size=config["shap"]["background_samples"], replace=False)
    shap_background = X_train[bg_indices]
    np.save(background_path, shap_background)
    print(f"SHAP background data saved to {background_path}.")
    
    # Convert datasets to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 2. Compute dynamic pos_weight for BCEWithLogitsLoss to handle class imbalance
    num_pos = np.sum(y_train)
    num_neg = len(y_train) - num_pos
    pos_weight_val = num_neg / num_pos
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32)
    print(f"BCE pos_weight: {pos_weight_val:.4f} (based on training imbalance)")
    
    # 3. Instantiate model, optimizer, scheduler, and loss function
    # PyTorch model must run on CPU (no CUDA assumptions)
    device = torch.device("cpu")
    model = ClinicalRiskMLP(
        input_dim=config["model"]["input_dim"],
        hidden_dims=config["model"]["hidden_dims"],
        dropout=config["model"]["dropout"]
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Scheduler: ReduceLROnPlateau based on Validation AUC (maximize)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.1, patience=3
    )
    
    # 4. Training Loop
    best_val_auc = -1.0
    epochs_no_improve = 0
    
    print("Starting training loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss = train_loss / len(train_loader.dataset)
        
        # Validation evaluation
        model.eval()
        val_loss = 0.0
        val_logits_list = []
        val_targets_list = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                
                val_loss += loss.item() * batch_x.size(0)
                val_logits_list.append(logits.cpu().numpy())
                val_targets_list.append(batch_y.cpu().numpy())
                
        val_loss = val_loss / len(val_loader.dataset)
        val_logits = np.concatenate(val_logits_list, axis=0)
        val_targets = np.concatenate(val_targets_list, axis=0)
        
        # Calculate Validation AUC
        # Apply sigmoid to convert logits to probabilities
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_auc = roc_auc_score(val_targets, val_probs)
        
        # Step the learning rate scheduler based on Val AUC
        scheduler.step(val_auc)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
        
        # Early Stopping check
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            # Save the best model checkpoint
            torch.save(model.state_dict(), model_path)
            print(f" => Saved best model checkpoint to {model_path} with Val AUC: {val_auc:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best Val AUC was: {best_val_auc:.4f}")
                break
                
    print("Training completed.")

if __name__ == "__main__":
    config_file = "config.yaml"
    if not os.path.exists(config_file):
        config_file = "../config.yaml"
    train_model(config_file)
