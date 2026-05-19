import os
import sys
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Ensure the parent directory is in the path to allow imports if needed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_config(config_path: str = "config.yaml") -> dict:
    """Loads configuration from a YAML file.

    Args:
        config_path: Path to the yaml config file.

    Returns:
        Dictionary of configuration parameters.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def simulate_icu_data(num_samples: int = 5000) -> pd.DataFrame:
    """Simulates realistic ICU patient data with correlations to hospital mortality.

    Args:
        num_samples: Number of patient rows to generate.

    Returns:
        Pandas DataFrame containing simulated patient data.
    """
    np.random.seed(42)
    
    # 1. Generate independent/physiologically sound distributions
    age = np.random.normal(63, 14, num_samples).astype(int)
    age = np.clip(age, 18, 100)
    
    gender = np.random.binomial(1, 0.52, num_samples)
    
    apache_score = np.random.normal(65, 24, num_samples)
    apache_score = np.clip(apache_score, 0, 150)
    
    # Glasgow Coma Scale: 15 is normal, some have lower scores
    gcs_score = np.ones(num_samples) * 15
    low_gcs_mask = np.random.rand(num_samples) < 0.3
    gcs_score[low_gcs_mask] = np.random.randint(3, 15, size=low_gcs_mask.sum())
    gcs_score = gcs_score.astype(int)
    
    heart_rate = np.random.normal(84, 16, num_samples)
    heart_rate = np.clip(heart_rate, 30, 200)
    
    systolic_bp = np.random.normal(120, 20, num_samples)
    systolic_bp = np.clip(systolic_bp, 50, 220)
    
    # Diastolic BP should correlate with Systolic BP
    diastolic_bp = systolic_bp * 0.6 + np.random.normal(8, 6, num_samples)
    diastolic_bp = np.clip(diastolic_bp, 30, 120)
    
    respiratory_rate = np.random.normal(20, 5, num_samples)
    respiratory_rate = np.clip(respiratory_rate, 8, 50)
    
    temperature = np.random.normal(37.0, 0.7, num_samples)
    temperature = np.clip(temperature, 30.0, 43.0)
    
    spo2 = np.random.normal(96.5, 3.0, num_samples)
    spo2 = np.clip(spo2, 50.0, 100.0)
    
    creatinine = np.random.lognormal(mean=0.0, sigma=0.5, size=num_samples) + 0.2
    creatinine = np.clip(creatinine, 0.1, 15.0)
    
    bun = creatinine * 18.0 + np.random.normal(5, 8, num_samples)
    bun = np.clip(bun, 1.0, 150.0)
    
    sodium = np.random.normal(138, 4.0, num_samples)
    sodium = np.clip(sodium, 100.0, 160.0)
    
    wbc = np.random.lognormal(mean=2.1, sigma=0.4, size=num_samples)
    wbc = np.clip(wbc, 1.0, 100.0)
    
    hemoglobin = np.random.normal(12.5, 2.0, num_samples)
    hemoglobin = np.clip(hemoglobin, 5.0, 20.0)
    
    platelet_count = np.random.normal(240, 80, num_samples)
    platelet_count = np.clip(platelet_count, 10.0, 1000.0)
    
    icu_los_hours = np.random.lognormal(mean=3.2, sigma=0.9, size=num_samples)
    icu_los_hours = np.clip(icu_los_hours, 1.0, 720.0)
    
    comorbidity_count = np.random.poisson(lam=1.8, size=num_samples)
    comorbidity_count = np.clip(comorbidity_count, 0, 15)
    
    ventilated = np.random.binomial(1, 0.22, num_samples)
    vasopressor_use = np.random.binomial(1, 0.18, num_samples)
    
    # 2. Compute probabilities and target label (hospital_expire_flag)
    # Define a clinical log-odds risk function
    log_odds = (
        -3.8
        + 0.02 * (age - 60)
        + 0.045 * (apache_score - 60)
        - 0.22 * (gcs_score - 15)
        + 0.65 * ventilated
        + 0.8 * vasopressor_use
        + 0.35 * (creatinine - 1.0)
        - 0.08 * (spo2 - 95)
        + 0.015 * (heart_rate - 80)
        + 0.12 * comorbidity_count
    )
    
    prob = 1.0 / (1.0 + np.exp(-log_odds))
    hospital_expire_flag = (np.random.rand(num_samples) < prob).astype(int)
    
    data = pd.DataFrame({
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
        "vasopressor_use": vasopressor_use,
        "hospital_expire_flag": hospital_expire_flag
    })
    
    # 3. Inject ~5% missing values randomly in features to test imputation
    features_to_inject_nan = ["creatinine", "bun", "temperature", "spo2", "heart_rate"]
    for col in features_to_inject_nan:
        mask = np.random.rand(num_samples) < 0.05
        data.loc[mask, col] = np.nan
        
    return data

def preprocess_pipeline(config_path: str = "config.yaml") -> None:
    """Executes the preprocessing pipeline including loading data, imputation,

    outlier clipping, scaling, and train/val/test splitting.

    Args:
        config_path: Path to the yaml config file.
    """
    config = load_config(config_path)
    raw_data_path = config["paths"]["raw_data"]
    processed_dir = config["paths"]["processed_dir"]
    checkpoint_dir = config["paths"]["checkpoint_dir"]
    scaler_path = config["paths"]["scaler_path"]
    
    # Ensure target directories exist
    os.makedirs(os.path.dirname(raw_data_path), exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Load or generate raw data
    if not os.path.exists(raw_data_path):
        print(f"Raw data file not found at {raw_data_path}. Simulating ICU data...")
        df_raw = simulate_icu_data(num_samples=5000)
        df_raw.to_csv(raw_data_path, index=False)
        print(f"Simulated data saved to {raw_data_path}.")
    else:
        print(f"Loading raw data from {raw_data_path}...")
        df_raw = pd.read_csv(raw_data_path)
        
    # Drop rows where target is null
    df_raw = df_raw.dropna(subset=["hospital_expire_flag"])
    
    # Split features and target
    X = df_raw.drop(columns=["hospital_expire_flag"])
    y = df_raw["hospital_expire_flag"]
    
    # Split data: 70% train, 15% validation, 15% test, stratified on target
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    print(f"Splits generated: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # Feature lists
    binary_cols = ["gender", "ventilated", "vasopressor_use"]
    continuous_cols = [col for col in X.columns if col not in binary_cols]
    
    # Impute missing values: Fit on train, transform all
    # Impute continuous with median, binary with mode
    imputation_values = {}
    for col in X.columns:
        if col in binary_cols:
            mode_val = X_train[col].mode().iloc[0]
            imputation_values[col] = mode_val
            X_train[col] = X_train[col].fillna(mode_val)
            X_val[col] = X_val[col].fillna(mode_val)
            X_test[col] = X_test[col].fillna(mode_val)
        else:
            median_val = X_train[col].median()
            imputation_values[col] = median_val
            X_train[col] = X_train[col].fillna(median_val)
            X_val[col] = X_val[col].fillna(median_val)
            X_test[col] = X_test[col].fillna(median_val)
            
    # Clip outliers using 1.5x IQR method on continuous features (Fit on train, transform all)
    for col in continuous_cols:
        q25 = X_train[col].quantile(0.25)
        q75 = X_train[col].quantile(0.75)
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        
        X_train[col] = np.clip(X_train[col], lower_bound, upper_bound)
        X_val[col] = np.clip(X_val[col], lower_bound, upper_bound)
        X_test[col] = np.clip(X_test[col], lower_bound, upper_bound)
        
    # StandardScaler on all features (both continuous and binary features are scaled for MLP input)
    # Fitting on training features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler using joblib
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}.")
    
    # Reassemble pandas DataFrames to save them as CSV files
    # Keeping feature names for downstream explanation usage
    train_processed = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_processed["hospital_expire_flag"] = y_train.values
    
    val_processed = pd.DataFrame(X_val_scaled, columns=X.columns)
    val_processed["hospital_expire_flag"] = y_val.values
    
    test_processed = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_processed["hospital_expire_flag"] = y_test.values
    
    # Save processed splits
    train_processed.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    val_processed.to_csv(os.path.join(processed_dir, "val.csv"), index=False)
    test_processed.to_csv(os.path.join(processed_dir, "test.csv"), index=False)
    print(f"Processed splits saved to {processed_dir}.")
    
    # Print class imbalance ratio
    train_pos = (y_train == 1).sum()
    train_neg = (y_train == 0).sum()
    print(f"Class imbalance ratio (Train): Neg={train_neg} / Pos={train_pos} ({train_neg/train_pos:.2f}:1)")

if __name__ == "__main__":
    # If config file is in parent directory or current directory, handle relative path
    config_file = "config.yaml"
    if not os.path.exists(config_file):
        config_file = "../config.yaml"
    preprocess_pipeline(config_file)
