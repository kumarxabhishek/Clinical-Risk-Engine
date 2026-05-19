import time
import httpx

API_URL = "http://127.0.0.1:8000"

def test_pipeline():
    print("Testing connection to FastAPI backend...")
    
    # 1. Test Health Check
    try:
        r_health = httpx.get(f"{API_URL}/health", timeout=10.0)
        assert r_health.status_code == 200, f"Health check failed: {r_health.text}"
        print("[OK] Health Check: OK")
    except Exception as e:
        print(f"[FAIL] Health Check failed: {e}")
        return False
        
    # 2. Test Predict Endpoint
    sample_payload = {
        "age": 70,
        "gender": 1,
        "apache_score": 85.0,
        "gcs_score": 9,
        "heart_rate": 105.0,
        "systolic_bp": 110.0,
        "diastolic_bp": 60.0,
        "respiratory_rate": 26.0,
        "temperature": 38.2,
        "spo2": 91.0,
        "creatinine": 2.1,
        "bun": 45.0,
        "sodium": 134.0,
        "wbc": 18.2,
        "hemoglobin": 9.5,
        "platelet_count": 140.0,
        "icu_los_hours": 48.0,
        "comorbidity_count": 4,
        "ventilated": 1,
        "vasopressor_use": 1
    }
    
    try:
        print("Sending POST request to /predict...")
        r_predict = httpx.post(f"{API_URL}/predict", json=sample_payload, timeout=30.0)
        assert r_predict.status_code == 200, f"Prediction failed: {r_predict.text}"
        pred_data = r_predict.json()
        print("[OK] Prediction: OK")
        print(f"  - Risk Score: {pred_data['risk_score'] * 100:.2f}%")
        print(f"  - Risk Label: {pred_data['risk_label']}")
        print(f"  - Top Factors:")
        for factor in pred_data["top_factors"]:
            print(f"    * {factor['feature']}: {factor['shap_value']:+.4f} ({factor['direction']})")
        print(f"  - Narrative: {pred_data['plain_english']}")
    except Exception as e:
        print(f"[FAIL] Prediction failed: {e}")
        return False
        
    # 3. Test Feature Importance Endpoint
    try:
        print("Fetching /feature-importance...")
        r_importance = httpx.get(f"{API_URL}/feature-importance", timeout=15.0)
        assert r_importance.status_code == 200, f"Feature importance failed: {r_importance.text}"
        imp_data = r_importance.json()
        assert "image" in imp_data, "No image key in response"
        img_len = len(imp_data["image"])
        print(f"[OK] Feature Importance Beeswarm Plot: OK (Base64 Image length: {img_len} characters)")
    except Exception as e:
        print(f"[FAIL] Feature Importance failed: {e}")
        return False
        
    print("\nAll integration checks passed successfully!")
    return True

if __name__ == "__main__":
    # Small delay to let server initialize if launched in script
    print("Waiting 3 seconds for server warm up...")
    time.sleep(3)
    test_pipeline()
