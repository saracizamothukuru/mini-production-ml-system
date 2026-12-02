from pathlib import Path
import sys
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "serving"))

from data_pipeline import load_raw_data, split_data  # noqa: E402
from app import app  # noqa: E402

client = TestClient(app)


def test_data_split_and_types():
    csv_path = ROOT_DIR / "data" / "Telco-Customer-Churn.csv"
    assert csv_path.exists(), "Dataset CSV must exist in data/"

    df = load_raw_data(csv_path)
    assert len(df) > 7000
    assert df["TotalCharges"].isna().sum() > 0 or df["TotalCharges"].dtype.kind in ("f", "i")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert len(X_train) > len(X_val)
    assert len(X_val) == len(X_test)
    assert set(y_train.dropna().unique()).issubset({0, 1})


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_payload():
    payload = {
        "customerID": "TEST-101",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1026.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["churn_prediction"] in (0, 1)
    assert data["model_version"] == "lgbm-v1"


def test_predict_invalid_payload_returns_422():
    bad_payload = {
        "gender": "Female",
        "SeniorCitizen": 5,  # invalid: must be 0 or 1
        "tenure": -3,        # invalid: must be >= 0
    }
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422