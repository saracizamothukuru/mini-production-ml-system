from functools import lru_cache
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


class ChurnRequest(BaseModel):
    customerID: str = Field(default="CUST-0001")
    gender: str = Field(..., min_length=1)
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str = Field(..., min_length=1)
    Dependents: str = Field(..., min_length=1)
    tenure: int = Field(..., ge=0, le=120)
    PhoneService: str = Field(..., min_length=1)
    MultipleLines: str = Field(..., min_length=1)
    InternetService: str = Field(..., min_length=1)
    OnlineSecurity: str = Field(..., min_length=1)
    OnlineBackup: str = Field(..., min_length=1)
    DeviceProtection: str = Field(..., min_length=1)
    TechSupport: str = Field(..., min_length=1)
    StreamingTV: str = Field(..., min_length=1)
    StreamingMovies: str = Field(..., min_length=1)
    Contract: str = Field(..., min_length=1)
    PaperlessBilling: str = Field(..., min_length=1)
    PaymentMethod: str = Field(..., min_length=1)
    MonthlyCharges: float = Field(..., ge=0.0, le=1000.0)
    TotalCharges: float | None = Field(default=None, ge=0.0, le=100000.0)


class ChurnResponse(BaseModel):
    customerID: str
    churn_probability: float
    churn_prediction: int
    threshold_used: float
    model_version: str


@lru_cache(maxsize=1)
def load_assets():
    prep_path = ARTIFACTS_DIR / "preprocessor.joblib"
    model_path = ARTIFACTS_DIR / "model.joblib"
    cfg_path = ARTIFACTS_DIR / "config.json"

    if not prep_path.exists() or not model_path.exists():
        raise FileNotFoundError("Model or preprocessor artifact is missing. Run src/train.py first.")

    preprocessor = joblib.load(prep_path)
    model = joblib.load(model_path)
    threshold = 0.5
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        threshold = float(cfg.get("threshold", 0.5))
    return preprocessor, model, threshold


app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")


@app.get("/health")
def health():
    try:
        load_assets()
        return {"status": "ok", "model_loaded": True}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict", response_model=ChurnResponse)
def predict(payload: ChurnRequest):
    try:
        preprocessor, model, threshold = load_assets()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    row = payload.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]

    df = pd.DataFrame([row])
    X_t = preprocessor.transform(df)
    prob = float(model.predict_proba(X_t)[0, 1])
    pred = int(prob >= threshold)

    return ChurnResponse(
        customerID=payload.customerID,
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        threshold_used=round(threshold, 4),
        model_version="lgbm-v1",
    )