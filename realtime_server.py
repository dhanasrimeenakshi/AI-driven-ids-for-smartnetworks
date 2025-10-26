# realtime_server.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

from preprocess import feature_engineer

app = FastAPI()

# Load models and scaler at startup
MODEL_DIR = "models"

rf_model_path = os.path.join(MODEL_DIR, "rf_model.joblib")
iso_model_path = os.path.join(MODEL_DIR, "iso_model.joblib")
scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")

rf_model = joblib.load(rf_model_path)
iso_model = joblib.load(iso_model_path)
scaler = joblib.load(scaler_path)

# Pydantic model for incoming requests
class FlowData(BaseModel):
    # Accept any dictionary of features
    data: dict

@app.post("/predict")
def predict(flow: FlowData):
    try:
        df = pd.DataFrame([flow.data])

        # Apply same feature engineering as training
        X, _ = feature_engineer(df)

        if scaler is None:
            return {"error": "Scaler not loaded"}

        X_scaled = scaler.transform(X)

        # RandomForest prediction
        rf_pred = rf_model.predict(X_scaled)
        rf_proba = rf_model.predict_proba(X_scaled).tolist()

        # IsolationForest prediction
        iso_pred = iso_model.predict(X_scaled)  # -1 anomaly, 1 normal
        iso_label = (iso_pred == -1).astype(int)  # convert -1 -> 1 (attack), 1 -> 0 (normal)

        return {
            "rf_prediction": int(rf_pred[0]),
            "rf_proba": rf_proba[0],
            "iso_label": int(iso_label[0])
        }

    except Exception as e:
        return {"error": str(e)}

@app.get("/health")
def health():
    return {"status": "ok"}
