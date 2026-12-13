import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# 1. Cargar configuración y artefactos entrenados al iniciar el servidor
with open("model_config.json", "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

MODEL = tf.keras.models.load_model(CONFIG["model_file"])
SCALER = joblib.load(CONFIG["scaler_file"])
FEATURE_COLUMNS = CONFIG["feature_columns"]
OPTIMAL_THRESHOLD = CONFIG["optimal_threshold"]
REVIEW_THRESHOLD = CONFIG["review_threshold"]

app = FastAPI(
    title="API de Detección de Fraude Bancario (MLP)",
    description="Microservicio de inferencia en tiempo real basado en Red Neuronal Profunda.",
    version="1.0.0"
)

# 2. Esquema de validación de entrada (Contrato JSON)
class TransaccionRequest(BaseModel):
    Time: float = Field(..., description="Segundos transcurridos desde la primera transacción")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0, description="Monto de la transacción")

@app.get("/health")
def health_check():
    return {
        "status": "online",
        "model": CONFIG["model_file"],
        "optimal_threshold": OPTIMAL_THRESHOLD,
        "review_threshold": REVIEW_THRESHOLD
    }

@app.post("/predict")
def predict_fraud(tx: TransaccionRequest):
    try:
        # Convertir el JSON validado a DataFrame respetando el orden exacto de entrenamiento
        datos = pd.DataFrame([tx.model_dump()])[FEATURE_COLUMNS]
        
        # Aplicar el mismo RobustScaler ajustado en entrenamiento
        datos[["Time", "Amount"]] = SCALER.transform(datos[["Time", "Amount"]])
        
        # Inferencia con la red neuronal
        probabilidad = float(MODEL.predict(datos, verbose=0)[0][0])
        
        if probabilidad >= OPTIMAL_THRESHOLD:
            decision = "BLOCK"
            riesgo = "ALTO"
        elif probabilidad >= REVIEW_THRESHOLD:
            decision = "REVIEW"
            riesgo = "MEDIO"
        else:
            decision = "APPROVE"
            riesgo = "BAJO"
            
        return {
            "fraud_probability": round(probabilidad, 6),
            "decision": decision,
            "risk_level": riesgo,
            "thresholds_applied": {
                "review": REVIEW_THRESHOLD,
                "block": OPTIMAL_THRESHOLD
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en inferencia: {str(e)}")