import sys
import os
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(BASE_DIR)

import secrets
from fastapi import FastAPI, HTTPException
from fastapi import Header
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel
from typing import Optional
from models.sma_predict import SMAPredictor
from models.predict import DiabetesPredictor

app = FastAPI(
    title="AI Diabetes Prediction API",
    description="API for diabetes risk prediction",
    version="1.0.0"
)

# CORS MUST be after app creation
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
print("API started successfully")


# =========================
# LOAD MODEL
# =========================
predictor = DiabetesPredictor()
predictor.load_model()


# =========================
# SCHEMA
# =========================
class PatientData(BaseModel):
    Pregnancies: Optional[int] = None
    Glucose: Optional[float] = None
    BloodPressure: Optional[float] = None
    SkinThickness: Optional[float] = None
    Insulin: Optional[float] = None
    BMI: Optional[float] = None
    DiabetesPedigreeFunction: Optional[float] = None
    Age: Optional[int] = None


# =========================
# ROUTES
# =========================
@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Diabetes Prediction API is running",
        "docs": "/docs"
    }


@app.post("/predict")
def predict_diabetes(patient: PatientData):
    try:
        data = patient.model_dump()

        prediction, probability = predictor.predict(data)
        interpretation = predictor.interpret_result(prediction, probability)

        return {
            "prediction": prediction,
            "probability": round(probability, 4),
            "risk": interpretation,
            "status": "success"
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (TypeError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.post("/explain")
def explain_prediction(patient: PatientData):
    try:
        explanation = predictor.explain(patient.model_dump())
        return {
            "status": "success",
            "explanation": explanation,
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (TypeError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None
    }


@app.get("/model-info")
def get_model_info():
    """Get detailed model information including feature importances"""
    try:
        model_info = predictor.get_model_info()
        return {
            "status": "success",
            "model_info": model_info
        }
    except (TypeError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=500, detail=str(error)) from error