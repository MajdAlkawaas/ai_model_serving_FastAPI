from fastapi import FastAPI
from app.schemas.request_response import PatientData
from app.utils.model import load_model, convert_input, get_interpretation
import pickle
import numpy as np
import os


# Initialize FastAPI App
app = FastAPI(
    title="Diabetes Progression Predictor",
    description="Predicts diabetes progression score from physiological features",
    version="1.5.0"
)

# create endpoints
@app.get("/")
def health_check():
    return {"status": "healthy", "model": "diabetes_progression_v1"}

@app.post("/predict/{model_name}")
def predict_progression(patient: PatientData, model_name : str):
    """
    Predict diabetes progression score
    """
    features = convert_input(patient)

    model = load_model(model_name)

    

    # Make prediction
    prediction = model.predict(features)[0]

    # Return results
    return { "predicted_progression_score": round(prediction, 2),
            "model_type" : model.__class__.__name__,
             "interpretation"   : get_interpretation(prediction)}

