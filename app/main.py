from fastapi import FastAPI, Depends, HTTPException
from app.schemas.request_response import PatientData
from sklearn.base import BaseEstimator # For type hinting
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
def predict_progression(patient: PatientData, 
                        model_name : str, 
                        model: BaseEstimator = Depends(load_model)):
    """
    Predict diabetes progression score
    """
    # We now have a 'model' object ready to use!
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    features = convert_input(patient)
    prediction = model.predict(features)[0]


    # Return results
    return { "predicted_progression_score": round(prediction, 2),
            "model_type" : model.__class__.__name__,
             "interpretation"   : get_interpretation(prediction)}

