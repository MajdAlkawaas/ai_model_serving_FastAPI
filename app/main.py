from fastapi import FastAPI, Depends, HTTPException, Request
from app.schemas.request_response import PatientData
from sklearn.base import BaseEstimator # For type hinting
from app.utils.model import load_model, convert_input, get_interpretation
from app.configs.logging import logger
import time
import pickle
import numpy as np
import os


# Initialize FastAPI App
app = FastAPI(
    title="Diabetes Progression Predictor",
    description="Predicts diabetes progression score from physiological features",
    version="1.5.0"
)

# HTTP middleware to log incoming requests and responses (status, duration)
@app.middleware("http")
async def log_requests(request: Request, call_next):
    # client can be None in some test contexts
    client = request.client.host if request.client else "unknown"
    logger.info(f"Incoming request: {request.method} {request.url.path} from {client}")
    start_time = time.time()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error while processing request")
        raise
    duration_ms = (time.time() - start_time) * 1000
    logger.info(
        f"Completed {request.method} {request.url.path} status_code={response.status_code} duration_ms={duration_ms:.2f}"
    )
    return response

# create endpoints
@app.get("/")
def health_check():
    logger.info(f"Health check request")
    return {"status": "healthy", "model": "diabetes_progression_v1"}

@app.post("/predict/{model_name}")
def predict_progression(patient: PatientData, 
                        model_name : str, 
                        model: BaseEstimator = Depends(load_model)):
    """
    Predict diabetes progression score
    """
    logger.info(f"prediction request")

    # We now have a 'model' object ready to use!
    if model is None: 
        logger.error(f"Model '{model_name}' not found.")
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    features = convert_input(patient)
    prediction = model.predict(features)[0]

    logger.info(f"Prediction was made with model '{model_name}'")

    # Return results
    return { "predicted_progression_score": round(prediction, 2),
            "model_type" : model.__class__.__name__,
             "interpretation"   : get_interpretation(prediction)}

