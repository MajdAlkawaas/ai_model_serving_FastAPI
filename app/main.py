from fastapi import FastAPI, Depends, HTTPException, Request, status
from app.schemas.request_response import PatientData, PredictionResponse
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


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    HTTP middleware to log incoming requests and responses (status, duration)
    Args:
        request (Request): request object (starlet)
        call_next: method that we call for the request to continue to the
          rest of the middleware or go to its endpoint method.
    Returns: 
        response: response object
    """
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



@app.post("/predict/{model_name}",
          response_model=PredictionResponse,
          status_code=status.HTTP_200_OK)
def predict_progression(patient: PatientData, 
                        model_name : str, 
                        model: BaseEstimator = Depends(load_model)) -> PredictionResponse:
    """
    Predict diabetes progression score
    Args:
        patient (PatientData): data schema for the model's input data.
        model_name (str): defined the model name used to make the prediction,
        name of this argument should match the name of the argument in the
        declaration of the load_model method for it to be resolved correctly
        by fast API during the dependency injection.
        model (BaseEstimator): sk-learn model for making the prediction.
    Returns:
        response (PredictionResponse): custom response data schema which
        contains the prediction score, model name, interpretation. 

    """
    logger.info(f"prediction request")

    input_features  = convert_input(patient)
    
    try:
        prediction:float = model.predict(input_features )[0]
    except Exception as e:
        logger.exception("Error during model prediction")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Model prediction failed")
    
    

    logger.info(f"Prediction was made with model '{model_name}'")

    response = PredictionResponse( 
        predicted_progression_score=round(prediction, 2),
        model_type=model.__class__.__name__,
        interpretation=get_interpretation(prediction),)

    # Return results
    return response

