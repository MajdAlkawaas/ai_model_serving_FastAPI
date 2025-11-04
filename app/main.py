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



@app.post("/predict/{model_name}",
          response_model=PredictionResponse,
          status_code=status.HTTP_200_OK)
def predict_progression(patient: PatientData, 
                        model_name : str, 
                        model: BaseEstimator = Depends(load_model)) -> PredictionResponse:
    """
    Predict diabetes progression score
    Warning: 
    - Do not change the parameter `model_name` name, because this param is 
      used as a param for the load_model function, and FastAPI can only 
      pass params to dependency function if the param's name matches
    """
    logger.info(f"prediction request")

    # We now have a 'model' object ready to use!
    if model is None: 
        logger.error(f"Model '{model_name}' not found.")
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    # I do not think this is needed because the PatientData class will
    # handle any problems with the input before we get to the numpy array
    # conversion that is happening inside convert_input()
    try:
        features = convert_input(patient)
    except Exception as e:
        logger.exception("Error in converting the input data")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Input data conversion failed")
    
    try:
        prediction = model.predict(features)[0]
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

