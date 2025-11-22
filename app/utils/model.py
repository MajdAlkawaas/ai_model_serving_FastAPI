import pickle
import numpy as np
from numpy.typing import NDArray
import os
from functools import lru_cache
from sklearn.base import BaseEstimator
from typing import Optional
from app.schemas.request_response import PatientData
from app.configs.logging import logger
from app.configs.config import get_settings
from fastapi import HTTPException, status




@lru_cache(maxsize=None)
def load_model(model_name: str) -> Optional[BaseEstimator]:
    """
    Load and cache a model by name.

    Args:
        model_name (str): the name of this argument should match with the
        argument name used when it is called through dependency injection
        so fastAPI can correctly resolve it.
    Returns:
        model (BaseEstimator): sk-learn model
    Notes:
    - This function is cached using functools.lru_cache to avoid reloading
      the same model file repeatedly. The cache key is the `model_name` string.
    - If the model is not found in MODEL_PATHS, returns None and logs a warning.
    
    """
    settings = get_settings()
    MODEL_PATHS = settings.MODEL_PATHS

    logger.info(f"loading model {model_name}")

    if model_name not in MODEL_PATHS:
        logger.warning(f"Model of name {model_name} does not exist")
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")


    model_path = MODEL_PATHS[model_name]
    if not os.path.exists(model_path):
        logger.error(f"Model file not found at {model_path}")
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")


    # Load the trained model
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Done loading model: {model.__class__.__name__}")

    return model

def convert_input(patient: PatientData) -> NDArray:
    """
    Converts input to numpy array
    Args:
        patient (PatientData): data schema object for the input data
    Returns:
        features (nd array): the input data converted to a numpy array
    
    """
    logger.info("Converting PatientData object to numpy array")
    try:
        features = np.array([[
            patient.age, patient.sex, patient.bmi, patient.bp,
            patient.s1, patient.s2, patient.s3, patient.s4,
            patient.s5, patient.s6
        ]])
    except Exception as e:
        logger.exception("Error in converting the input data")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Input data conversion failed")
    
    return features


def get_interpretation(score: float) -> str:
    """
    Provide human-readable interpretation of the predicted score
    Args:
        score (float): predicted score
    Returns:
        string
    """
    logger.info("Getting score interpretation")
    if score < 100:
        return "Below average progression"
    elif score < 150:
        return "Average progression"
    else:
        return "Above average progression"    