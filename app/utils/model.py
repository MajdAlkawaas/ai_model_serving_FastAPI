import pickle
import numpy as np
import os
from functools import lru_cache
from sklearn.base import BaseEstimator
from typing import Optional
from app.schemas.request_response import PatientData
from app.configs.logging import logger
from app.configs.config import get_settings



@lru_cache(maxsize=None)
def load_model(model_name: str) -> Optional[BaseEstimator]:
    """Load and cache a model by name.

    Notes:
    - This function is cached using functools.lru_cache to avoid reloading
      the same model file repeatedly. The cache key is the `model_name` string.
    - If the model is not found in MODEL_PATHS, returns None and logs a warning.
    Warning: 
    - Do not change the parameter `model_name` name, because this function is 
      used as a dependency in main.py in predict_progression(), and FastAPI 
      can only pass params to dependency function if the param's name matches
    """
    settings = get_settings()
    MODEL_PATHS = settings.MODEL_PATHS

    logger.info(f"loading model {model_name}")

    if model_name not in MODEL_PATHS:
        logger.warning(f"Model of name {model_name} does not exist")
        return None

    model_path = MODEL_PATHS[model_name]
    if not os.path.exists(model_path):
        logger.error(f"Model file not found at {model_path}")
        return None

    # Load the trained model
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Done loading model: {model.__class__.__name__}")

    return model

def convert_input(patient: PatientData):
    """Converts input to numpy array"""
    logger.info("Converting PatientData object to numpy array")
    features = np.array([[
        patient.age, patient.sex, patient.bmi, patient.bp,
        patient.s1, patient.s2, patient.s3, patient.s4,
        patient.s5, patient.s6
    ]])
    return features


def get_interpretation(score: float):
    """Provide human-readable interpretation of the score"""
    logger.info("Getting score interpretation")
    if score < 100:
        return "Below average progression"
    elif score < 150:
        return "Average progression"
    else:
        return "Above average progression"    