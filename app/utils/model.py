import pickle
import numpy as np
import os
from functools import lru_cache
from app.schemas.request_response import PatientData
from app.configs.logging import logger

MODEL_PATHS = {
    "random_forest": "app/models/diabetes_model_RF.pkl",
    "regression": "app/models/diabetes_model_reg.pkl",
}


@lru_cache(maxsize=None)
def load_model(model_name: str):
    """Load and cache a model by name.

    Notes:
    - This function is cached using functools.lru_cache to avoid reloading the
      same model file repeatedly. The cache key is the `model_name` string.
    - If the model is not found in MODEL_PATHS, returns None and logs a warning.
    """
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