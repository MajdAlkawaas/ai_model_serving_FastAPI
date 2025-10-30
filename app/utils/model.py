import pickle
import numpy as np
import os
from functools import lru_cache
from app.schemas.request_response import PatientData

MODEL_PATHS = {"random_forest" : "app/models/diabetes_model_RF.pkl",
                            "regression"    : "app/models/diabetes_model_reg.pkl"}

lru_cache(maxsize=None)
def load_model(model_name: str):
    print(f"HERE01 {model_name}")
        
    if model_name not in MODEL_PATHS:
        print(f"HERE02 {model_name}")
        return None
    else:
        # Load the trained model
        with open(MODEL_PATHS[model_name], 'rb') as f:
            model=pickle.load(f)
        print(f"HERE03 {model.__class__.__name__}")

        return model

def convert_input(patient: PatientData):
    # Converts input to numpy array
    features = np.array([[
        patient.age, patient.sex, patient.bmi, patient.bp,
        patient.s1, patient.s2, patient.s3, patient.s4,
        patient.s5, patient.s6
    ]])
    return features


def get_interpretation(score: float):
    """Provide human-readable interpretation of the score"""
    if score < 100:
        return "Below average progression"
    elif score < 150:
        return "Average progression"
    else:
        return "Above average progression"    