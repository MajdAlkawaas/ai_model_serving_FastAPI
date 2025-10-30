import pickle
import numpy as np
import os

from app.schemas.request_response import PatientData

# Question: is it correct to have such a global var in this file utils/model.py
model_cache = {}


def load_model(model_name: str):
    print(f"HERE01 {model_name}")

    model_names_paths_dict = {"random_forest" : "diabetes_model_RF.pkl",
                            "regression"    : "diabetes_model_reg.pkl"}
    
    if model_name in model_cache:
        print(f"HERE02 {model_name}")

        return model_cache[model_name]
    else:
        # Load the trained model
        model_path = os.path.join("app","models", model_names_paths_dict[model_name])
        with open(model_path, 'rb') as f:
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