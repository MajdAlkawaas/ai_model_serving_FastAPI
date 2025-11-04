from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path

class Settings(BaseSettings):
    # Project Metadata
    PROJECT_NAME: str = "FastAPI ML App"
    VERSION: str = "1.0.0"

    # Paths
    BASE_DIR: Path  = Path(__file__).resolve().parent.parent
    MODEL_DIR: Path = BASE_DIR / "models"
    LOGS_DIR: Path  = BASE_DIR / "logs"


    # ML model configs
    MODEL_PATHS :dict= {
    "random_forest": str(MODEL_DIR / "diabetes_model_RF.pkl"),
    "regression":str(MODEL_DIR / "diabetes_model_reg.pkl"),
    }

    # class Config:
    #     env_file = ".env"  # load from .env file
    #     env_file_encoding = "utf-8"

@lru_cache()
def get_settings() -> Settings:
    return Settings()