import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "MediScope AI"
    API_V1_STR: str = "/api/v1"
    
    # Database Settings
    DATABASE_URL: str = "sqlite:///./mediscope.db"
    
    # Security
    JWT_SECRET_KEY: str = "yoursecretkeyherechangeinproduction123!"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ALGORITHM: str = "HS256"
    
    # Storage
    STORAGE_DIR: str = "./data/uploads"
    
    # Hugging Face models
    HF_NER_MODEL: str = "emilyalsentzer/Bio_ClinicalBERT"
    HF_SUMMARIZATION_MODEL: str = "MBZUAI/LaMini-Flan-T5-248M"
    
    # MLflow
    MLFLOW_TRACKING_URI: str = "./mlruns"
    MLFLOW_EXPERIMENT_NAME: str = "MediScope_AI_Classifiers"
    
    # Environment
    ENV: str = "development"
    
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

# Ensure directories exist
Path(settings.STORAGE_DIR).mkdir(parents=True, exist_ok=True)
