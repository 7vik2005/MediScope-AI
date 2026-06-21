from datetime import datetime
from pydantic import BaseModel
from typing import Dict, Optional

class ExplanationResponse(BaseModel):
    id: str
    prediction_id: str
    shap_values: Dict[str, Dict[str, float]]
    lime_explanation: Dict[str, Dict[str, float]]
    feature_importances: Dict[str, float]
    created_at: datetime

    class Config:
        from_attributes = True

class PredictionResponse(BaseModel):
    id: str
    report_id: str
    predicted_diseases: Dict[str, float]  # e.g., {"diabetes": 0.85, "hypertension": 0.12}
    overall_risk_score: float
    risk_category: str
    created_at: datetime
    explanation: Optional[ExplanationResponse] = None

    class Config:
        from_attributes = True

class ChatMessage(BaseModel):
    sender: str  # "user" or "assistant"
    message: str
    created_at: datetime

    class Config:
        from_attributes = True

class ChatQuery(BaseModel):
    message: str
