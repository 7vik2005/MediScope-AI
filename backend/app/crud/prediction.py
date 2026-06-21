from typing import Optional
from sqlalchemy.orm import Session
from app.models.prediction import Prediction, Explanation

def get_prediction(db: Session, prediction_id: str) -> Optional[Prediction]:
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()

def get_prediction_by_report(db: Session, report_id: str) -> Optional[Prediction]:
    return db.query(Prediction).filter(Prediction.report_id == report_id).first()

def create_prediction(
    db: Session, report_id: str, predicted_diseases: dict, overall_risk_score: float, risk_category: str
) -> Prediction:
    db_obj = Prediction(
        report_id=report_id,
        predicted_diseases=predicted_diseases,
        overall_risk_score=overall_risk_score,
        risk_category=risk_category
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def create_explanation(
    db: Session, prediction_id: str, shap_values: dict, lime_explanation: dict, feature_importances: dict
) -> Explanation:
    db_obj = Explanation(
        prediction_id=prediction_id,
        shap_values=shap_values,
        lime_explanation=lime_explanation,
        feature_importances=feature_importances
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj
