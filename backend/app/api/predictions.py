from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.api import deps
from app.crud import prediction as crud_prediction
from app.crud import report as crud_report
from app.crud import patient as crud_patient
from app.models.user import User
from app.schemas.prediction import PredictionResponse

router = APIRouter()

@router.get("/report/{report_id}", response_model=PredictionResponse)
def get_report_prediction(
    report_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve disease prediction and explainability details (SHAP/LIME) for a report.
    """
    # Verify report & patient ownership
    report = crud_report.get_report(db, report_id=report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
        
    patient = crud_patient.get_patient(db, patient_id=report.patient_id)
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    prediction = crud_prediction.get_prediction_by_report(db, report_id=report_id)
    if not prediction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Predictions not found. The report may still be processing in the background."
        )
        
    return prediction
