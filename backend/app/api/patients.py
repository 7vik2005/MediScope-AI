from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.api import deps
from app.crud import patient as crud_patient
from app.models.user import User
from app.schemas.patient import PatientCreate, PatientResponse, PatientUpdate

router = APIRouter()

@router.post("/", response_model=PatientResponse)
def create_patient(
    *,
    db: Session = Depends(deps.get_db),
    patient_in: PatientCreate,
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Create a new patient. The patient is automatically linked to the logged-in doctor.
    """
    return crud_patient.create_patient(db=db, obj_in=patient_in, doctor_id=current_user.id)


@router.get("/", response_model=List[PatientResponse])
def read_patients(
    db: Session = Depends(deps.get_db),
    skip: int = 0,
    limit: int = 100,
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve all patients associated with the current logged-in doctor.
    """
    return crud_patient.get_patients_by_doctor(db=db, doctor_id=current_user.id, skip=skip, limit=limit)


@router.get("/{patient_id}", response_model=PatientResponse)
def read_patient(
    patient_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve details of a specific patient. Access is validated.
    """
    patient = crud_patient.get_patient(db=db, patient_id=patient_id)
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found",
        )
    if patient.doctor_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this patient record",
        )
    return patient


@router.put("/{patient_id}", response_model=PatientResponse)
def update_patient(
    patient_id: str,
    *,
    db: Session = Depends(deps.get_db),
    patient_in: PatientUpdate,
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Update patient details. Access is validated.
    """
    patient = crud_patient.get_patient(db=db, patient_id=patient_id)
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found",
        )
    if patient.doctor_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to modify this patient record",
        )
    return crud_patient.update_patient(db=db, db_obj=patient, obj_in=patient_in)


@router.delete("/{patient_id}", response_model=PatientResponse)
def delete_patient(
    patient_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Delete a patient record. Access is validated.
    """
    patient = crud_patient.get_patient(db=db, patient_id=patient_id)
    if not patient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Patient not found",
        )
    if patient.doctor_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to delete this patient record",
        )
    return crud_patient.delete_patient(db=db, patient_id=patient_id)
