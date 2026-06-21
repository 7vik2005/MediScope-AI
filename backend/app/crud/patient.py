from typing import List, Optional
from sqlalchemy.orm import Session
from app.models.patient import Patient
from app.schemas.patient import PatientCreate, PatientUpdate

def get_patient(db: Session, patient_id: str) -> Optional[Patient]:
    return db.query(Patient).filter(Patient.id == patient_id).first()

def get_patients_by_doctor(db: Session, doctor_id: str, skip: int = 0, limit: int = 100) -> List[Patient]:
    return db.query(Patient).filter(Patient.doctor_id == doctor_id).offset(skip).limit(limit).all()

def create_patient(db: Session, obj_in: PatientCreate, doctor_id: str) -> Patient:
    db_obj = Patient(
        doctor_id=doctor_id,
        first_name=obj_in.first_name,
        last_name=obj_in.last_name,
        date_of_birth=obj_in.date_of_birth,
        gender=obj_in.gender,
        height=obj_in.height,
        weight=obj_in.weight
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def update_patient(db: Session, db_obj: Patient, obj_in: PatientUpdate) -> Patient:
    update_data = obj_in.dict(exclude_unset=True)
    for field in update_data:
        setattr(db_obj, field, update_data[field])
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def delete_patient(db: Session, patient_id: str) -> Optional[Patient]:
    db_obj = db.query(Patient).filter(Patient.id == patient_id).first()
    if db_obj:
        db.delete(db_obj)
        db.commit()
    return db_obj
