from typing import List, Optional
from sqlalchemy.orm import Session
from app.models.report import Report, ReportSummary, ReportEntity
from app.schemas.report import ReportCreate

def get_report(db: Session, report_id: str) -> Optional[Report]:
    return db.query(Report).filter(Report.id == report_id).first()

def get_reports_by_patient(db: Session, patient_id: str) -> List[Report]:
    return db.query(Report).filter(Report.patient_id == patient_id).all()

def create_report(
    db: Session, 
    obj_in: ReportCreate, 
    file_path: str, 
    extracted_text: str, 
    original_filename: Optional[str] = None, 
    ocr_status: str = "success"
) -> Report:
    db_obj = Report(
        patient_id=obj_in.patient_id,
        report_type=obj_in.report_type,
        file_path=file_path,
        extracted_text=extracted_text,
        original_filename=original_filename,
        ocr_status=ocr_status
    )

    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def delete_report(db: Session, report_id: str) -> Optional[Report]:
    db_obj = db.query(Report).filter(Report.id == report_id).first()
    if db_obj:
        db.delete(db_obj)
        db.commit()
    return db_obj

# Summaries & Entities CRUD operations
def create_report_summary(db: Session, report_id: str, summary_text: str) -> ReportSummary:
    db_obj = ReportSummary(report_id=report_id, summary=summary_text)
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj

def create_report_entity(
    db: Session, report_id: str, entity_text: str, entity_type: str, confidence: float, start_char: int, end_char: int
) -> ReportEntity:
    db_obj = ReportEntity(
        report_id=report_id,
        entity_text=entity_text,
        entity_type=entity_type,
        confidence=confidence,
        start_char=start_char,
        end_char=end_char
    )
    db.add(db_obj)
    db.commit()
    db.refresh(db_obj)
    return db_obj
