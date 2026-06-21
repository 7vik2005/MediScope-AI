import logging
import os
import shutil
from pathlib import Path
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks, status
from sqlalchemy.orm import Session
import numpy as np

# Import CRUD & models
from app.api import deps
from app.crud import report as crud_report
from app.crud import patient as crud_patient
from app.crud.prediction import create_prediction, create_explanation
from app.crud.report import create_report_summary, create_report_entity
from app.models.user import User
from app.schemas.report import ReportResponse, ReportCreate

# Import services
from app.services.ocr import extract_text_from_file
from app.services.nlp import generate_summary, extract_entities
from app.services.predictor import predict_diseases
from app.services.explainability import generate_shap_lime_explanations
from app.services.rag import index_report_text

logger = logging.getLogger("mediscope_ai.api.reports")
router = APIRouter()

def analyze_report_background(db_session_factory, report_id: str, patient_id: str, extracted_text: str):
    """
    Background worker that runs OCR text through the clinical NLP pipelines, disease predictor, 
    explainer, and indexes into the RAG vector store.
    """
    logger.info(f"Background analysis started for report {report_id}...")
    
    # Open new DB session to prevent threading issues
    db = db_session_factory()
    try:
        # 1. Summarization
        summary_text = generate_summary(extracted_text)
        create_report_summary(db, report_id=report_id, summary_text=summary_text)
        
        # 2. Named Entity Recognition
        entities = extract_entities(extracted_text)
        for ent in entities:
            create_report_entity(
                db,
                report_id=report_id,
                entity_text=ent["entity_text"],
                entity_type=ent["entity_type"],
                confidence=ent["confidence"],
                start_char=ent["start_char"],
                end_char=ent["end_char"]
            )
            
        # 3. Index into RAG Vector Store
        index_report_text(patient_id=patient_id, report_id=report_id, text=extracted_text)
        
        # 4. Disease Predictions
        patient = crud_patient.get_patient(db, patient_id=patient_id)
        report = crud_report.get_report(db, report_id=report_id)
        
        if patient and report:
            disease_probabilities = predict_diseases(patient, report)
            
            # Compute overall risk score using weighted risk aggregation (blended max-mean)
            probs = list(disease_probabilities.values())
            max_prob = float(np.max(probs))
            mean_prob = float(np.mean(probs))
            overall_risk = 0.7 * max_prob + 0.3 * mean_prob
            
            risk_category = "low"
            if overall_risk > 0.6:
                risk_category = "high"
            elif overall_risk > 0.3:
                risk_category = "medium"
                
            prediction = create_prediction(
                db,
                report_id=report_id,
                predicted_diseases=disease_probabilities,
                overall_risk_score=overall_risk,
                risk_category=risk_category
            )
            
            # 5. Explanations (SHAP & LIME surrogates)
            from app.services.clinical_parser import get_clinical_features
            tabular_features = get_clinical_features(
                extracted_text,
                patient.date_of_birth,
                patient.gender,
                patient.height,
                patient.weight
            )
            
            explanations = generate_shap_lime_explanations(tabular_features, disease_probabilities)
            create_explanation(
                db,
                prediction_id=prediction.id,
                shap_values=explanations["shap_values"],
                lime_explanation=explanations["lime_explanation"],
                feature_importances=explanations["feature_importances"]
            )
            
        logger.info(f"Background analysis completed successfully for report {report_id}.")
    except Exception as e:
        logger.error(f"Error in background report analysis: {e}")
    finally:
        db.close()


@router.post("/upload", response_model=ReportResponse)
def upload_report(
    background_tasks: BackgroundTasks,
    patient_id: str = Form(...),
    report_type: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Upload a medical report file (PDF, TXT, or Image).
    Extracts text and schedules clinical AI analysis in the background.
    """
    # Verify patient access
    patient = crud_patient.get_patient(db, patient_id=patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied to this patient record")
        
    # Enforce file upload size limit (5MB)
    MAX_FILE_SIZE = 5 * 1024 * 1024
    try:
        file_contents = file.file.read(MAX_FILE_SIZE + 1)
        if len(file_contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="File size exceeds maximum limit of 5MB."
            )
        file.file.seek(0)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read file for validation: {e}"
        )
        
    # Enforce secure file signature validation
    header = file_contents[:8]
    ext = Path(file.filename).suffix.lower()
    is_valid = False
    if ext == ".pdf" and header.startswith(b"%PDF"):
        is_valid = True
    elif ext in (".png",) and header.startswith(b"\x89PNG\r\n\x1a\n"):
        is_valid = True
    elif ext in (".jpg", ".jpeg") and header.startswith(b"\xff\xd8\xff"):
        is_valid = True
    elif ext == ".txt":
        try:
            file_contents[:1024].decode("utf-8")
            is_valid = True
        except UnicodeDecodeError:
            is_valid = False
            
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file signature. Only authentic PDF, TXT, PNG, and JPEG files are allowed."
        )

    # Save file to uploads directory
    uploads_dir = Path("data/uploads")
    uploads_dir.mkdir(parents=True, exist_ok=True)
    
    import uuid
    import re
    # Extract only the base name to prevent directory traversal
    base_filename = Path(file.filename).name
    # Keep only alphanumeric, dot, underscore, hyphen
    sanitized_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', base_filename)
    safe_filename = f"{uuid.uuid4().hex[:8]}_{sanitized_name}"
    file_path = str(uploads_dir / safe_filename)
    
    try:
        with open(file_path, "wb") as buffer:
            buffer.write(file_contents[:len(file_contents) if len(file_contents) <= MAX_FILE_SIZE else MAX_FILE_SIZE])
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to write file: {e}"
        )
        
    # Extract plain text from report file
    ocr_status = "success"
    try:
        extracted_text = extract_text_from_file(file_path)
        if not extracted_text.strip():
            raise ValueError("No text extracted from document.")
    except Exception as e:
        logger.error(f"OCR processing failed for {safe_filename}: {e}")
        ocr_status = "failed"
        extracted_text = "OCR extraction failed."
        
    # Create Report DB row
    report_in = ReportCreate(patient_id=patient_id, report_type=report_type)
    report = crud_report.create_report(
        db, 
        obj_in=report_in, 
        file_path=file_path, 
        extracted_text=extracted_text,
        original_filename=base_filename,
        ocr_status=ocr_status
    )

    
    # Schedule NLP and predictions in background to ensure fast response times
    # We pass the session maker session registry to open a thread-safe transaction inside the background worker
    if ocr_status == "success":
        from app.core.database import SessionLocal
        background_tasks.add_task(
            analyze_report_background,
            SessionLocal,
            report.id,
            patient_id,
            extracted_text
        )
    else:
        logger.info(f"Skipping background analysis for report {report.id} due to OCR failure.")
    
    return report



@router.get("/patient/{patient_id}", response_model=List[ReportResponse])
def get_patient_reports(
    patient_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve all clinical reports associated with a patient.
    """
    patient = crud_patient.get_patient(db, patient_id=patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    return crud_report.get_reports_by_patient(db, patient_id=patient_id)


@router.get("/{report_id}", response_model=ReportResponse)
def get_report_details(
    report_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve full details (extracted text, summaries, entities) of a specific report.
    """
    report = crud_report.get_report(db, report_id=report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
        
    patient = crud_patient.get_patient(db, patient_id=report.patient_id)
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    return report
