from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.api import deps
from app.crud import patient as crud_patient
from app.models.user import User
from app.models.patient import ChatHistory
from app.schemas.prediction import ChatMessage, ChatQuery
from app.services.rag import generate_clinical_answer

router = APIRouter()

@router.post("/chat/{patient_id}", response_model=ChatMessage)
def chat_with_assistant(
    patient_id: str,
    query: ChatQuery,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Interact with the Clinical Assistant RAG system.
    Retrieves evidence and synthesizes answers based on patient charts.
    """
    # Verify patient ownership
    patient = crud_patient.get_patient(db, patient_id=patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    # Generate RAG response
    answer = generate_clinical_answer(patient_id=patient_id, query=query.message)
    
    # Save messages to database chat histories
    user_msg = ChatHistory(patient_id=patient_id, sender="user", message=query.message)
    assistant_msg = ChatHistory(patient_id=patient_id, sender="assistant", message=answer)
    
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)
    
    return assistant_msg


@router.get("/history/{patient_id}", response_model=List[ChatMessage])
def get_chat_history(
    patient_id: str,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_active_user)
):
    """
    Retrieve clinical assistant chat history for the patient.
    """
    patient = crud_patient.get_patient(db, patient_id=patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    if patient.doctor_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    return db.query(ChatHistory).filter(ChatHistory.patient_id == patient_id).order_by(ChatHistory.created_at.asc()).all()
