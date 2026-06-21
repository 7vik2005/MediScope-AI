from datetime import datetime
from pydantic import BaseModel, Field
from typing import List, Optional

class ReportSummaryResponse(BaseModel):
    id: str
    report_id: str
    summary: str
    created_at: datetime

    class Config:
        from_attributes = True

class ReportEntityResponse(BaseModel):
    id: str
    report_id: str
    entity_text: str
    entity_type: str
    confidence: float
    start_char: int
    end_char: int

    class Config:
        from_attributes = True

class ReportBase(BaseModel):
    report_type: str = Field(..., description="blood, mri, ct, x-ray, doctor_notes")

class ReportCreate(ReportBase):
    patient_id: str

class ReportResponse(ReportBase):
    id: str
    patient_id: str
    file_path: str
    extracted_text: str
    uploaded_at: datetime
    original_filename: Optional[str] = None
    ocr_status: str = "success"
    summaries: List[ReportSummaryResponse] = []
    entities: List[ReportEntityResponse] = []

    class Config:
        from_attributes = True

