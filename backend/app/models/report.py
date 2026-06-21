import uuid
from datetime import datetime
from sqlalchemy import String, DateTime, ForeignKey, Text, Float, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import List, Optional
from app.core.database import Base

def generate_uuid() -> str:
    return str(uuid.uuid4())

class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    patient_id: Mapped[str] = mapped_column(String(36), ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    report_type: Mapped[str] = mapped_column(String(50), nullable=False)  # "blood", "mri", "ct", "x-ray", "doctor_notes"
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    original_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    ocr_status: Mapped[str] = mapped_column(String(50), default="success")


    # Relationships
    patient: Mapped["Patient"] = relationship("Patient", back_populates="reports")
    summaries: Mapped[List["ReportSummary"]] = relationship("ReportSummary", back_populates="report", cascade="all, delete-orphan")
    entities: Mapped[List["ReportEntity"]] = relationship("ReportEntity", back_populates="report", cascade="all, delete-orphan")
    predictions: Mapped[List["Prediction"]] = relationship("Prediction", back_populates="report", cascade="all, delete-orphan")


class ReportSummary(Base):
    __tablename__ = "report_summaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    report_id: Mapped[str] = mapped_column(String(36), ForeignKey("reports.id", ondelete="CASCADE"), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    report: Mapped["Report"] = relationship("Report", back_populates="summaries")


class ReportEntity(Base):
    __tablename__ = "report_entities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    report_id: Mapped[str] = mapped_column(String(36), ForeignKey("reports.id", ondelete="CASCADE"), nullable=False)
    entity_text: Mapped[str] = mapped_column(String(255), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)  # "Disease", "Symptom", "Medication", "LabValue", "Procedure"
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    start_char: Mapped[int] = mapped_column(Integer, default=0)
    end_char: Mapped[int] = mapped_column(Integer, default=0)

    # Relationships
    report: Mapped["Report"] = relationship("Report", back_populates="entities")
