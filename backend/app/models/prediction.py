import uuid
from datetime import datetime
from sqlalchemy import String, DateTime, ForeignKey, Float, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base

def generate_uuid() -> str:
    return str(uuid.uuid4())

class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    report_id: Mapped[str] = mapped_column(String(36), ForeignKey("reports.id", ondelete="CASCADE"), nullable=False)
    predicted_diseases: Mapped[dict] = mapped_column(JSON, nullable=False)  # e.g., {"diabetes": 0.85, "hypertension": 0.12}
    overall_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(50), nullable=False)  # "low", "medium", "high"
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    report: Mapped["Report"] = relationship("Report", back_populates="predictions")
    explanation: Mapped["Explanation"] = relationship("Explanation", back_populates="prediction", uselist=False, cascade="all, delete-orphan")


class Explanation(Base):
    __tablename__ = "explanations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    prediction_id: Mapped[str] = mapped_column(String(36), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False)
    shap_values: Mapped[dict] = mapped_column(JSON, nullable=False)
    lime_explanation: Mapped[dict] = mapped_column(JSON, nullable=False)
    feature_importances: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    prediction: Mapped["Prediction"] = relationship("Prediction", back_populates="explanation")
