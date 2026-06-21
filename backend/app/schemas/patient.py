from datetime import date, datetime
from pydantic import BaseModel, Field
from typing import Optional

class PatientBase(BaseModel):
    first_name: str
    last_name: str
    date_of_birth: date
    gender: str = Field(..., description="gender of the patient: e.g. male, female, other")
    height: float = Field(..., gt=0, description="Height in centimeters")
    weight: float = Field(..., gt=0, description="Weight in kilograms")

class PatientCreate(PatientBase):
    pass

class PatientUpdate(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    date_of_birth: Optional[date] = None
    gender: Optional[str] = None
    height: Optional[float] = None
    weight: Optional[float] = None

class PatientResponse(PatientBase):
    id: str
    doctor_id: str
    created_at: datetime

    class Config:
        from_attributes = True
