import pytest
from datetime import date
from app.services.clinical_parser import get_clinical_features, augment_clinical_text, parse_bp, parse_metric, RANGES, DEFAULTS

def test_parse_bp():
    # Valid BP formats
    text1 = "Patient's BP is 135/85 mmHg today."
    sys, dia = parse_bp(text1)
    assert sys == 135.0
    assert dia == 85.0

    text2 = "Recorded vital signs: blood pressure: 168/102"
    sys, dia = parse_bp(text2)
    assert sys == 168.0
    assert dia == 102.0

    # Invalid out of bounds BP
    text3 = "Vitals check: BP 350/220"
    sys, dia = parse_bp(text3)
    assert sys is None
    assert dia is None

def test_get_clinical_features():
    dob = date(1980, 5, 15)
    text = "Metabolic labs: Fasting Glucose is 192 mg/dL. HbA1c is 8.7%. Total Cholesterol is 258 mg/dL. Creatinine: 2.1. Pulse: 88 bpm. BP is 168/102."
    
    features = get_clinical_features(
        text=text,
        date_of_birth=dob,
        gender="male",
        height_cm=180.0,
        weight_kg=85.0
    )
    
    # Verify exact parsed values
    assert features["glucose"] == 192.0
    assert features["hba1c"] == 8.7
    assert features["cholesterol"] == 258.0
    assert features["creatinine"] == 2.1
    assert features["heart_rate"] == 88.0
    assert features["bp_sys"] == 168.0
    assert features["bp_dia"] == 102.0
    
    # Verify demographics calculation
    assert features["gender"] == 1.0
    assert features["bmi"] == 85.0 / ((180.0 / 100.0) ** 2)

def test_clinical_features_out_of_bounds_fallbacks():
    dob = date(1980, 5, 15)
    # Text contains physiological outliers that should be discarded
    text = "Glucose is 900. HbA1c: 2.1. Creatinine: 22.0. Cholesterol: 50. BP: 400/25."
    
    features = get_clinical_features(
        text=text,
        date_of_birth=dob,
        gender="female",
        height_cm=165.0,
        weight_kg=60.0
    )
    
    # Values should fallback to defaults
    assert features["glucose"] == DEFAULTS["glucose"]
    assert features["hba1c"] == DEFAULTS["hba1c"]
    assert features["creatinine"] == DEFAULTS["creatinine"]
    assert features["cholesterol"] == DEFAULTS["cholesterol"]
    assert features["bp_sys"] == DEFAULTS["bp_sys"]
    assert features["bp_dia"] == DEFAULTS["bp_dia"]
    assert features["gender"] == 0.0

def test_augment_clinical_text():
    text_stroke = "Patient presented with a history of MCA infarct and cerebral edema."
    augmented = augment_clinical_text(text_stroke)
    assert "[VASCULAR SIGNAL" in augmented
    
    text_normal = "Vitals are normal. Patient feels fine."
    augmented_normal = augment_clinical_text(text_normal)
    assert augmented_normal == text_normal
