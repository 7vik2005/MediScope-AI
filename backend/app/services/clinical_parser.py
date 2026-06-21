import re
import logging
from datetime import date
from typing import Dict, Optional, Tuple

logger = logging.getLogger("mediscope_ai.services.clinical_parser")

# Validation / Normalization ranges
RANGES = {
    "hba1c": (3.0, 20.0),
    "glucose": (40.0, 800.0),
    "bp_sys": (70.0, 300.0),
    "bp_dia": (40.0, 200.0),
    "cholesterol": (80.0, 500.0),
    "creatinine": (0.2, 15.0),
    "heart_rate": (30.0, 250.0),
}

# Medically reasonable defaults
DEFAULTS = {
    "bp_sys": 120.0,
    "bp_dia": 80.0,
    "glucose": 100.0,
    "hba1c": 5.5,
    "cholesterol": 190.0,
    "creatinine": 0.9,
    "heart_rate": 72.0,
}

def parse_bp(text: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Extracts blood pressure (systolic and diastolic) from text.
    Allows for arbitrary non-digit transitions like ' is ', ': ', ' measured at '.
    """
    bp_pattern = re.compile(
        r'\b(?:bp|blood\s+pressure)\b[^\d]{0,15}?(\d{2,3})\s*/\s*(\d{2,3})', 
        re.IGNORECASE
    )
    for match in bp_pattern.finditer(text):
        try:
            sys_val = float(match.group(1))
            dia_val = float(match.group(2))
            
            # Check validation ranges
            sys_min, sys_max = RANGES["bp_sys"]
            dia_min, dia_max = RANGES["bp_dia"]
            if sys_min <= sys_val <= sys_max and dia_min <= dia_val <= dia_max:
                return sys_val, dia_val
            else:
                logger.warning(f"Discarded bp {sys_val}/{dia_val} as out of bounds.")
        except (ValueError, IndexError) as e:
            logger.error(f"Error parsing BP: {e}")
            continue
    return None, None

def parse_metric(text: str, pattern: re.Pattern, range_key: str) -> Optional[float]:
    """
    Extracts a floating point metric from text using a compiled regex pattern.
    Checks all matches and returns the first valid one within realistic bounds.
    """
    min_val, max_val = RANGES[range_key]
    for match in pattern.finditer(text):
        try:
            val = float(match.group(1))
            if min_val <= val <= max_val:
                return val
            else:
                logger.warning(f"Discarded {range_key} value {val} as out of bounds ({min_val}-{max_val}).")
        except (ValueError, IndexError) as e:
            logger.error(f"Error parsing metric {range_key}: {e}")
            continue
    return None

def get_clinical_features(
    text: str,
    date_of_birth: date,
    gender: str,
    height_cm: float,
    weight_kg: float
) -> Dict[str, float]:
    """
    Parses and builds a normalized dictionary of all 10 tabular clinical features:
    [age, gender, bmi, bp_sys, bp_dia, heart_rate, cholesterol, glucose, creatinine, hba1c]
    """
    # 1. Calculate age
    today = date.today()
    age = today.year - date_of_birth.year - ((today.month, today.day) < (date_of_birth.month, date_of_birth.day))
    
    # 2. Map gender
    gender_lower = gender.lower()
    if gender_lower == "male":
        gender_val = 1.0
    elif gender_lower == "female":
        gender_val = 0.0
    else:
        gender_val = 2.0  # other/unspecified
        
    # 3. Calculate BMI
    if height_cm > 0:
        bmi = weight_kg / ((height_cm / 100.0) ** 2)
    else:
        bmi = 25.0  # fallback baseline
        
    # 4. Extract numerical values using regular expressions
    sys_bp, dia_bp = parse_bp(text)
    
    glucose_pattern = re.compile(
        r'\b(?:fasting\s+|blood\s+)?glucose\b[^\d]{0,15}?(\d{2,3}(?:\.\d+)?)', 
        re.IGNORECASE
    )
    glucose = parse_metric(text, glucose_pattern, "glucose")
    
    hba1c_pattern = re.compile(
        r'\bhba1c\b[^\d]{0,15}?(\d{1,2}(?:\.\d+)?)\s*%?', 
        re.IGNORECASE
    )
    hba1c = parse_metric(text, hba1c_pattern, "hba1c")
    
    cholesterol_pattern = re.compile(
        r'\b(?:total\s+)?cholesterol\b[^\d]{0,15}?(\d{2,3}(?:\.\d+)?)', 
        re.IGNORECASE
    )
    cholesterol = parse_metric(text, cholesterol_pattern, "cholesterol")
    
    creatinine_pattern = re.compile(
        r'\b(?:serum\s+)?creatinine\b[^\d]{0,15}?(\d{1,2}(?:\.\d+)?)(?:\s*mg/dl)?', 
        re.IGNORECASE
    )
    creatinine = parse_metric(text, creatinine_pattern, "creatinine")
    
    heart_rate_pattern = re.compile(
        r'\b(?:heart\s+rate|hr|pulse)\b[^\d]{0,15}?(\d{2,3}(?:\.\d+)?)', 
        re.IGNORECASE
    )
    heart_rate = parse_metric(text, heart_rate_pattern, "heart_rate")
    
    # 5. Apply defaults if missing or discarded
    features = {
        "age": float(age),
        "gender": float(gender_val),
        "bmi": float(bmi),
        "bp_sys": sys_bp if sys_bp is not None else DEFAULTS["bp_sys"],
        "bp_dia": dia_bp if dia_bp is not None else DEFAULTS["bp_dia"],
        "heart_rate": heart_rate if heart_rate is not None else DEFAULTS["heart_rate"],
        "cholesterol": cholesterol if cholesterol is not None else DEFAULTS["cholesterol"],
        "glucose": glucose if glucose is not None else DEFAULTS["glucose"],
        "creatinine": creatinine if creatinine is not None else DEFAULTS["creatinine"],
        "hba1c": hba1c if hba1c is not None else DEFAULTS["hba1c"]
    }
    
    logger.info(f"Parsed clinical features: {features}")
    return features

def augment_clinical_text(text: str) -> str:
    """
    Augments report text with explicit clinical signal stubs when strong indicators are present.
    Ensures that sentence transformer embeddings match respective disease vector directions.
    """
    augmented = text
    text_lower = text.lower()
    
    # Stroke indicators
    stroke_keywords = ["infarct", "ischemic", "mca territory", "cerebral edema", "lacunar infarct"]
    if any(kw in text_lower for kw in stroke_keywords):
        augmented += " [VASCULAR SIGNAL: High risk of acute cerebrovascular ischemia/infarct.]"
        
    # Hypertension indicators
    hypertension_keywords = ["hypertensive", "elevated blood pressure", "chronic hypertension"]
    if any(kw in text_lower for kw in hypertension_keywords):
        augmented += " [CARDIOVASCULAR SIGNAL: Chronic essential hypertension / elevated blood pressure.]"
        
    # Diabetes indicators
    diabetes_keywords = ["diabetes mellitus", "diabetic", "insulin dependent", "hyperglycemia"]
    if any(kw in text_lower for kw in diabetes_keywords):
        augmented += " [METABOLIC SIGNAL: Type 2 Diabetes Mellitus / active hyperglycemia.]"
        
    # Kidney disease indicators
    kidney_keywords = ["renal failure", "chronic kidney disease", "elevated creatinine", "nephropathy"]
    if any(kw in text_lower for kw in kidney_keywords):
        augmented += " [RENAL SIGNAL: Nephropathy / chronic renal insufficiency / elevated creatinine.]"
        
    # Heart disease indicators
    heart_keywords = ["coronary artery disease", "cardiomegaly", "myocardial infarction", "angina"]
    if any(kw in text_lower for kw in heart_keywords):
        augmented += " [CARDIAC SIGNAL: Coronary artery disease / cardiomegaly / myocardial ischemia.]"
        
    return augmented
