import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any

class ClinicalDataLoader:
    """
    Standardized EHR Ingestion Adapter ensuring zero-rewrite upgrades to real clinical data.
    Decoupled interface capable of loading from synthetic generators or real database connections.
    """
    def __init__(self, data_source: str = "synthetic"):
        self.data_source = data_source

    def load_dataset(self, path_or_conn: str = None, num_samples: int = 1200, seed: int = 42) -> Tuple[pd.DataFrame, List[str]]:
        if self.data_source == "synthetic":
            return generate_synthetic_clinical_data(num_samples=num_samples, seed=seed)
        else:
            # PostgreSQL MIMIC-IV or eICU database extraction logic
            raise NotImplementedError("Real-world database connection adapter is not configured.")

def generate_synthetic_clinical_data(num_samples: int = 1000, seed: int = 42) -> Tuple[pd.DataFrame, List[str]]:
    """
    Generates synthetic multimodal medical records with high-fidelity biological correlations.
    Returns:
        df: pandas DataFrame containing structured clinical features and target labels.
        notes: list of matching unstructured clinical notes.
    """
    np.random.seed(seed)
    
    # 1. Tabular features based on age and BMI correlations
    age = np.random.randint(18, 85, size=num_samples)
    gender = np.random.choice([0, 1], p=[0.50, 0.50], size=num_samples) # 0: Female, 1: Male
    bmi = np.random.normal(27.0, 6.0, size=num_samples).clip(15.0, 52.0)
    
    # Blood pressure dependent on age and BMI
    systolic_bp = (110 + 0.35 * age + 0.55 * bmi + np.random.normal(0, 9, size=num_samples)).clip(90, 200)
    diastolic_bp = (70 + 0.18 * age + 0.32 * bmi + np.random.normal(0, 7, size=num_samples)).clip(55, 120)
    
    # Fasting glucose and HbA1c covariance
    glucose = np.random.normal(100, 20, size=num_samples)
    diabetic_indices = np.random.choice(num_samples, size=int(num_samples * 0.16), replace=False)
    glucose[diabetic_indices] = np.random.normal(175, 40, size=len(diabetic_indices))
    glucose = glucose.clip(60, 350)
    hba1c = (4.0 + 0.022 * glucose + np.random.normal(0, 0.35, size=num_samples)).clip(4.0, 14.0)
    
    # Creatinine representing renal function
    creatinine = np.random.normal(0.9, 0.2, size=num_samples)
    kidney_fail_indices = np.random.choice(num_samples, size=int(num_samples * 0.07), replace=False)
    creatinine[kidney_fail_indices] = np.random.normal(2.3, 0.8, size=len(kidney_fail_indices))
    creatinine = creatinine.clip(0.4, 6.0)
    
    cholesterol = np.random.normal(190, 42, size=num_samples).clip(100, 360)
    heart_rate = np.random.normal(72, 11, size=num_samples).clip(45, 140)
    
    # Multi-label probability mapping (sigmoidal equations representing clinical rules)
    p_diabetes = 1 / (1 + np.exp(-((glucose - 126) * 0.08 + (hba1c - 6.5) * 1.8 + (bmi - 30) * 0.06)))
    diabetes = (np.random.rand(num_samples) < p_diabetes).astype(int)
    
    p_hyper = 1 / (1 + np.exp(-((systolic_bp - 140) * 0.13 + (diastolic_bp - 90) * 0.19 + (bmi - 28) * 0.08)))
    hypertension = (np.random.rand(num_samples) < p_hyper).astype(int)
    
    p_heart = 1 / (1 + np.exp(-((cholesterol - 240) * 0.03 + (age - 60) * 0.06 + (systolic_bp - 130) * 0.04 - 3.5)))
    heart_disease = (np.random.rand(num_samples) < p_heart).astype(int)
    
    p_stroke = 1 / (1 + np.exp(-(hypertension * 1.8 + heart_disease * 1.2 + (age - 65) * 0.08 - 2.8)))
    stroke_risk = (np.random.rand(num_samples) < p_stroke).astype(int)
    
    p_kidney = 1 / (1 + np.exp(-((creatinine - 1.3) * 3.5 + diabetes * 1.1 + age * 0.03 - 2.2)))
    kidney_disease = (np.random.rand(num_samples) < p_kidney).astype(int)
    
    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "bmi": bmi,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "heart_rate": heart_rate,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "creatinine": creatinine,
        "hba1c": hba1c,
        "diabetes": diabetes,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "stroke_risk": stroke_risk,
        "kidney_disease": kidney_disease
    })
    
    # Generate reports mapping to physiological values
    notes = []
    for i in range(num_samples):
        parts = [f"Patient is a {age[i]}y.o. {'male' if gender[i] == 1 else 'female'} presenting with BMI={bmi[i]:.1f}."]
        parts.append(f"Recorded vital signs: BP={systolic_bp[i]:.0f}/{diastolic_bp[i]:.0f} mmHg, HR={heart_rate[i]:.0f} bpm.")
        
        findings = []
        if glucose[i] > 130 or hba1c[i] > 6.5:
            findings.append(f"Metabolic labs: Fasting Glucose is elevated at {glucose[i]:.1f} mg/dL and HbA1c is {hba1c[i]:.1f}%.")
            if diabetes[i] == 1:
                findings.append("The clinical picture is highly indicative of Type 2 Diabetes Mellitus.")
                if np.random.rand() > 0.5:
                    findings.append("Metformin 500mg daily has been initiated.")
        else:
            findings.append(f"Fasting glucose is normal at {glucose[i]:.1f} mg/dL.")
            
        if systolic_bp[i] > 140 or diastolic_bp[i] > 90:
            findings.append(f"Recorded blood pressure of {systolic_bp[i]:.0f}/{diastolic_bp[i]:.0f} indicates stage 2 hypertension.")
            if hypertension[i] == 1:
                findings.append("Diagnosed with essential hypertension. Prescribed Lisinopril 10mg daily.")
                
        if cholesterol[i] > 230:
            findings.append(f"Lipid profile reveals elevated total cholesterol levels of {cholesterol[i]:.1f} mg/dL.")
            if heart_disease[i] == 1:
                findings.append("Patient has a history of coronary artery disease or chest pain. Statin therapy (Atorvastatin) recommended.")
                
        if kidney_disease[i] == 1:
            findings.append(f"Renal metrics: Serum creatinine is elevated at {creatinine[i]:.2f} mg/dL, indicating reduced GFR.")
            findings.append("Chronic Kidney Disease (CKD) staging advised.")
            
        if stroke_risk[i] == 1:
            findings.append("Given vascular risk profile, patient displays an elevated probability of transient ischemic events or cardiovascular stroke.")
            
        if not findings:
            findings.append("Patient is clinically stable with no acute metabolic or cardiovascular findings.")
            
        parts.extend(findings)
        notes.append(" ".join(parts))
        
    return df, notes

if __name__ == "__main__":
    df, notes = generate_synthetic_clinical_data(5)
    print(df.head())
    print("-" * 50)
    print(notes[0])
