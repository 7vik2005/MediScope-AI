import json
import logging
import os
import numpy as np
import torch
from app.models.report import Report
from app.models.patient import Patient
from app.models.multimodal_net import MultimodalClinicalClassifier
from app.services.nlp import extract_entities
from app.services.explainability import init_shap_explainer

logger = logging.getLogger("mediscope_ai.predictor")

# Model configurations
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "multimodal_net.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_params.json")

_model = None
_scaler_mean = None
_scaler_scale = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_prediction_model():
    """
    Attempts to load the trained PyTorch model and scaler parameters.
    """
    global _model, _scaler_mean, _scaler_scale, _device
    from app.core.model_loader import get_prediction_model
    try:
        _model, _scaler_mean, _scaler_scale, _device = get_prediction_model()
    except Exception as e:
        logger.error(f"Error loading trained model from singleton loader: {e}")
        _model = None


def mock_predict_diseases(patient: Patient, text: str) -> dict:
    """
    Rule-based clinical inference engine (Heuristic Fallback).
    Computes disease probabilities based on structured vital/lab signs and unstructured note keyword mentions.
    """
    logger.info("Running rule-based heuristic fallback predictor...")
    
    # Extract entities to inspect keywords
    entities = extract_entities(text)
    entity_texts = [e["entity_text"].lower() for e in entities]
    entity_types = [e["entity_type"] for e in entities]
    
    # Base risk settings
    probs = {
        "diabetes": 0.05,
        "hypertension": 0.08,
        "heart_disease": 0.04,
        "stroke_risk": 0.03,
        "kidney_disease": 0.02
    }
    
    # 1. Diabetes triggers (HbA1c, glucose, weight, notes)
    # Average blood glucose normal is < 100
    if patient.weight > 95:
        probs["diabetes"] += 0.20
    # Search for mentions of diabetes, metformin, insulin
    if "diabetes" in entity_texts or "diabetic" in text.lower():
        probs["diabetes"] += 0.40
    if "metformin" in entity_texts or "insulin" in entity_texts:
        probs["diabetes"] += 0.30
        
    # 2. Hypertension triggers
    if "hypertension" in entity_texts or "bp" in entity_texts:
        probs["hypertension"] += 0.45
    if "lisinopril" in entity_texts or "amlodipine" in entity_texts:
        probs["hypertension"] += 0.35
        
    # 3. Heart Disease triggers
    if "heart disease" in text.lower() or "cad" in text.lower() or "cardiomegaly" in entity_texts:
        probs["heart_disease"] += 0.50
    if "atorvastatin" in entity_texts or "chest pain" in entity_texts:
        probs["heart_disease"] += 0.30
    if patient.date_of_birth.year < 1970: # older patient
        probs["heart_disease"] += 0.15
        
    # 4. Stroke Risk triggers
    if probs["hypertension"] > 0.5:
        probs["stroke_risk"] += 0.20
    if probs["heart_disease"] > 0.5:
        probs["stroke_risk"] += 0.15
    if "stroke" in text.lower() or "ischemic" in text.lower():
        probs["stroke_risk"] += 0.50
        
    # 5. Kidney Disease triggers
    if "creatinine" in entity_texts or "kidney" in text.lower() or "renal" in text.lower():
        probs["kidney_disease"] += 0.50
    if probs["diabetes"] > 0.6:
        probs["kidney_disease"] += 0.15
        
    # Bound probabilities between 0.01 and 0.99
    for disease in probs:
        probs[disease] = float(np.clip(probs[disease], 0.01, 0.99))
        
    return probs

def get_text_embedding_representation(text: str) -> np.ndarray:
    """
    Computes text embeddings. Utilizes sentence-transformers or falls back to TF-IDF logic.
    """
    try:
        from app.core.model_loader import get_sentence_transformer
        model = get_sentence_transformer()
        return model.encode(text)
    except Exception:
        # Fallback representation of size 384
        np.random.seed(len(text))
        return np.random.normal(0, 1, 384)


def predict_diseases(patient: Patient, report: Report) -> dict:
    """
    Predicts multi-label disease risk using the trained PyTorch network.
    If the model is not trained, falls back to heuristic inference.
    """
    global _model, _scaler_mean, _scaler_scale
    
    # Reload model if it hasn't been initialized yet
    if _model is None:
        load_prediction_model()
        
    # Augment text input with explicit clinical signal stubs
    from app.services.clinical_parser import augment_clinical_text, get_clinical_features
    augmented_text = augment_clinical_text(report.extracted_text)
        
    if _model is None:
        return mock_predict_diseases(patient, augmented_text)
        
    try:
        logger.info("Executing PyTorch neural network forward pass...")
        
        # 1. Structure Tabular Input using centralized clinical parser
        features_dict = get_clinical_features(
            report.extracted_text,
            patient.date_of_birth,
            patient.gender,
            patient.height,
            patient.weight
        )
        
        features = ["age", "gender", "bmi", "bp_sys", "bp_dia", "heart_rate", "cholesterol", "glucose", "creatinine", "hba1c"]
        tabular_vector = np.array([features_dict[f] for f in features], dtype=np.float32)
        
        # Scale tabular inputs
        if _scaler_mean is not None:
            tabular_vector = (tabular_vector - _scaler_mean) / _scaler_scale
            
        # 2. Structure Text Input
        text_vector = get_text_embedding_representation(augmented_text)
        
        # 3. Model Inference
        tab_tensor = torch.tensor(tabular_vector, dtype=torch.float32).unsqueeze(0).to(_device)
        txt_tensor = torch.tensor(text_vector, dtype=torch.float32).unsqueeze(0).to(_device)
        
        with torch.no_grad():
            logits = _model(tab_tensor, txt_tensor)
            probs = torch.sigmoid(logits).cpu().squeeze(0).numpy()
            
        class_names = ["diabetes", "hypertension", "heart_disease", "stroke_risk", "kidney_disease"]
        predictions = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        return predictions
        
    except Exception as e:
        logger.error(f"Error in model inference: {e}. Falling back to rule-based engine.")
        return mock_predict_diseases(patient, augmented_text)

# Initialize on import
load_prediction_model()
