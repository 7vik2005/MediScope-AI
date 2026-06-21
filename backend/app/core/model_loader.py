import os
import json
import logging
import threading
from functools import lru_cache
import torch
import numpy as np

logger = logging.getLogger("mediscope_ai.model_loader")

# Constants
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "multimodal_net.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_params.json")
BACKGROUND_DATA_PATH = os.path.join(MODEL_DIR, "background_data.npy")

_sentence_transformer = None
_biobert_pipeline = None
_summarization_pipeline = None
_shap_background = None

_prediction_model = None
_scaler_mean = None
_scaler_scale = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model_lock = threading.RLock()


@lru_cache(maxsize=1)
def get_sentence_transformer():
    global _sentence_transformer
    if _sentence_transformer is None:
        with _model_lock:
            if _sentence_transformer is None:
                try:
                    logger.info("Initializing SentenceTransformer ('all-MiniLM-L6-v2') singleton...")
                    from sentence_transformers import SentenceTransformer
                    _sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
                    logger.info("SentenceTransformer loaded successfully.")
                except Exception as e:
                    logger.error(f"Error loading SentenceTransformer: {e}")
                    raise RuntimeError(f"Failed to load SentenceTransformer: {e}")
    return _sentence_transformer

@lru_cache(maxsize=1)
def get_biobert_pipeline():
    global _biobert_pipeline
    if _biobert_pipeline is None:
        with _model_lock:
            if _biobert_pipeline is None:
                try:
                    logger.info("Initializing BioBERT NER pipeline singleton...")
                    from transformers import pipeline
                    _biobert_pipeline = pipeline(
                        "ner",
                        model="d4data/biomedical-ner-all",
                        aggregation_strategy="simple"
                    )
                    logger.info("BioBERT NER pipeline loaded successfully.")
                except Exception as e:
                    logger.error(f"Error loading BioBERT pipeline: {e}")
                    raise RuntimeError(f"Failed to load BioBERT pipeline: {e}")
    return _biobert_pipeline

@lru_cache(maxsize=1)
def get_summarization_pipeline():
    global _summarization_pipeline
    if _summarization_pipeline is None:
        with _model_lock:
            if _summarization_pipeline is None:
                try:
                    logger.info("Initializing Summarization pipeline singleton...")
                    from transformers import pipeline
                    from app.core.config import settings
                    _summarization_pipeline = pipeline(
                        "text2text-generation",
                        model=settings.HF_SUMMARIZATION_MODEL,
                        max_length=200
                    )
                    logger.info("Summarization pipeline loaded successfully.")
                except Exception as e:
                    logger.error(f"Error loading Summarization pipeline: {e}")
                    raise RuntimeError(f"Failed to load Summarization pipeline: {e}")
    return _summarization_pipeline

@lru_cache(maxsize=1)
def get_shap_background():
    global _shap_background
    if _shap_background is None:
        with _model_lock:
            if _shap_background is None:
                if os.path.exists(BACKGROUND_DATA_PATH):
                    try:
                        logger.info(f"Loading SHAP background data from {BACKGROUND_DATA_PATH}...")
                        _shap_background = np.load(BACKGROUND_DATA_PATH)
                        logger.info("SHAP background data loaded successfully.")
                    except Exception as e:
                        logger.error(f"Error loading SHAP background: {e}")
                        _shap_background = None
                else:
                    logger.warning(f"SHAP background data not found at {BACKGROUND_DATA_PATH}")
    return _shap_background

def get_prediction_model():
    global _prediction_model, _scaler_mean, _scaler_scale
    if _prediction_model is None:
        with _model_lock:
            if _prediction_model is None:
                if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
                    try:
                        logger.info("Initializing PyTorch Multimodal prediction model and scaler...")
                        from app.models.multimodal_net import MultimodalClinicalClassifier
                        with open(SCALER_PATH, "r") as f:
                            scaler_params = json.load(f)
                        _scaler_mean = np.array(scaler_params["mean"])
                        _scaler_scale = np.array(scaler_params["scale"])
                        
                        _prediction_model = MultimodalClinicalClassifier(tabular_dim=10, text_dim=384, num_classes=5)
                        _prediction_model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
                        _prediction_model.to(_device)
                        _prediction_model.eval()
                        logger.info("PyTorch Multimodal prediction model and scaler initialized successfully.")
                        
                        # Initialize SHAP explainer
                        from app.services.explainability import init_shap_explainer
                        init_shap_explainer(_prediction_model, _device)
                    except Exception as e:
                        logger.error(f"Error loading PyTorch prediction model: {e}")
                        _prediction_model = None
                else:
                    logger.warning(f"PyTorch prediction model not found at {MODEL_PATH}")
    return _prediction_model, _scaler_mean, _scaler_scale, _device
