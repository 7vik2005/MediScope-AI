import logging
import re
from typing import List, Dict, Any
from app.core.config import settings

logger = logging.getLogger("mediscope_ai.nlp")

# Global variables for Hugging Face pipelines (lazy initialization)
_ner_pipeline = None
_summary_pipeline = None
_transformers_loaded = False

def init_nlp_models():
    """
    Optional initialization function to pre-load Hugging Face models.
    Lazy initialization is used by default, but this can be called on startup.
    """
    global _ner_pipeline, _summary_pipeline, _transformers_loaded
    try:
        from transformers import pipeline
        logger.info("Loading Hugging Face clinical NLP models...")
        
        # Load NER pipeline
        # emilyalsentzer/Bio_ClinicalBERT is a base representation.
        # For actual NER, we can use a fine-tuned clinical NER model if available,
        # otherwise we configure a pipeline. We use a fallback if it fails.
        try:
            _ner_pipeline = pipeline(
                "ner", 
                model="d4data/biomedical-ner-all", 
                aggregation_strategy="simple"
            )
            logger.info("Clinical NER pipeline loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load Hugging Face NER pipeline: {e}. Using regex NER engine.")
            
        # Load Summarization pipeline
        try:
            # We use flan-t5-base or flan-t5-small for quick local execution
            model_name = settings.HF_SUMMARIZATION_MODEL
            _summary_pipeline = pipeline(
                "text2text-generation",
                model=model_name,
                max_length=150,
                min_length=30
            )
            logger.info("Clinical Summarization pipeline loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load Hugging Face Summarization pipeline: {e}. Using rule-based summarizer.")
            
        _transformers_loaded = True
    except ImportError:
        logger.warning("Hugging Face transformers library not available. Defaulting to regex NLP engines.")

def extract_entities_regex(text: str) -> List[Dict[str, Any]]:
    """
    Rule-based clinical entity extractor (Regex Engine).
    Matches common diseases, symptoms, medications, lab values, and procedures.
    """
    entities = []
    
    # Vocabulary maps
    vocab = {
        "Disease": [
            r"\bdiabetes\b", r"\bhypertension\b", r"\bstroke\b", r"\bheart disease\b", 
            r"\bkidney disease\b", r"\brenal failure\b", r"\bcardiomegaly\b", r"\bcoronary artery disease\b"
        ],
        "Symptom": [
            r"\bfatigue\b", r"\bheadaches\b", r"\bchest pain\b", r"\bshortness of breath\b", 
            r"\bpolyuria\b", r"\bpolydipsia\b", r"\bblurred vision\b"
        ],
        "Medication": [
            r"\bmetformin\b", r"\blisinopril\b", r"\batorvastatin\b", r"\binsulin\b", 
            r"\baspirin\b", r"\bamlodipine\b", r"\bfurosemide\b"
        ],
        "LabValue": [
            r"\bhba1c\b", r"\bglucose\b", r"\bcreatinine\b", r"\bblood pressure\b", 
            r"\bcholesterol\b", r"\btriglycerides\b", r"\bldl\b", r"\bhdl\b"
        ],
        "Procedure": [
            r"\bct scan\b", r"\bmri\b", r"\bx-ray\b", r"\bblood test\b", r"\becg\b", r"\bechocardiogram\b"
        ]
    }
    
    for entity_type, patterns in vocab.items():
        for pattern in patterns:
            # Case insensitive search
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "entity_text": match.group(),
                    "entity_type": entity_type,
                    "confidence": 0.95,
                    "start_char": match.start(),
                    "end_char": match.end()
                })
                
    # Deduplicate overlapping matches
    entities = sorted(entities, key=lambda x: (x["start_char"], -x["end_char"]))
    filtered = []
    last_end = -1
    for ent in entities:
        if ent["start_char"] >= last_end:
            filtered.append(ent)
            last_end = ent["end_char"]
            
    return filtered

def extract_entities(text: str) -> List[Dict[str, Any]]:
    """
    Main entity extraction router. Attempts HuggingFace pipeline, falls back to regex.
    """
    global _ner_pipeline
    
    if _ner_pipeline is None:
        try:
            from app.core.model_loader import get_biobert_pipeline
            _ner_pipeline = get_biobert_pipeline()
        except Exception as e:
            logger.warning(f"Failed to load BioBERT pipeline from model_loader: {e}")
            _ner_pipeline = None
            
    # Try Hugging Face NER pipeline
    if _ner_pipeline is not None:

        try:
            logger.info("Running Hugging Face NER pipeline...")
            results = _ner_pipeline(text)
            entities = []
            for res in results:
                # Map dataset labels to app labels
                label = res.get("entity_group", res.get("entity", "Unknown"))
                # Map common BioNER entities to our schema
                entity_type = "Disease"
                if "med" in label.lower() or "drug" in label.lower():
                    entity_type = "Medication"
                elif "symp" in label.lower() or "sign" in label.lower():
                    entity_type = "Symptom"
                elif "lab" in label.lower() or "test" in label.lower():
                    entity_type = "LabValue"
                elif "proc" in label.lower() or "diag" in label.lower():
                    entity_type = "Procedure"
                
                entities.append({
                    "entity_text": res["word"],
                    "entity_type": entity_type,
                    "confidence": float(res.get("score", 1.0)),
                    "start_char": int(res["start"]),
                    "end_char": int(res["end"])
                })
            if entities:
                return entities
        except Exception as e:
            logger.error(f"Error in HuggingFace NER: {e}. Falling back to regex.")
            
    # Fallback to Regex
    return extract_entities_regex(text)

def generate_summary_fallback(text: str) -> str:
    """
    Rule-based summary generator. Extracts sentences containing clinical keywords.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    clinical_keywords = ["glucose", "hba1c", "bp", "pressure", "creatinine", "mri", "scan", "cardiomegaly", "impression", "diagnos", "history", "elevated", "high", "risk", "pain"]
    summary_sentences = []
    
    for sentence in sentences:
        if any(keyword in sentence.lower() for keyword in clinical_keywords):
            summary_sentences.append(sentence.strip())
            
    if not summary_sentences:
        # If no keywords match, return first 3 sentences
        return " ".join(sentences[:3])
        
    return " ".join(summary_sentences[:4])

def generate_summary(text: str) -> str:
    """
    Main summarization router. Attempts HuggingFace T5 pipeline, falls back to sentence extraction.
    """
    global _summary_pipeline
    
    if _summary_pipeline is None:
        try:
            from app.core.model_loader import get_summarization_pipeline
            _summary_pipeline = get_summarization_pipeline()
        except Exception as e:
            logger.warning(f"Failed to load summarization pipeline from model_loader: {e}")
            _summary_pipeline = None
            
    # Try Hugging Face summarization pipeline
    if _summary_pipeline is not None:

        try:
            logger.info("Running Hugging Face summarization pipeline...")
            prompt = f"summarize medical report: {text}"
            res = _summary_pipeline(prompt)
            summary_text = res[0]["generated_text"]
            if summary_text:
                return summary_text
        except Exception as e:
            logger.error(f"Error in HuggingFace summarization: {e}. Falling back to rule-based.")
            
    # Fallback to rule-based sentence selector
    return generate_summary_fallback(text)
