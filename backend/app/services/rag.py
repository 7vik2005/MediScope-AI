import os
import json
import logging
from typing import List, Dict, Any
import numpy as np

logger = logging.getLogger("mediscope_ai.rag")

VECTOR_STORE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "vector_store")
INDEX_PATH = os.path.join(VECTOR_STORE_DIR, "index.faiss")
METADATA_PATH = os.path.join(VECTOR_STORE_DIR, "metadata.json")

# In-memory indices to be populated or reloaded
_index = None
_metadata_store: List[Dict[str, Any]] = []
_faiss_available = False

try:
    import faiss
    _faiss_available = True
except ImportError:
    logger.warning("FAISS library not installed. Falling back to in-memory cosine similarity array storage.")

def init_vector_store():
    """
    Initializes or loads the FAISS index and metadata registry from disk.
    Called on FastAPI application startup.
    """
    global _index, _metadata_store
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    
    if _faiss_available:
        if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
            try:
                logger.info(f"Loading persistent FAISS vector store from {INDEX_PATH}...")
                _index = faiss.read_index(INDEX_PATH)
                with open(METADATA_PATH, "r") as f:
                    _metadata_store = json.load(f)
                logger.info(f"FAISS index loaded successfully with {_index.ntotal} vectors.")
            except Exception as e:
                logger.error(f"Error loading persistent FAISS vector store: {e}. Reinitializing store.")
                reinitialize_store()
        else:
            logger.info("No persistent FAISS index found on disk. Initializing new index.")
            reinitialize_store()
    else:
        # Load local JSON index for fallback memory database if FAISS is missing
        if os.path.exists(METADATA_PATH):
            try:
                with open(METADATA_PATH, "r") as f:
                    _metadata_store = json.load(f)
                logger.info(f"Fallback database loaded successfully with {len(_metadata_store)} records.")
            except Exception as e:
                logger.error(f"Error loading fallback database: {e}")
                _metadata_store = []

def reinitialize_store():
    global _index, _metadata_store
    if _faiss_available:
        # Inner Product/Cosine similarity index on 384 dimensions (sentence-transformers)
        _index = faiss.IndexFlatIP(384)
    _metadata_store = []

def save_vector_store():
    """
    Persists the FAISS binary index and metadata schema mappings to disk.
    """
    try:
        if _faiss_available and _index is not None:
            faiss.write_index(_index, INDEX_PATH)
        with open(METADATA_PATH, "w") as f:
            json.dump(_metadata_store, f)
        logger.info("Vector database persisted successfully on disk.")
    except Exception as e:
        logger.error(f"Failed to save persistent vector store: {e}")

def get_text_embedding(text: str) -> np.ndarray:
    """
    Computes text embeddings. Utilizes sentence-transformers or falls back to pseudo-random vectors.
    """
    try:
        from app.core.model_loader import get_sentence_transformer
        model = get_sentence_transformer()
        return model.encode(text)
    except Exception:
        # Deterministic pseudo-embedding based on hash of text (to preserve reproducibility in tests)
        np.random.seed(abs(hash(text)) % (2**32))
        return np.random.normal(0, 1, 384)


def index_report_text(patient_id: str, report_id: str, text: str):
    """
    Chunks report text, generates embeddings, registers FAISS, and writes changes to disk.
    """
    global _index, _metadata_store
    if text == "OCR extraction failed." or "OCR extraction failed" in text:
        logger.warning(f"Skipping RAG indexing for report {report_id} because OCR failed.")
        return
        
    logger.info(f"Indexing report {report_id} for patient {patient_id}...")

    
    # Split text into paragraphs/chunks
    chunks = [c.strip() for c in text.split("\n") if len(c.strip()) > 15]
    if not chunks:
        chunks = [text]
        
    embeddings = []
    for chunk in chunks:
        emb = get_text_embedding(chunk)
        embeddings.append(emb)
        
        # Log metadata record mapping
        # Stored in metadata.json alongside FAISS index
        _metadata_store.append({
            "patient_id": patient_id,
            "report_id": report_id,
            "text": chunk,
            "embedding": emb.tolist() # Mapped to list for fallback search if FAISS fails
        })
        
    if _faiss_available and _index is not None:
        emb_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(emb_array) # L2 normalization for cosine similarity search
        _index.add(emb_array)
        
    save_vector_store()
    logger.info(f"Successfully indexed and persisted {len(chunks)} chunks.")

def retrieve_context(patient_id: str, query: str, top_k: int = 3) -> List[str]:
    """
    Retrieves the most semantically relevant report chunks for a query from the patient's vector database.
    Strictly isolated by patient ID.
    """
    global _index, _metadata_store
    logger.info(f"Retrieving context for patient {patient_id} and query: '{query}'...")
    
    if not _metadata_store:
        return []
        
    query_emb = get_text_embedding(query)
    
    # 1. FAISS Search
    if _faiss_available and _index is not None and _index.ntotal > 0:
        try:
            query_arr = np.array([query_emb], dtype=np.float32)
            faiss.normalize_L2(query_arr)
            scores, indices = _index.search(query_arr, _index.ntotal)
            
            context_chunks = []
            for idx in indices[0]:
                if idx == -1 or idx >= len(_metadata_store):
                    continue
                meta = _metadata_store[idx]
                if meta["patient_id"] == patient_id:
                    context_chunks.append(meta["text"])
                    if len(context_chunks) >= top_k:
                        break
            return context_chunks
        except Exception as e:
            logger.error(f"FAISS search failed: {e}. Falling back to metadata memory scan.")
            
    # 2. Memory Cosine Similarity Fallback
    scored_chunks = []
    for item in _metadata_store:
        if item["patient_id"] != patient_id:
            continue
        emb = np.array(item.get("embedding", get_text_embedding(item["text"])))
        dot_product = np.dot(query_emb, emb)
        norm_query = np.linalg.norm(query_emb)
        norm_emb = np.linalg.norm(emb)
        similarity = dot_product / (norm_query * norm_emb + 1e-9)
        scored_chunks.append((similarity, item["text"]))
        
    # Sort and return top K
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored_chunks[:top_k]]

def generate_clinical_answer(patient_id: str, query: str) -> str:
    """
    Queries vector database for patient clinical context and generates an answer.
    """
    context_chunks = retrieve_context(patient_id, query)
    context = "\n".join([f"- {c}" for c in context_chunks])
    
    if not context:
        return "No clinical records found for this patient. Please upload a medical report first."
        
    logger.info("Generating RAG clinical response...")
    
    # Attempt generating response using FLAN-T5 pipeline if available
    try:
        from app.core.model_loader import get_summarization_pipeline
        
        prompt = (
            f"You are a clinical AI assistant. Answer the medical query accurately using only the patient context provided below. "
            f"If the answer cannot be found in the context, say that the information is not in the patient records.\n\n"
            f"Patient Context:\n{context}\n\n"
            f"Query: {query}\n\n"
            f"Clinical Answer:"
        )
        generator = get_summarization_pipeline()
        res = generator(prompt)
        answer = res[0]["generated_text"]
        if answer:
            return answer
    except Exception as e:
        logger.warning(f"HuggingFace generation failed: {e}. Falling back to rule-based clinical reasoner.")

        
    # Deterministic rule-based clinical reasoner fallback
    query_lower = query.lower()
    response_parts = [
        f"Based on the patient's uploaded medical records, here is the clinical evidence regarding: '{query}':"
    ]
    
    matched_any = False
    for chunk in context_chunks:
        keywords = ["diabetes", "glucose", "hba1c", "bp", "pressure", "hypertension", "creatinine", "kidney", "renal", "heart", "cardiomegaly", "stroke", "mri", "scan"]
        matched_keywords = [kw for kw in keywords if kw in chunk.lower() and kw in query_lower]
        
        if matched_keywords or any(word in chunk.lower() for word in query_lower.split() if len(word) > 3):
            response_parts.append(f"\n* Extracted Evidence: \"{chunk}\"")
            matched_any = True
            
    if not matched_any:
        response_parts.append(f"\n* Summary Finding: \"{context_chunks[0]}\"")
        
    response_parts.append("\nNote: This assessment is generated automatically by MediScope AI's RAG Pipeline based on patient charts.")
    return "\n".join(response_parts)

# Initialize on module load
init_vector_store()
