# MediScope AI

[![GitHub Repository](https://img.shields.io/badge/GitHub-MediScope--AI-black?style=for-the-badge&logo=github)](https://github.com/7vik2005/MediScope-AI)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](https://github.com/7vik2005/MediScope-AI/blob/main/LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-005571?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Next.js](https://img.shields.io/badge/Next.js-16-black?style=for-the-badge&logo=nextdotjs)](https://nextjs.org)
[![React](https://img.shields.io/badge/React-19-blue?style=for-the-badge&logo=react&logoColor=white)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-007ACC?style=for-the-badge&logo=typescript&logoColor=white)](https://typescriptlang.org)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-4-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://sqlite.org)

MediScope AI is an advanced clinical intelligence and diagnostics platform. The system processes clinical report text and tabular patient parameters to calculate multi-label disease risk predictions using a custom PyTorch multimodal neural network. It features PyTorch-integrated SHAP explainable AI calculations, a persistent FAISS vector database for retrieval-augmented clinical consultation, and a multi-tiered OCR pipeline for scanned medical charts. The interface has been designed with a simple, high-performance black-and-white visual template utilizing interactive connecting node canvas backgrounds and animated layout transitions.

This project was built and is maintained by Satvik.

---

## Core System Architecture

### 1. Document Parsing & OCR Pipeline
The system parses unstructured charts, clinic notes, and lab reports using a multi-tiered pipeline:
* **Digital Documents**: Directly extracts text streams using pdfplumber or fitz (PyMuPDF).
* **Scanned Reports**: Converts non-selectable pages into high-resolution images, processing them via pytesseract (Tesseract OCR).
* **Parser Normalization**: Extracts raw metrics like HbA1c, fasting glucose, systolic/diastolic blood pressure, total cholesterol, creatinine, and heart rate using clinical regex patterns, applying standard clinical baselines for missing values.
* **OCR Safeguards & RAG Isolation**: When OCR processing raises an exception, the system flags the report in the database with ocr_status="failed" and defaults extracted_text="OCR extraction failed.". To prevent retrieving corrupted data, RAG vector indexing, NLP summaries, named entity extraction, and machine learning predictions are bypassed entirely for these records.

### 2. Tabular & Text Ingestion Adapters
Ingestion is abstracted via the ClinicalDataLoader interface inside ml/utils/data_loader.py. This design allows developers to transition from the default synthetic simulator to real-world EHR databases like MIMIC-IV or eICU:
* **EHR Mapping**: To adapt this to real EHR networks, developers can map custom PostgreSQL or BigQuery tables (e.g., labevents, noteevents, patients) to load patient age, gender, BMI, and vital parameters.
* **Synthetic Correlation Engine**: Generates synthetic records representing realistic physiological covariances (e.g., correlations between age, BMI, blood pressure, glucose, and HbA1c) using sigmoidal physiological mappings.

### 3. Multimodal Classifier & Explainability Wrapper
* **Neural Network Model**: A dual-input PyTorch model (MultimodalClassifier) combining a multi-layer perceptron (MLP) for tabular clinical metrics and an embedding adapter for unstructured document summaries.
* **DeepExplainer Wrapper**: Uses shap.DeepExplainer to calculate SHAP values for tabular parameters, holding textual summaries constant. Background baseline data is loaded at startup to initialize the explainer object.
* **Visual Presentation**: Returns both raw SHAP impact coordinates and simulated LIME feature importances, rendering flat white-accented impact bars on the dashboard.

### 4. Persistent FAISS Retrieval-Augmented Generation (RAG)
* **Storage Strategy**: Employs faiss.write_index and faiss.read_index to write vector indices to data/vector_store/index.faiss. A sidecar JSON metadata registry maps vector index positions to database IDs.
* **Clinical Model**: Uses MBZUAI/LaMini-Flan-T5-248M (248 million parameter instruction-tuned model) for local question-answering.
* **Resilient Cosine-Similarity Scanner**: Falls back to an in-memory NumPy cosine similarity scanner if the compiled FAISS C++ binary is not available.

### 5. Production Security & Hardening Middleware
* **Role Isolation**: Registration endpoints completely exclude client-side role parameters, hardcoding the "doctor" role on creation. Role verification hooks strictly enforce this role across all patient CRUD operations.
* **Filename Sanitization**: Sanitizes base filenames using regex checking to filter directory traversal attempts, renaming files with unique UUID suffixes for collision safety while storing original friendly titles separately.
* **System Endpoints Bypass**: Logging and rate limiting middleware explicitly ignore system queries (/health, /docs, /openapi.json, /redoc) to prevent logs noise and prevent local developer workspace throttling.
* **Standardized JSON Errors**: Intercepts FastAPI validation, HTTP, and internal exceptions to format payloads uniformly with full backward-compatibility details for Next.js Axios modules.

---

## Folder Directory Structure

```text
MediScope-AI/
├── docker-compose.yml           # Containerized deployment specification
├── README.md                    # Core system documentation
├── .gitignore                   # Workspace configuration exclusions
├── data/                        # Shared persistent volume for reports and FAISS database
│   ├── vector_store/            # FAISS index binary and JSON metadata mapping
│   │   ├── index.faiss
│   │   └── metadata.json
│   └── uploads/                 # Extracted text and original uploads storage
├── ml/                          # Machine Learning & Biological Data Generation
│   ├── training/
│   │   └── train_classifier.py  # Training pipeline, metrics logging, and ablation studies
│   ├── models/
│   │   └── multimodal_net.py    # PyTorch Multimodal Classifier architecture
│   └── utils/
│       └── data_loader.py       # EHR adapters and physiological synthetic data generator
├── backend/                     # FastAPI Backend Service
│   ├── requirements.txt         # Backend Python dependencies
│   ├── mediscope.db             # Local SQLite database
│   └── app/
│       ├── main.py              # Application startup, shutdown hooks, and middleware
│       ├── core/                # JWT authentication, security config, database setup
│       │   └── model_loader.py  # Central cached singleton registry with reentrant RLock locks
│       ├── models/              # SQLAlchemy models (User, Patient, Report, Prediction)
│       ├── schemas/             # Pydantic schemas (Request/Response validation)
│       ├── services/
│       │   ├── ocr.py           # Multi-tiered extraction pipeline
│       │   ├── nlp.py           # NER entity extraction and embeddings provider
│       │   ├── predictor.py     # Multimodal classifier inference wrapper
│       │   ├── explainability.py# PyTorch SHAP DeepExplainer runner
│       │   └── rag.py           # Local FAISS RAG assistant
│       └── tests/               # Integration tests suite (using isolated runtime SQLite files)
└── frontend/                    # Next.js Full Stack Frontend
    ├── public/                  # Static brand assets (mediscope.jpg logo)
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx       # Root document layout and SEO headers
    │   │   ├── page.tsx         # Interactive connecting canvas landing page
    │   │   ├── login/           # Authentication portal with rotating ring animations
    │   │   └── dashboard/       # Doctor portal, interactive chart review, and chat assistant
    │   └── lib/
    │       └── api.ts           # Axios fetch client for backend endpoints
    ├── package.json             # NPM dependencies
    └── tsconfig.json            # TypeScript configuration
```

---

## Local Setup & Installation

### Prerequisite Check
Ensure your machine has the following dependencies installed:
* Python 3.10 or 3.11
* Node.js 18 or 20
* Tesseract OCR Engine (optional, for scanned chart image parsing)

---

### Step 1: Set Up Tesseract OCR (Windows)
If you require OCR capabilities for images/scanned PDFs:
1. Download and run the Tesseract installer for Windows.
2. Ensure it is installed at the default location: `C:\Program Files\Tesseract-OCR\tesseract.exe`.
3. The backend code automatically maps this path in `backend/app/services/ocr.py`.

---

### Step 2: Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Initialize and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install backend Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

### Step 3: Run Model Training & Param Export
To generate the local model weights file, biological population sample scaling configurations, and the SHAP explainer baseline sample dataset:
1. From the repository root directory, set the Python path:
   ```powershell
   # Windows (PowerShell):
   $env:PYTHONPATH=".;backend"
   # Linux/macOS:
   export PYTHONPATH=".:backend"
   ```
2. Execute the multimodal training script:
   ```bash
   python ml/training/train_classifier.py --samples 500 --epochs 10 --no-mlflow
   ```
This script evaluates classifier performance, runs model ablation metrics, and exports:
* `multimodal_net.pth` (Model weights)
* `scaler_params.json` (Biological scaler configurations)
* `background_data.npy` (SHAP background datasets)
All parameter files are written to `backend/app/data/models/` for immediate backend loading.

---

### Step 4: Run the FastAPI Server
1. Navigate to the backend folder:
   ```bash
   cd backend
   ```
2. Start the Uvicorn local development server:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
The Swagger interactive documentation will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

---

### Step 5: Frontend Installation & Launch
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
2. Install npm packages:
   ```bash
   npm install
   ```
3. Start the Next.js development server:
   ```bash
   npm run dev
   ```
Open your browser and navigate to [http://localhost:3000](http://localhost:3000) to view the clinical landing page.

---

## Core Database Schema

The database uses a persistent SQLite schema managed by SQLAlchemy ORM in `backend/app/models/`:

* **`User`**: Core practitioner table. To simplify clinical administration, registrations default to the `doctor` role.
* **`Patient`**: Demographics (age, gender, height, weight) used to compute physical profiles such as BMI.
* **`Report`**: Uploaded text segments, original filename preservation, ocr status tracks, and timestamps. Associated child tables hold parsed NLP summaries and extracted named entities.
* **`Prediction`**: Links to a patient and report, storing calculated probabilities for Diabetes, Hypertension, Coronary Heart Disease, Stroke, and Kidney Disease.
* **`Explanation`**: Holds calculated tabular SHAP weights for visual dashboard loading.

---

## Clinical RAG Engine & Local Prompt Layout

The local question-answering assistant indexes extracted report data into a FAISS vector store. Queries are evaluated via a strict, context-grounded prompt to prevent hallucinations:

```text
Context details:
{retrieved_patient_report_chunks}

Question:
{user_query_message}

Instruction:
You are an elite clinical assistant. Answer the question using ONLY the provided patient record context above.
If the context does not contain the answer or the evidence is missing, state:
"Based on the patient's records, I cannot find information regarding this query."
Do not extrapolate, assume, or provide medical details not present in the record context.
```

---

## Integration Testing Suite

To verify API routers, authentication, filename sanitization checks, rate limiting metrics, and OCR parsing pipelines, run the Pytest collection:
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```
2. Run pytest:
   ```bash
   python -m pytest
   ```

To ensure test isolation without database locking or constraint collisions, the suite dynamically provisions unique, temporary database instances per session run.

---

## Clinical Safety Policy & Limitations

* **Portfolio Classification**: This application is a clinical simulation project designed for demonstration. It utilizes synthetic clinical datasets and must not be used for actual diagnostic support or therapeutic decision-making.
* **Production EHR Databases**: Connecting the system to real EHR networks (such as MIMIC-IV or electronic medical records) requires implementing a clinical data loader adapter inheriting from the abstract adapter interface in `ml/utils/data_loader.py`.
* **Hardware Requirements**: Running local embedding generation and Hugging Face pipelines with BioBERT models on local machines works on standard CPUs. For high-throughput hospital loads, a CUDA-compatible GPU is recommended.

---

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/7vik2005/MediScope-AI/blob/main/LICENSE) file for details.

---

Made with love by Satvik.
