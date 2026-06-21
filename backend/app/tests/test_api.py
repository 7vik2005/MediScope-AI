import os
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import uuid
TEST_DB_NAME = f"./test_{uuid.uuid4().hex[:8]}.db"

# Set database env to sqlite memory for testing
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_NAME}"

import app.db.base  # Ensures all models are registered for table creation
from app.main import app
from app.core.database import Base, get_db

# Setup test database
SQLALCHEMY_DATABASE_URL = f"sqlite:///{TEST_DB_NAME}"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Override database dependency
def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_db():
    # Create tables
    Base.metadata.create_all(bind=engine)
    yield
    # Drop tables after tests
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    try:
        if os.path.exists(TEST_DB_NAME):
            os.remove(TEST_DB_NAME)
    except Exception:
        pass

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_auth_flow():
    # 1. Register User
    reg_data = {
        "email": "doctor_test@mediscope.ai",
        "password": "securepassword123",
        "full_name": "Dr. Test Watson"
    }
    response = client.post("/api/v1/auth/register", json=reg_data)
    assert response.status_code == 200
    assert response.json()["email"] == reg_data["email"]
    
    # 2. Login User
    login_data = {
        "username": reg_data["email"],
        "password": reg_data["password"]
    }
    response = client.post("/api/v1/auth/login", data=login_data)
    assert response.status_code == 200
    assert "access_token" in response.json()
    token = response.json()["access_token"]
    
    # 3. Check /me
    headers = {"Authorization": f"Bearer {token}"}
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 200
    assert response.json()["full_name"] == reg_data["full_name"]

def test_patient_crud():
    # Register & Login
    reg_data = {
        "email": "dr_house@mediscope.ai",
        "password": "lupus_is_never_the_answer",
        "full_name": "Gregory House"
    }
    client.post("/api/v1/auth/register", json=reg_data)
    token = client.post("/api/v1/auth/login", data={"username": reg_data["email"], "password": reg_data["password"]}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # 1. Create Patient
    patient_data = {
        "first_name": "John",
        "last_name": "Doe",
        "date_of_birth": "1980-05-15",
        "gender": "male",
        "height": 180.5,
        "weight": 85.0
    }
    response = client.post("/api/v1/patients/", json=patient_data, headers=headers)
    assert response.status_code == 200
    patient_id = response.json()["id"]
    assert response.json()["first_name"] == "John"
    
    # 2. Get Patients
    response = client.get("/api/v1/patients/", headers=headers)
    assert response.status_code == 200
    assert len(response.json()) >= 1
    
    # 3. Update Patient
    update_data = {"weight": 82.5}
    response = client.put(f"/api/v1/patients/{patient_id}", json=update_data, headers=headers)
    assert response.status_code == 200
    assert response.json()["weight"] == 82.5

def test_role_ignored_on_registration():
    # Try to register specifying an alternative role like admin
    reg_data = {
        "email": "ignored_role@mediscope.ai",
        "password": "securepassword123",
        "full_name": "Dr. Ignored Watson",
        "role": "admin"
    }
    response = client.post("/api/v1/auth/register", json=reg_data)
    # The registration should succeed, but the role should be server-coerced to doctor
    assert response.status_code == 200
    assert response.json()["role"] == "doctor"

def test_ocr_failure_handling(monkeypatch):
    # Register & Login
    reg_data = {
        "email": "dr_ocr@mediscope.ai",
        "password": "securepassword123",
        "full_name": "OCR Doctor"
    }
    client.post("/api/v1/auth/register", json=reg_data)
    token = client.post("/api/v1/auth/login", data={"username": reg_data["email"], "password": reg_data["password"]}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # 1. Create Patient
    patient_data = {
        "first_name": "Alice",
        "last_name": "Smith",
        "date_of_birth": "1990-01-01",
        "gender": "female",
        "height": 165.0,
        "weight": 60.0
    }
    patient_res = client.post("/api/v1/patients/", json=patient_data, headers=headers)
    patient_id = patient_res.json()["id"]

    # Mock extract_text_from_file to raise an exception (OCR failed)
    def mock_extract_text_from_file(file_path):
        raise RuntimeError("OCR Extraction Failed mock error")
    
    monkeypatch.setattr("app.api.reports.extract_text_from_file", mock_extract_text_from_file)

    # 2. Upload file
    import io
    file_data = {"patient_id": patient_id, "report_type": "blood"}
    file_bytes = b"Fasting glucose: 90 mg/dL"
    files = {"file": ("chart.txt", io.BytesIO(file_bytes), "text/plain")}
    
    upload_res = client.post("/api/v1/reports/upload", data=file_data, files=files, headers=headers)
    assert upload_res.status_code == 200
    report = upload_res.json()
    assert report["ocr_status"] == "failed"
    assert report["extracted_text"] == "OCR extraction failed."

    # 3. Verify prediction returns 404 because analysis was skipped
    pred_res = client.get(f"/api/v1/predictions/report/{report['id']}", headers=headers)
    assert pred_res.status_code == 404


def test_upload_collision_safety():
    # Register & Login
    reg_data = {
        "email": "dr_collision@mediscope.ai",
        "password": "securepassword123",
        "full_name": "Collision Doctor"
    }
    client.post("/api/v1/auth/register", json=reg_data)
    token = client.post("/api/v1/auth/login", data={"username": reg_data["email"], "password": reg_data["password"]}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # 1. Create Patient
    patient_data = {
        "first_name": "Bob",
        "last_name": "Jones",
        "date_of_birth": "1985-02-02",
        "gender": "male",
        "height": 175.0,
        "weight": 70.0
    }
    patient_res = client.post("/api/v1/patients/", json=patient_data, headers=headers)
    patient_id = patient_res.json()["id"]

    # 2. Upload first file named collision.txt
    import io
    file_data = {"patient_id": patient_id, "report_type": "blood"}
    file_bytes = b"Fasting glucose: 100 mg/dL"
    files = {"file": ("collision.txt", io.BytesIO(file_bytes), "text/plain")}
    
    upload_res1 = client.post("/api/v1/reports/upload", data=file_data, files=files, headers=headers)
    assert upload_res1.status_code == 200
    report1 = upload_res1.json()

    # 3. Upload second file with the same name collision.txt
    files2 = {"file": ("collision.txt", io.BytesIO(file_bytes), "text/plain")}
    upload_res2 = client.post("/api/v1/reports/upload", data=file_data, files=files2, headers=headers)
    assert upload_res2.status_code == 200
    report2 = upload_res2.json()

    # 4. Verify original filenames match, but storage file paths are distinct (UUID unique prefix)
    assert report1["original_filename"] == "collision.txt"
    assert report2["original_filename"] == "collision.txt"
    assert report1["file_path"] != report2["file_path"]


def test_rate_limiting():
    # Send 61 requests to the root endpoint from a simulated non-localhost IP via X-Forwarded-For header
    client_ip = "192.0.2.1"
    headers = {"X-Forwarded-For": client_ip}
    
    # Send 60 requests
    for _ in range(60):
        res = client.get("/", headers=headers)
        assert res.status_code == 200
        
    # 61st request should be rate-limited
    limit_res = client.get("/", headers=headers)
    assert limit_res.status_code == 429
    assert limit_res.json()["error_code"] == "RATE_LIMIT_EXCEEDED"


def test_prediction_polling_timeout_handling():
    # Register & Login
    reg_data = {
        "email": "dr_timeout@mediscope.ai",
        "password": "securepassword123",
        "full_name": "Timeout Doctor"
    }
    client.post("/api/v1/auth/register", json=reg_data)
    token = client.post("/api/v1/auth/login", data={"username": reg_data["email"], "password": reg_data["password"]}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Query non-existent report prediction.
    # It must return 404 with standard contract details to support frontend polling intervals.
    res = client.get("/api/v1/predictions/report/non-existent-report-uuid-value", headers=headers)
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()
