import logging
import time
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import engine, Base
import app.db.base  # Ensures all models are registered for table creation
from app.api import deps

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("mediscope_ai")

# Simple IP-based in-memory rate-limiter
# Limit: 60 requests per minute
RATE_LIMIT_LIMIT = 60
RATE_LIMIT_WINDOW = 60  # seconds
ip_requests = defaultdict(list)
rate_limit_lock = threading.Lock()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions: Database initialization and schema self-healing
    logger.info("Initializing database tables...")
    try:
        # Create base tables if they do not exist
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables base check completed.")
        
        # Self-healing migration code: Inspect and update SQLite database tables
        logger.info("Checking for database schema updates (self-healing)...")
        inspector = inspect(engine)
        if "reports" in inspector.get_table_names():
            columns = [col["name"] for col in inspector.get_columns("reports")]
            with engine.begin() as conn:
                if "original_filename" not in columns:
                    logger.info("Adding column 'original_filename' to table 'reports'...")
                    conn.execute(text("ALTER TABLE reports ADD COLUMN original_filename VARCHAR(255)"))
                if "ocr_status" not in columns:
                    logger.info("Adding column 'ocr_status' to table 'reports'...")
                    conn.execute(text("ALTER TABLE reports ADD COLUMN ocr_status VARCHAR(50) DEFAULT 'success'"))
            logger.info("Database schema self-healing verification completed.")
    except Exception as e:
        logger.error(f"Error during database initialization/migration: {e}", exc_info=True)
    
    yield
    # Shutdown actions
    logger.info("Shutting down MediScope AI Backend API.")

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan
)

# Set up CORS middleware to support Next.js frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    path = request.url.path
    # Bypass logging for health checks, openapi spec, and docs
    if path in ("/health", f"{settings.API_V1_STR}/health", "/openapi.json", f"{settings.API_V1_STR}/openapi.json") or path.startswith(("/docs", "/redoc")):
        return await call_next(request)
        
    start_time = time.time()
    response = await call_next(request)
    duration = time.time() - start_time
    
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else "Unknown"
        
    logger.info(
        f"Method: {request.method} | Path: {request.url.path} | "
        f"Status: {response.status_code} | Duration: {duration:.4f}s | "
        f"IP: {client_ip}"
    )
    return response

# Rate limiting middleware
@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    # Bypass rate limiting for health checks, openapi spec, and docs
    if path in ("/health", f"{settings.API_V1_STR}/health", "/openapi.json", f"{settings.API_V1_STR}/openapi.json") or path.startswith(("/docs", "/redoc")):
        return await call_next(request)
        
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else "unknown"
        
    if client_ip in ("127.0.0.1", "localhost", "::1"):
        # Bypass rate limiting for local developer environments
        return await call_next(request)
        
    current_time = time.time()
    with rate_limit_lock:
        timestamps = ip_requests[client_ip]
        # Retain only timestamps inside the rate limit window
        active_timestamps = [t for t in timestamps if current_time - t < RATE_LIMIT_WINDOW]
        ip_requests[client_ip] = active_timestamps
        
        if len(active_timestamps) >= RATE_LIMIT_LIMIT:
            logger.warning(f"Rate limit exceeded for IP: {client_ip}")
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "success": False,
                    "message": "Rate limit exceeded. Maximum 60 requests per minute.",
                    "error_code": "RATE_LIMIT_EXCEEDED",
                    "detail": "Rate limit exceeded. Maximum 60 requests per minute."
                }
            )
        ip_requests[client_ip].append(current_time)
        
    return await call_next(request)


# Standardized error handlers
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    logger.error(f"HTTP error occurred: {exc.detail} (Status: {exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "message": exc.detail,
            "error_code": f"HTTP_{exc.status_code}",
            "detail": exc.detail
        }
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error(f"Validation error occurred: {exc.errors()}")
    errors_summary = "; ".join([f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()])
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "success": False,
            "message": f"Validation failed: {errors_summary}",
            "error_code": "VALIDATION_ERROR",
            "detail": f"Validation failed: {errors_summary}"
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception occurred: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "An unexpected internal server error occurred.",
            "error_code": "INTERNAL_SERVER_ERROR",
            "detail": "An unexpected internal server error occurred."
        }
    )

@app.get("/")
async def root():
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "message": "Clinical Intelligence API is running."
    }

# Health Check endpoints
@app.get("/health", tags=["System"])
@app.get(f"{settings.API_V1_STR}/health", tags=["System"])
def health_check(db: Session = Depends(deps.get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "healthy",
            "database": "connected",
            "message": "All services operational"
        }
    except Exception as e:
        logger.error(f"Database health verification failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection failure"
        )

# Include Routers
from app.api.auth import router as auth_router
from app.api.patients import router as patients_router
from app.api.reports import router as reports_router
from app.api.predictions import router as predictions_router
from app.api.assistant import router as assistant_router

app.include_router(auth_router, prefix=f"{settings.API_V1_STR}/auth", tags=["Authentication"])
app.include_router(patients_router, prefix=f"{settings.API_V1_STR}/patients", tags=["Patients"])
app.include_router(reports_router, prefix=f"{settings.API_V1_STR}/reports", tags=["Reports"])
app.include_router(predictions_router, prefix=f"{settings.API_V1_STR}/predictions", tags=["Predictions"])
app.include_router(assistant_router, prefix=f"{settings.API_V1_STR}/assistant", tags=["Assistant"])
