"""
LLM-Powered Intelligent Query-Retrieval System
Main application module
"""

from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
import os
import time
import uuid
from dotenv import load_dotenv

from .core.config import settings
from .api.v1.api import api_router
from .core.database import engine, Base
from .core.logging import setup_logging, set_correlation_id, generate_correlation_id, performance_logger
from .core.validation import create_validation_error_response
from .core.monitoring import metrics_collector, system_monitor, health_checker

# Load environment variables
load_dotenv()

# Setup logging
logger = setup_logging()

# Create database tables
Base.metadata.create_all(bind=engine)

# Security
security = HTTPBearer()

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify the authentication token"""
    expected_token = settings.HACKRX_TOKEN
    if credentials.credentials != expected_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token"
        )
    return credentials.credentials

# Initialize FastAPI app
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="LLM-Powered Intelligent Query-Retrieval System for document processing and contextual Q&A",
    version="1.0.0",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request monitoring middleware
@app.middleware("http")
async def monitoring_middleware(request: Request, call_next):
    """Middleware for request monitoring and correlation ID tracking"""
    # Generate correlation ID
    correlation_id = generate_correlation_id()
    set_correlation_id(correlation_id)
    
    # Record request start
    start_time = time.time()
    request_id = correlation_id
    
    # Extract request info
    user_agent = request.headers.get("user-agent")
    ip_address = request.client.host if request.client else None
    
    # Log request start
    performance_logger.log_request_start(
        request_id=request_id,
        endpoint=str(request.url.path),
        method=request.method,
        user_agent=user_agent,
        ip_address=ip_address
    )
    
    # Record metrics
    metrics_collector.record_request_start(request_id)
    
    try:
        # Process request
        response = await call_next(request)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Determine success
        success = 200 <= response.status_code < 400
        
        # Log request completion
        performance_logger.log_request_end(
            request_id=request_id,
            status_code=response.status_code,
            processing_time=processing_time,
            response_size=None  # Could be calculated if needed
        )
        
        # Record metrics
        metrics_collector.record_request_end(request_id, processing_time, success)
        
        # Add correlation ID to response headers
        response.headers["X-Correlation-ID"] = correlation_id
        
        return response
        
    except Exception as e:
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Log error
        logger.error(f"Request failed: {str(e)}", exc_info=True)
        
        # Record metrics
        metrics_collector.record_request_end(request_id, processing_time, False)
        metrics_collector.record_error("request_processing_error", str(request.url.path))
        
        # Re-raise the exception
        raise

# Custom exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors with detailed responses"""
    request_id = str(uuid.uuid4())
    
    # Extract validation errors
    validation_errors = []
    for error in exc.errors():
        validation_errors.append({
            "field": ".".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "invalid_value": error.get("input")
        })
    
    error_response = create_validation_error_response(
        error_code="REQUEST_VALIDATION_FAILED",
        message="Request validation failed. Please check your input data.",
        validation_errors=validation_errors,
        suggestions=[
            "Ensure all required fields are provided",
            "Check data types and formats match the API specification",
            "Verify that URLs are valid and accessible",
            "Ensure questions are not empty and within length limits"
        ],
        request_id=request_id
    )
    
    logger.warning(f"Request validation failed for {request.url}: {validation_errors}")
    
    return JSONResponse(
        status_code=422,
        content=error_response
    )

@app.exception_handler(ValidationError)
async def pydantic_validation_exception_handler(request: Request, exc: ValidationError):
    """Handle Pydantic validation errors"""
    request_id = str(uuid.uuid4())
    
    validation_errors = []
    for error in exc.errors():
        validation_errors.append({
            "field": ".".join(str(loc) for loc in error["loc"]),
            "message": error["msg"],
            "invalid_value": error.get("input")
        })
    
    error_response = create_validation_error_response(
        error_code="DATA_VALIDATION_FAILED",
        message="Data validation failed",
        validation_errors=validation_errors,
        request_id=request_id
    )
    
    return JSONResponse(
        status_code=400,
        content=error_response
    )

# Include API router
app.include_router(
    api_router,
    prefix=settings.API_V1_STR,
    dependencies=[Depends(verify_token)]
)

@app.get("/")
async def root():
    """Root endpoint with system information"""
    return {
        "message": "LLM-Powered Intelligent Query-Retrieval System",
        "version": "1.0.0",
        "status": "active",
        "docs": "/docs",
        "api_version": settings.API_V1_STR
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "System is operational"}

@app.on_event("startup")
async def startup_event():
    """Application startup event"""
    logger.info("Starting LLM-Powered Query-Retrieval System")
    
    # Start system monitoring
    await system_monitor.start_monitoring()
    
    # Run initial health checks
    try:
        await health_checker.run_all_health_checks()
        logger.info("Initial health checks completed")
    except Exception as e:
        logger.warning(f"Initial health checks failed: {str(e)}")
    
    logger.info("Application startup completed")

@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event"""
    logger.info("Shutting down LLM-Powered Query-Retrieval System")
    
    # Stop system monitoring
    await system_monitor.stop_monitoring()
    
    logger.info("Application shutdown completed")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )
