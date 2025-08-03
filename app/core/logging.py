"""
Enhanced logging configuration with structured logging and correlation IDs
"""

import logging
import sys
import json
import time
import uuid
from typing import Any, Dict, Optional
from contextvars import ContextVar
from datetime import datetime

from .config import settings

# Context variable for correlation ID
correlation_id: ContextVar[Optional[str]] = ContextVar('correlation_id', default=None)

class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured JSON logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        # Create base log entry
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add correlation ID if available
        corr_id = correlation_id.get()
        if corr_id:
            log_entry["correlation_id"] = corr_id
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname', 
                          'filename', 'module', 'lineno', 'funcName', 'created', 
                          'msecs', 'relativeCreated', 'thread', 'threadName', 
                          'processName', 'process', 'getMessage', 'exc_info', 
                          'exc_text', 'stack_info']:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str)

class CorrelationFilter(logging.Filter):
    """Filter to add correlation ID to log records"""
    
    def filter(self, record: logging.LogRecord) -> bool:
        corr_id = correlation_id.get()
        if corr_id:
            record.correlation_id = corr_id
        return True

class PerformanceLogger:
    """Logger for performance metrics and timing"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def log_request_start(self, request_id: str, endpoint: str, method: str, 
                         user_agent: Optional[str] = None, ip_address: Optional[str] = None):
        """Log request start"""
        self.logger.info(
            "Request started",
            extra={
                "event_type": "request_start",
                "request_id": request_id,
                "endpoint": endpoint,
                "method": method,
                "user_agent": user_agent,
                "ip_address": ip_address,
                "timestamp": time.time()
            }
        )
    
    def log_request_end(self, request_id: str, status_code: int, processing_time: float,
                       response_size: Optional[int] = None):
        """Log request completion"""
        self.logger.info(
            "Request completed",
            extra={
                "event_type": "request_end",
                "request_id": request_id,
                "status_code": status_code,
                "processing_time": processing_time,
                "response_size": response_size,
                "timestamp": time.time()
            }
        )
    
    def log_operation_timing(self, operation_name: str, duration: float, 
                           success: bool, request_id: Optional[str] = None,
                           additional_metrics: Optional[Dict[str, Any]] = None):
        """Log operation timing and success"""
        extra_data = {
            "event_type": "operation_timing",
            "operation_name": operation_name,
            "duration": duration,
            "success": success,
            "timestamp": time.time()
        }
        
        if request_id:
            extra_data["request_id"] = request_id
        
        if additional_metrics:
            extra_data.update(additional_metrics)
        
        self.logger.info(
            f"Operation {operation_name} {'completed' if success else 'failed'} in {duration:.3f}s",
            extra=extra_data
        )
    
    def log_token_usage(self, operation_type: str, model: str, prompt_tokens: int,
                       completion_tokens: int, total_tokens: int, estimated_cost: float,
                       request_id: Optional[str] = None):
        """Log token usage for cost monitoring"""
        self.logger.info(
            f"Token usage: {total_tokens} tokens (${estimated_cost:.4f})",
            extra={
                "event_type": "token_usage",
                "operation_type": operation_type,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "estimated_cost": estimated_cost,
                "request_id": request_id,
                "timestamp": time.time()
            }
        )
    
    def log_error_recovery(self, operation_name: str, error_type: str, 
                          recovery_strategy: str, attempts: int, success: bool,
                          request_id: Optional[str] = None):
        """Log error recovery attempts"""
        self.logger.warning(
            f"Error recovery for {operation_name}: {recovery_strategy} after {attempts} attempts",
            extra={
                "event_type": "error_recovery",
                "operation_name": operation_name,
                "error_type": error_type,
                "recovery_strategy": recovery_strategy,
                "attempts": attempts,
                "success": success,
                "request_id": request_id,
                "timestamp": time.time()
            }
        )

def setup_logging() -> logging.Logger:
    """
    Setup enhanced application logging configuration
    """
    # Create logger
    logger = logging.getLogger(settings.PROJECT_NAME)
    logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    
    # Use structured formatter in production, simple formatter in debug
    if settings.DEBUG:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    else:
        formatter = StructuredFormatter()
    
    console_handler.setFormatter(formatter)
    
    # Add correlation filter
    correlation_filter = CorrelationFilter()
    console_handler.addFilter(correlation_filter)
    
    # Add handler to logger
    logger.addHandler(console_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger

def set_correlation_id(corr_id: str):
    """Set correlation ID for current context"""
    correlation_id.set(corr_id)

def get_correlation_id() -> Optional[str]:
    """Get current correlation ID"""
    return correlation_id.get()

def generate_correlation_id() -> str:
    """Generate a new correlation ID"""
    return str(uuid.uuid4())

# Global logger instances
logger = setup_logging()
performance_logger = PerformanceLogger(logger)
