"""
Logging configuration
"""

import logging
import sys
from typing import Any
from .config import settings

def setup_logging() -> logging.Logger:
    """
    Setup application logging configuration
    """
    # Create logger
    logger = logging.getLogger(settings.PROJECT_NAME)
    logger.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if settings.DEBUG else logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    
    # Add handler to logger
    if not logger.handlers:
        logger.addHandler(console_handler)
    
    return logger

# Global logger instance
logger = setup_logging()
