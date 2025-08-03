"""
Application configuration settings
"""

from pydantic_settings import BaseSettings
from typing import Optional
import os

class Settings(BaseSettings):
    """Application settings"""
    
    # Project Information
    PROJECT_NAME: str = "LLM-Powered Query Retrieval System"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    DEBUG: bool = True
    
    # OpenAI Configuration
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4-turbo-preview"
    
    # Pinecone Configuration
    PINECONE_API_KEY: str
    PINECONE_ENVIRONMENT: str
    PINECONE_INDEX_NAME: str = "document-search"
    
    # Database Configuration
    DATABASE_URL: str
    
    # Security
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    HACKRX_TOKEN: str
    
    # Document Processing
    MAX_FILE_SIZE: int = 50000000  # 50MB
    ALLOWED_EXTENSIONS: str = "pdf,docx,eml"
    
    # Vector Database
    VECTOR_DIMENSION: int = 1536
    TOP_K_RESULTS: int = 10
    SIMILARITY_THRESHOLD: float = 0.7
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = "text-embedding-ada-002"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Token Budget Configuration
    TOKEN_DAILY_LIMIT: int = 100000  # Daily token limit
    TOKEN_HOURLY_LIMIT: int = 10000  # Hourly token limit
    TOKEN_MONITORING_ENABLED: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()
