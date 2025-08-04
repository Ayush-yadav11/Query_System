"""
SQLAlchemy database models
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, Float, JSON, Boolean
from sqlalchemy.sql import func
from sqlalchemy.types import TypeDecorator, CHAR
from sqlalchemy.dialects.postgresql import UUID as PostgresUUID
import uuid

from ..core.database import Base

class UUID(TypeDecorator):
    """Platform-independent UUID type.
    Uses PostgreSQL's UUID type, otherwise uses CHAR(36), storing as stringified hex values.
    """
    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == 'postgresql':
            return dialect.type_descriptor(PostgresUUID())
        else:
            return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        elif dialect.name == 'postgresql':
            return str(value)
        else:
            if not isinstance(value, uuid.UUID):
                return str(uuid.UUID(value))
            else:
                return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        else:
            if not isinstance(value, uuid.UUID):
                return uuid.UUID(value)
            return value

class Document(Base):
    """Document model for storing document metadata"""
    __tablename__ = "documents"
    
    id = Column(UUID(), primary_key=True, default=uuid.uuid4)
    title = Column(String(255), nullable=False)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # pdf, docx, eml
    file_size = Column(Integer, nullable=False)
    file_path = Column(String(512), nullable=True)  # Local file path if stored
    blob_url = Column(String(1024), nullable=True)  # External blob URL
    category = Column(String(50), nullable=True)  # insurance, legal, hr, compliance
    description = Column(Text, nullable=True)
    upload_timestamp = Column(DateTime(timezone=True), server_default=func.now())
    processed = Column(Boolean, default=False)
    chunk_count = Column(Integer, default=0)
    embedding_count = Column(Integer, default=0)
    doc_metadata = Column(JSON, nullable=True)

class DocumentChunk(Base):
    """Document chunk model for storing text chunks"""
    __tablename__ = "document_chunks"
    
    id = Column(UUID(), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False)  # SHA256 hash for deduplication
    page_number = Column(Integer, nullable=True)
    section_title = Column(String(255), nullable=True)
    word_count = Column(Integer, nullable=False)
    char_count = Column(Integer, nullable=False)
    created_timestamp = Column(DateTime(timezone=True), server_default=func.now())
    chunk_metadata = Column(JSON, nullable=True)

class VectorEmbedding(Base):
    """Vector embedding model for storing document embeddings"""
    __tablename__ = "vector_embeddings"
    
    id = Column(UUID(), primary_key=True, default=uuid.uuid4)
    chunk_id = Column(UUID(), nullable=False)
    document_id = Column(UUID(), nullable=False)
    embedding_vector = Column(JSON, nullable=False)  # Store as JSON array
    embedding_model = Column(String(100), nullable=False)
    vector_dimension = Column(Integer, nullable=False)
    created_timestamp = Column(DateTime(timezone=True), server_default=func.now())

class QueryLog(Base):
    """Query log model for tracking queries and responses"""
    __tablename__ = "query_logs"
    
    id = Column(UUID(), primary_key=True, default=uuid.uuid4)
    query_text = Column(Text, nullable=False)
    document_id = Column(UUID(), nullable=True)
    response_text = Column(Text, nullable=True)
    confidence_score = Column(Float, nullable=True)
    processing_time = Column(Float, nullable=True)  # in seconds
    source_chunks = Column(JSON, nullable=True)  # Array of chunk IDs
    model_used = Column(String(100), nullable=True)
    success = Column(Boolean, default=True)
    error_message = Column(Text, nullable=True)
    created_timestamp = Column(DateTime(timezone=True), server_default=func.now())
    query_metadata = Column(JSON, nullable=True)
