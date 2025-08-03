"""
Pydantic models for API requests and responses
"""

from pydantic import BaseModel, Field, HttpUrl
from typing import List, Optional, Dict, Any
from datetime import datetime

class QuestionRequest(BaseModel):
    """Model for individual question in the request"""
    question: str = Field(..., description="The question to be answered")

class HackRXRequest(BaseModel):
    """Model for HackRX API request"""
    documents: str = Field(..., description="URL to the document blob")
    questions: List[str] = Field(..., description="List of questions to answer")

class HackRXResponse(BaseModel):
    """Model for HackRX API response"""
    answers: List[str] = Field(..., description="List of answers corresponding to questions")

class DocumentUploadRequest(BaseModel):
    """Model for document upload request"""
    title: Optional[str] = Field(None, description="Document title")
    description: Optional[str] = Field(None, description="Document description")
    category: Optional[str] = Field(None, description="Document category (insurance, legal, hr, compliance)")

class DocumentUploadResponse(BaseModel):
    """Model for document upload response"""
    document_id: str = Field(..., description="Unique document identifier")
    message: str = Field(..., description="Upload status message")
    chunks_created: int = Field(..., description="Number of text chunks created")
    embeddings_created: int = Field(..., description="Number of embeddings created")

class DocumentSearchRequest(BaseModel):
    """Model for document search request"""
    query: str = Field(..., description="Search query")
    top_k: Optional[int] = Field(10, description="Number of top results to return")
    threshold: Optional[float] = Field(0.7, description="Similarity threshold")

class DocumentChunk(BaseModel):
    """Model for document chunk"""
    chunk_id: str = Field(..., description="Unique chunk identifier")
    content: str = Field(..., description="Text content of the chunk")
    similarity_score: float = Field(..., description="Similarity score to query")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

class DocumentSearchResponse(BaseModel):
    """Model for document search response"""
    query: str = Field(..., description="Original search query")
    chunks: List[DocumentChunk] = Field(..., description="Retrieved document chunks")
    total_results: int = Field(..., description="Total number of results found")

class AnswerWithExplanation(BaseModel):
    """Model for answer with explanation and sources"""
    question: str = Field(..., description="Original question")
    answer: str = Field(..., description="Generated answer")
    confidence_score: float = Field(..., description="Confidence score (0-1)")
    source_chunks: List[DocumentChunk] = Field(..., description="Source chunks used for answer")
    reasoning: str = Field(..., description="Explanation of decision process")
    clause_references: List[str] = Field(default_factory=list, description="Specific clause references")

class DetailedQueryResponse(BaseModel):
    """Model for detailed query response with explanations"""
    query_id: str = Field(..., description="Unique query identifier")
    answers: List[AnswerWithExplanation] = Field(..., description="Detailed answers with explanations")
    processing_time: float = Field(..., description="Total processing time in seconds")
    document_id: Optional[str] = Field(None, description="Source document identifier")

class ErrorResponse(BaseModel):
    """Model for error responses"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error details")

class HealthResponse(BaseModel):
    """Model for health check response"""
    status: str = Field(..., description="System status")
    message: str = Field(..., description="Status message")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")
    version: str = Field(..., description="API version")

class DocumentInfo(BaseModel):
    """Model for document information"""
    document_id: str = Field(..., description="Unique document identifier")
    title: str = Field(..., description="Document title")
    filename: str = Field(..., description="Original filename")
    category: Optional[str] = Field(None, description="Document category")
    file_type: str = Field(..., description="File type (pdf, docx, eml)")
    file_size: int = Field(..., description="File size in bytes")
    upload_timestamp: datetime = Field(..., description="Upload timestamp")
    chunk_count: int = Field(..., description="Number of text chunks")
    embedding_count: int = Field(..., description="Number of embeddings")

class DocumentListResponse(BaseModel):
    """Model for document list response"""
    documents: List[DocumentInfo] = Field(..., description="List of documents")
    total_count: int = Field(..., description="Total number of documents")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Page size")
