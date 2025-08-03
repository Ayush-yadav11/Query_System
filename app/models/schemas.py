"""
Pydantic models for API requests and responses
"""

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator
from typing import List, Optional, Dict, Any
from datetime import datetime
import re
import urllib.parse

class QuestionRequest(BaseModel):
    """Model for individual question in the request"""
    question: str = Field(..., description="The question to be answered")

class HackRXRequest(BaseModel):
    """Model for HackRX API request with comprehensive validation"""
    documents: str = Field(
        ..., 
        description="URL to the document blob",
        min_length=1,
        max_length=2048
    )
    questions: List[str] = Field(
        ..., 
        description="List of questions to answer",
        min_items=1,
        max_items=50
    )

    @field_validator('documents')
    @classmethod
    def validate_document_url(cls, v):
        """Validate document URL format and accessibility"""
        if not v or not v.strip():
            raise ValueError("Document URL cannot be empty")
        
        v = v.strip()
        
        # Basic URL format validation
        try:
            parsed = urllib.parse.urlparse(v)
            if not all([parsed.scheme, parsed.netloc]):
                raise ValueError("Invalid URL format. URL must include scheme (http/https) and domain")
        except Exception:
            raise ValueError("Invalid URL format")
        
        # Check for supported schemes
        if parsed.scheme.lower() not in ['http', 'https']:
            raise ValueError("URL must use HTTP or HTTPS protocol")
        
        # Check for suspicious patterns that might indicate security issues
        suspicious_patterns = [
            r'javascript:',
            r'data:',
            r'file:',
            r'ftp:',
            r'<script',
            r'javascript',
            r'vbscript',
            r'onload',
            r'onerror'
        ]
        
        url_lower = v.lower()
        for pattern in suspicious_patterns:
            if re.search(pattern, url_lower):
                raise ValueError(f"URL contains potentially unsafe content: {pattern}")
        
        # Validate file extension if present in URL path
        path = parsed.path.lower()
        if path and '.' in path:
            extension = path.split('.')[-1]
            allowed_extensions = ['pdf', 'docx', 'doc', 'eml', 'txt']
            if extension not in allowed_extensions:
                raise ValueError(f"Unsupported file extension: {extension}. Supported formats: {', '.join(allowed_extensions)}")
        
        return v

    @field_validator('questions')
    @classmethod
    def validate_questions(cls, v):
        """Validate questions list"""
        if not v:
            raise ValueError("At least one question is required")
        
        validated_questions = []
        for i, question in enumerate(v):
            if not question or not question.strip():
                raise ValueError(f"Question {i+1} cannot be empty")
            
            question = question.strip()
            
            # Length validation
            if len(question) < 3:
                raise ValueError(f"Question {i+1} is too short (minimum 3 characters)")
            if len(question) > 1000:
                raise ValueError(f"Question {i+1} is too long (maximum 1000 characters)")
            
            # Basic content validation
            if not re.search(r'[a-zA-Z]', question):
                raise ValueError(f"Question {i+1} must contain at least one letter")
            
            # Check for potentially malicious content
            suspicious_patterns = [
                r'<script',
                r'javascript:',
                r'<iframe',
                r'<object',
                r'<embed',
                r'eval\(',
                r'exec\('
            ]
            
            question_lower = question.lower()
            for pattern in suspicious_patterns:
                if re.search(pattern, question_lower):
                    raise ValueError(f"Question {i+1} contains potentially unsafe content")
            
            validated_questions.append(question)
        
        return validated_questions

    @model_validator(mode='after')
    def validate_request(self):
        """Additional request-level validation"""
        questions = self.questions
        
        # Check for duplicate questions
        if len(questions) != len(set(q.lower().strip() for q in questions)):
            raise ValueError("Duplicate questions are not allowed")
        
        return self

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

class TokenUsageInfo(BaseModel):
    """Model for token usage information"""
    prompt_tokens: int = Field(..., description="Number of prompt tokens used")
    completion_tokens: int = Field(..., description="Number of completion tokens used")
    total_tokens: int = Field(..., description="Total tokens used")
    estimated_cost: float = Field(..., description="Estimated cost in USD")
    model: str = Field(..., description="Model used for the operation")
    operation_type: str = Field(..., description="Type of operation (embedding, completion, etc.)")

class OptimizationMetadata(BaseModel):
    """Model for optimization metadata"""
    original_chunks_count: int = Field(..., description="Original number of context chunks")
    optimized_chunks_count: int = Field(..., description="Number of chunks after optimization")
    chunks_removed: int = Field(..., description="Number of chunks removed during optimization")
    max_context_tokens: int = Field(..., description="Maximum context tokens allowed")
    truncated_chunks: int = Field(..., description="Number of chunks that were truncated")
    tokens_saved: Optional[int] = Field(None, description="Number of tokens saved through optimization")

class AnswerWithExplanation(BaseModel):
    """Model for answer with explanation and sources"""
    question: str = Field(..., description="Original question")
    answer: str = Field(..., description="Generated answer")
    confidence_score: float = Field(..., description="Confidence score (0-1)")
    source_chunks: List[DocumentChunk] = Field(..., description="Source chunks used for answer")
    reasoning: str = Field(..., description="Explanation of decision process")
    clause_references: List[str] = Field(default_factory=list, description="Specific clause references")
    token_usage: Optional[TokenUsageInfo] = Field(None, description="Token usage information")
    optimization_metadata: Optional[OptimizationMetadata] = Field(None, description="Context optimization metadata")

class DetailedQueryResponse(BaseModel):
    """Model for detailed query response with explanations"""
    query_id: str = Field(..., description="Unique query identifier")
    answers: List[AnswerWithExplanation] = Field(..., description="Detailed answers with explanations")
    processing_time: float = Field(..., description="Total processing time in seconds")
    document_id: Optional[str] = Field(None, description="Source document identifier")

class ValidationError(BaseModel):
    """Model for individual validation errors"""
    field: str = Field(..., description="Field that failed validation")
    message: str = Field(..., description="Validation error message")
    invalid_value: Optional[Any] = Field(None, description="The invalid value that caused the error")

class DetailedErrorResponse(BaseModel):
    """Enhanced model for detailed error responses"""
    error_code: str = Field(..., description="Specific error code for programmatic handling")
    error_type: str = Field(..., description="Category of error (validation, processing, system)")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional error context")
    validation_errors: Optional[List[ValidationError]] = Field(None, description="Detailed validation errors")
    suggestions: Optional[List[str]] = Field(None, description="Actionable suggestions to fix the error")
    retry_after: Optional[int] = Field(None, description="Seconds to wait before retrying (for rate limiting)")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request ID for tracking")

class ErrorResponse(BaseModel):
    """Model for basic error responses (backward compatibility)"""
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
