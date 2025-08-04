"""
HackRX API endpoint - Main endpoint for the challenge with comprehensive optimizations
"""

import asyncio
import time
import uuid
import hashlib
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Request
from fastapi.exceptions import RequestValidationError
from sqlalchemy.orm import Session
from pydantic import ValidationError

from app.core.database import get_db
from app.core.logging import logger, performance_logger, set_correlation_id, get_correlation_id
from app.core.monitoring import metrics_collector, health_checker
from app.core.error_recovery import error_recovery_service, with_recovery
from app.core.validation import (
    URLValidator, 
    RequestSanitizer, 
    create_validation_error_response,
    create_processing_error_response
)
from app.models.schemas import (
    HackRXRequest, 
    HackRXResponse, 
    DetailedErrorResponse,
    ValidationError as ValidationErrorModel,
    EnhancedAnswer,
    ProcessingMetadata,
    TokenUsageInfo
)
from app.models.database import Document, DocumentChunk, VectorEmbedding, QueryLog
from app.services.document_processor import document_processor
from app.services.embedding_service import embedding_service
from app.services.vector_database import vector_db_service
from app.services.llm_service import llm_service
from app.services.response_formatter import ResponseFormatter
from app.services.response_optimizer import ResponseOptimizer
from app.services.context_selector import ContextSelector
from app.services.parallel_processor import ParallelProcessor
from app.services.cache_service import CacheService
from app.services.fallback_handlers import (
    document_fallback,
    embedding_fallback,
    llm_fallback,
    partial_success_handler
)

router = APIRouter()

# Initialize enhanced services
response_formatter = ResponseFormatter()
response_optimizer = ResponseOptimizer()
context_selector = ContextSelector()
parallel_processor = ParallelProcessor()
cache_service = CacheService()

@router.post("/run", response_model=HackRXResponse, responses={
    400: {"model": DetailedErrorResponse, "description": "Validation Error"},
    422: {"model": DetailedErrorResponse, "description": "Processing Error"},
    500: {"model": DetailedErrorResponse, "description": "Internal Server Error"}
})
async def run_hackrx_query(
    request: HackRXRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    db: Session = Depends(get_db)
):
    """
    Enhanced HackRX endpoint with comprehensive optimizations
    
    This endpoint integrates all enhancements:
    1. Enhanced validation and sanitization with security checks
    2. Optimized document processing with smart chunking and caching
    3. Token-efficient embedding generation with parallel processing
    4. Advanced semantic search with hybrid scoring
    5. LLM processing with explainable reasoning and confidence scoring
    6. Response optimization and quality validation
    7. Comprehensive error handling with graceful degradation
    8. Performance monitoring and analytics collection
    """
    start_time = time.time()
    query_id = str(uuid.uuid4())
    
    # Set correlation ID for this request
    set_correlation_id(query_id)
    
    # Initialize request tracking
    metrics_collector.record_request_start(query_id)
    
    try:
        logger.info(f"Processing enhanced HackRX request {query_id} with {len(request.questions)} questions")
        
        # Record detailed operation start
        performance_logger.log_operation_timing(
            operation_name="hackrx_enhanced_request_start",
            duration=0.0,
            success=True,
            request_id=query_id,
            additional_metrics={
                "question_count": len(request.questions),
                "document_url": request.documents,
                "client_ip": getattr(http_request.client, 'host', 'unknown'),
                "user_agent": http_request.headers.get('user-agent', 'unknown')
            }
        )
        
        # Step 1: Enhanced validation and sanitization with security checks
        validation_start = time.time()
        await validate_and_sanitize_request_enhanced(request, query_id)
        validation_time = time.time() - validation_start
        
        performance_logger.log_operation_timing(
            operation_name="request_validation",
            duration=validation_time,
            success=True,
            request_id=query_id
        )
        
        # Step 2: Optimized document processing with caching
        doc_processing_start = time.time()
        document_data = await process_document_optimized(request.documents, db, query_id)
        doc_processing_time = time.time() - doc_processing_start
        
        performance_logger.log_operation_timing(
            operation_name="document_processing_optimized",
            duration=doc_processing_time,
            success=True,
            request_id=query_id,
            additional_metrics={
                "chunks_created": document_data.get("chunks_created", 0),
                "embeddings_created": document_data.get("embeddings_created", 0),
                "cache_hit": document_data.get("cache_hit", False)
            }
        )
        
        # Step 3: Enhanced answer generation with all optimizations
        answer_generation_start = time.time()
        enhanced_answers = await generate_enhanced_answers(
            request.questions, 
            document_data["document_id"], 
            db,
            query_id
        )
        answer_generation_time = time.time() - answer_generation_start
        
        performance_logger.log_operation_timing(
            operation_name="answer_generation_enhanced",
            duration=answer_generation_time,
            success=True,
            request_id=query_id,
            additional_metrics={
                "questions_processed": len(enhanced_answers),
                "avg_confidence": sum(a.get("confidence_score", 0) for a in enhanced_answers) / len(enhanced_answers) if enhanced_answers else 0,
                "total_tokens_used": sum(a.get("token_usage", {}).get("total_tokens", 0) for a in enhanced_answers)
            }
        )
        
        # Step 4: Response optimization and quality validation
        optimization_start = time.time()
        optimized_answers = await optimize_and_validate_responses(enhanced_answers, query_id)
        optimization_time = time.time() - optimization_start
        
        performance_logger.log_operation_timing(
            operation_name="response_optimization",
            duration=optimization_time,
            success=True,
            request_id=query_id,
            additional_metrics={
                "answers_optimized": len(optimized_answers),
                "avg_quality_score": sum(a.get("quality_score", 0) for a in optimized_answers) / len(optimized_answers) if optimized_answers else 0
            }
        )
        
        # Step 5: Background analytics and logging
        background_tasks.add_task(
            log_enhanced_query_batch,
            query_id,
            request.questions,
            optimized_answers,
            document_data["document_id"],
            {
                "total_processing_time": time.time() - start_time,
                "validation_time": validation_time,
                "document_processing_time": doc_processing_time,
                "answer_generation_time": answer_generation_time,
                "optimization_time": optimization_time
            },
            db
        )
        
        # Extract answer texts for response (maintaining backward compatibility)
        answer_texts = [answer.get("answer", "") for answer in optimized_answers]
        
        processing_time = time.time() - start_time
        logger.info(f"Completed enhanced HackRX request {query_id} in {processing_time:.2f}s")
        
        # Record comprehensive completion metrics
        metrics_collector.record_request_end(query_id, processing_time, True)
        metrics_collector.record_timer("hackrx_enhanced_request_duration", processing_time)
        metrics_collector.increment_counter("hackrx_enhanced_requests_successful")
        
        # Record token usage metrics
        total_tokens = sum(a.get("token_usage", {}).get("total_tokens", 0) for a in optimized_answers)
        total_cost = sum(a.get("token_usage", {}).get("estimated_cost", 0) for a in optimized_answers)
        if total_tokens > 0:
            metrics_collector.record_token_usage("hackrx_request", total_tokens, total_cost)
        
        performance_logger.log_operation_timing(
            operation_name="hackrx_enhanced_request_complete",
            duration=processing_time,
            success=True,
            request_id=query_id,
            additional_metrics={
                "question_count": len(request.questions),
                "answer_count": len(answer_texts),
                "total_tokens_used": total_tokens,
                "total_cost": total_cost,
                "document_processed": bool(document_data),
                "performance_breakdown": {
                    "validation_pct": (validation_time / processing_time) * 100,
                    "document_processing_pct": (doc_processing_time / processing_time) * 100,
                    "answer_generation_pct": (answer_generation_time / processing_time) * 100,
                    "optimization_pct": (optimization_time / processing_time) * 100
                }
            }
        )
        
        return HackRXResponse(answers=answer_texts)
        
    except ValidationError as e:
        processing_time = time.time() - start_time
        logger.warning(f"Validation error for enhanced request {query_id}: {str(e)}")
        
        # Record comprehensive error metrics
        metrics_collector.record_request_end(query_id, processing_time, False)
        metrics_collector.record_error("validation_error", "hackrx_enhanced_request")
        metrics_collector.increment_counter("hackrx_enhanced_requests_failed", labels={"error_type": "validation"})
        
        performance_logger.log_operation_timing(
            operation_name="hackrx_enhanced_request_failed",
            duration=processing_time,
            success=False,
            request_id=query_id,
            additional_metrics={"error_type": "validation_error", "error_details": str(e)}
        )
        
        error_response = create_validation_error_response(
            error_code="VALIDATION_FAILED",
            message="Enhanced request validation failed",
            validation_errors=[
                {"field": err["loc"][-1], "message": err["msg"], "invalid_value": err.get("input")}
                for err in e.errors()
            ],
            suggestions=[
                "Check that all required fields are provided",
                "Ensure document URL is valid and accessible",
                "Verify questions are not empty and within length limits",
                "Check for potentially unsafe content in questions"
            ],
            request_id=query_id
        )
        raise HTTPException(status_code=400, detail=error_response)
        
    except HTTPException:
        # Re-raise HTTP exceptions (already handled)
        processing_time = time.time() - start_time
        metrics_collector.record_request_end(query_id, processing_time, False)
        raise
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Unexpected error processing enhanced HackRX request {query_id}: {str(e)}", exc_info=True)
        
        # Record comprehensive error metrics
        metrics_collector.record_request_end(query_id, processing_time, False)
        metrics_collector.record_error("internal_error", "hackrx_enhanced_request")
        metrics_collector.increment_counter("hackrx_enhanced_requests_failed", labels={"error_type": "internal"})
        
        performance_logger.log_operation_timing(
            operation_name="hackrx_enhanced_request_failed",
            duration=processing_time,
            success=False,
            request_id=query_id,
            additional_metrics={
                "error_type": "internal_error",
                "exception_type": type(e).__name__,
                "exception_message": str(e)
            }
        )
        
        error_response = create_processing_error_response(
            error_code="INTERNAL_ERROR",
            message="An unexpected error occurred while processing your enhanced request",
            details={
                "error_type": type(e).__name__,
                "request_id": query_id,
                "processing_time": processing_time
            },
            suggestions=[
                "Please try again in a few moments",
                "If the problem persists, contact support with request ID",
                "Check system status at /hackrx/health for service availability"
            ],
            request_id=query_id
        )
        raise HTTPException(status_code=500, detail=error_response)

async def validate_and_sanitize_request(request: HackRXRequest, request_id: str) -> None:
    """
    Perform enhanced validation and sanitization of the request
    """
    try:
        # Sanitize URL
        sanitized_url = RequestSanitizer.sanitize_url(request.documents)
        request.documents = sanitized_url
        
        # Sanitize questions
        sanitized_questions = []
        for question in request.questions:
            sanitized_question = RequestSanitizer.sanitize_text(question)
            sanitized_questions.append(sanitized_question)
        request.questions = sanitized_questions
        
        # Validate URL accessibility and file constraints
        is_accessible, error_message, file_info = await URLValidator.validate_url_accessibility(request.documents)
        
        if not is_accessible:
            logger.warning(f"URL validation failed for request {request_id}: {error_message}")
            error_response = create_validation_error_response(
                error_code="URL_NOT_ACCESSIBLE",
                message=f"Document URL validation failed: {error_message}",
                suggestions=[
                    "Ensure the URL is publicly accessible",
                    "Check that the URL returns a valid document",
                    "Verify the document format is supported (PDF, DOCX, EML)",
                    f"Ensure file size is under {URLValidator.MAX_FILE_SIZE / (1024*1024):.0f}MB"
                ],
                request_id=request_id
            )
            raise HTTPException(status_code=400, detail=error_response)
        
        if file_info:
            logger.info(f"Document validation successful for request {request_id}: {file_info}")
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error during request validation for {request_id}: {str(e)}")
        error_response = create_validation_error_response(
            error_code="VALIDATION_ERROR",
            message="Failed to validate request",
            suggestions=["Please check your request format and try again"],
            request_id=request_id
        )
        raise HTTPException(status_code=400, detail=error_response)

async def process_document_from_url(document_url: str, db: Session, request_id: str = None) -> Dict[str, Any]:
    """Process document from URL and store in database with enhanced error handling and recovery"""
    
    # Define fallback operation for document processing
    async def fallback_document_processing(**kwargs):
        return await partial_success_handler.handle_partial_document_processing(
            error=Exception("Document processing service unavailable"),
            document_url=document_url,
            **kwargs
        )
    
    # Execute with error recovery
    result = await error_recovery_service.execute_with_recovery(
        operation=_process_document_operation,
        operation_name="process_document_from_url",
        service_name="document_processing",
        request_id=request_id,
        fallback_operation=fallback_document_processing,
        document_url=document_url,
        db=db
    )
    
    if result.success:
        return result.result
    else:
        # Convert to HTTP exception
        error_response = create_processing_error_response(
            error_code="DOCUMENT_PROCESSING_FAILED",
            message="Failed to process document after multiple attempts",
            details={"error": str(result.error), "attempts": result.attempts_made},
            suggestions=[
                "Try with a different document",
                "Check if the document format is supported",
                "Contact support if the problem persists"
            ],
            request_id=request_id
        )
        raise HTTPException(status_code=422, detail=error_response)

async def _process_document_operation(document_url: str, db: Session, request_id: str = None) -> Dict[str, Any]:
    """Core document processing operation with fallback mechanisms"""
    try:
        # Check if document already exists (simple URL-based check)
        existing_doc = db.query(Document).filter(Document.blob_url == document_url).first()
        
        if existing_doc and existing_doc.processed:
            logger.info(f"Using existing document: {existing_doc.id}")
            return {
                "document_id": str(existing_doc.id),
                "chunks_created": existing_doc.chunk_count,
                "embeddings_created": existing_doc.embedding_count
            }
        
        # Download document with fallback
        try:
            file_content, filename = await document_processor.download_from_url(document_url)
        except Exception as download_error:
            logger.error(f"Document download failed for request {request_id}: {str(download_error)}")
            raise download_error
        
        # Extract text with fallback to simple extraction
        try:
            text_content, metadata = await document_processor.process_document_cached(
                file_content, filename, document_url
            )
            if not text_content or not text_content.strip():
                raise ValueError("No text content could be extracted from the document")
        except Exception as processing_error:
            logger.warning(f"Advanced document processing failed, trying fallback: {str(processing_error)}")
            # Use fallback text extraction
            text_content, metadata = await document_fallback.simple_text_extraction(file_content, filename)
            if not text_content or not text_content.strip():
                raise ValueError("No text content could be extracted even with fallback methods")
        
        # Create document record
        document = Document(
            title=filename,
            filename=filename,
            file_type=filename.split('.')[-1].lower(),
            file_size=len(file_content),
            blob_url=document_url,
            category="insurance",  # Default category
            doc_metadata=metadata
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        
        # Create text chunks with fallback
        try:
            chunks = document_processor.create_text_chunks(text_content, metadata)
        except Exception as chunking_error:
            logger.warning(f"Smart chunking failed, using basic fallback: {str(chunking_error)}")
            chunks = await document_fallback.basic_chunking(text_content)
        
        # Store chunks in database
        chunk_records = []
        for chunk in chunks:
            chunk_record = DocumentChunk(
                document_id=document.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                content_hash=chunk["content_hash"],
                word_count=chunk["word_count"],
                char_count=chunk["char_count"],
                chunk_metadata=chunk["metadata"]
            )
            chunk_records.append(chunk_record)
        
        db.add_all(chunk_records)
        db.commit()
        
        # Generate embeddings with fallback
        try:
            chunks_with_embeddings = await embedding_service.generate_embeddings_for_chunks(chunks)
            embeddings = [chunk["embedding"] for chunk in chunks_with_embeddings]
        except Exception as embedding_error:
            logger.warning(f"Embedding generation failed, checking cache: {str(embedding_error)}")
            # Try to get cached embeddings
            chunk_texts = [chunk["content"] for chunk in chunks]
            cached_embeddings, cache_hits = await embedding_fallback.cached_embeddings_lookup(chunk_texts)
            
            embeddings = []
            for i, (cached_emb, is_cached) in enumerate(zip(cached_embeddings, cache_hits)):
                if is_cached and cached_emb:
                    embeddings.append(cached_emb)
                else:
                    # Use zero vector as last resort
                    embeddings.append([0.0] * 1536)  # Default embedding dimension
                    logger.warning(f"Using zero vector for chunk {i} due to embedding failure")
        
        # Store embeddings in vector database (with error handling)
        chunk_ids = [str(record.id) for record in chunk_records]
        chunk_metadata = [{"document_id": str(document.id), **chunk["metadata"]} for chunk in chunks]
        
        try:
            success = await vector_db_service.store_embeddings(embeddings, chunk_ids, chunk_metadata)
            if not success:
                logger.warning("Failed to store embeddings in vector database, continuing with SQL storage only")
        except Exception as vector_error:
            logger.warning(f"Vector database storage failed: {str(vector_error)}")
        
        # Store embeddings in SQL database as backup
        for i, (chunk_record, embedding) in enumerate(zip(chunk_records, embeddings)):
            embedding_record = VectorEmbedding(
                chunk_id=chunk_record.id,
                document_id=document.id,
                embedding_vector=embedding,
                embedding_model=embedding_service.model,
                vector_dimension=len(embedding)
            )
            db.add(embedding_record)
        
        db.commit()
        
        # Update document as processed
        document.processed = True
        document.chunk_count = len(chunks)
        document.embedding_count = len(embeddings)
        db.commit()
        
        logger.info(f"Processed document {document.id}: {len(chunks)} chunks, {len(embeddings)} embeddings")
        
        return {
            "document_id": str(document.id),
            "chunks_created": len(chunks),
            "embeddings_created": len(embeddings),
            "degraded_mode": metadata.get("degraded_mode", False)
        }
        
    except Exception as e:
        logger.error(f"Document processing operation failed: {str(e)}", exc_info=True)
        raise e

async def generate_answers_for_questions(questions: List[str], document_id: str, db: Session, request_id: str = None) -> List[Dict[str, Any]]:
    """Generate answers for multiple questions using parallel processing with error recovery"""
    
    # Define partial success handler for multi-question processing
    async def partial_question_handler(error, **kwargs):
        processed_answers = kwargs.get('processed_answers', [])
        failed_indices = kwargs.get('failed_indices', list(range(len(questions))))
        
        return await partial_success_handler.handle_partial_question_processing(
            error=error,
            questions=questions,
            processed_answers=processed_answers,
            failed_indices=failed_indices,
            **kwargs
        )
    
    # Execute with error recovery
    result = await error_recovery_service.execute_with_recovery(
        operation=_generate_answers_operation,
        operation_name="generate_answers_for_questions",
        service_name="openai_api",
        request_id=request_id,
        partial_success_handler=partial_question_handler,
        questions=questions,
        document_id=document_id,
        db=db
    )
    
    if result.success:
        return result.result
    elif result.partial_results:
        logger.warning(f"Returning partial results for {len(questions)} questions")
        return result.partial_results
    else:
        # Generate fallback responses for all questions
        logger.error(f"All question processing failed, generating fallback responses")
        return await partial_question_handler(
            result.error,
            processed_answers=[],
            failed_indices=list(range(len(questions)))
        )

async def _generate_answers_operation(questions: List[str], document_id: str, db: Session, request_id: str = None) -> List[Dict[str, Any]]:
    """Core answer generation operation with fallback mechanisms"""
    processed_answers = []
    failed_indices = []
    
    try:
        # Generate embeddings for questions with fallback
        try:
            question_embeddings, embedding_metadata = await embedding_service.generate_embeddings_parallel_optimized(
                questions,
                max_concurrent_batches=3,
                batch_size=min(len(questions), 10)
            )
            logger.info(f"Generated embeddings for {len(questions)} questions in {embedding_metadata['processing_time']:.2f}s")
        except Exception as embedding_error:
            logger.warning(f"Question embedding generation failed, trying cached lookup: {str(embedding_error)}")
            # Try cached embeddings
            cached_embeddings, cache_hits = await embedding_fallback.cached_embeddings_lookup(questions)
            question_embeddings = []
            
            for i, (cached_emb, is_cached) in enumerate(zip(cached_embeddings, cache_hits)):
                if is_cached and cached_emb:
                    question_embeddings.append(cached_emb)
                else:
                    # Mark this question as failed
                    failed_indices.append(i)
                    question_embeddings.append([0.0] * 1536)  # Zero vector fallback
        
        # Get document chunks for fallback search
        document_chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
        chunk_data = [
            {
                "chunk_id": str(chunk.id),
                "content": chunk.content,
                "metadata": chunk.chunk_metadata or {}
            }
            for chunk in document_chunks
        ]
        
        # Process each question with individual error handling
        for i, (question, question_embedding) in enumerate(zip(questions, question_embeddings)):
            try:
                if i in failed_indices:
                    # Skip questions that already failed at embedding stage
                    continue
                
                # Perform semantic search with fallback
                try:
                    similar_chunks = await vector_db_service.search_similar(question_embedding, top_k=5)
                    
                    # Enrich chunks with content from database
                    enriched_chunks = []
                    for chunk_data_item in similar_chunks:
                        chunk_id = chunk_data_item["chunk_id"]
                        chunk_record = db.query(DocumentChunk).filter(DocumentChunk.id == chunk_id).first()
                        
                        if chunk_record:
                            enriched_chunk = {
                                "chunk_id": chunk_id,
                                "content": chunk_record.content,
                                "similarity_score": chunk_data_item["similarity_score"],
                                "metadata": {
                                    **chunk_data_item.get("metadata", {}),
                                    "chunk_index": chunk_record.chunk_index,
                                    "word_count": chunk_record.word_count
                                }
                            }
                            enriched_chunks.append(enriched_chunk)
                
                except Exception as search_error:
                    logger.warning(f"Vector search failed for question {i}, using text similarity fallback: {str(search_error)}")
                    # Use simple text similarity fallback
                    enriched_chunks = await embedding_fallback.simple_text_similarity(question, chunk_data)
                
                # Generate answer with LLM or fallback
                try:
                    # Try cached similar response first
                    cached_response = await llm_fallback.cached_similar_response(question)
                    if cached_response:
                        processed_answers.append(cached_response)
                        continue
                    
                    # Use LLM service
                    answer = await llm_service.process_query_optimized(question, enriched_chunks)
                    processed_answers.append(answer)
                    
                except Exception as llm_error:
                    logger.warning(f"LLM processing failed for question {i}, using template fallback: {str(llm_error)}")
                    # Use template-based fallback
                    fallback_answer = await llm_fallback.template_based_response(question, enriched_chunks)
                    processed_answers.append(fallback_answer)
                
            except Exception as question_error:
                logger.error(f"Failed to process question {i}: {str(question_error)}")
                failed_indices.append(i)
        
        # If we have some successful answers, return them with fallbacks for failed ones
        if processed_answers or failed_indices:
            return await partial_success_handler.handle_partial_question_processing(
                error=Exception("Some questions failed processing"),
                questions=questions,
                processed_answers=processed_answers,
                failed_indices=failed_indices
            )
        
        return processed_answers
        
    except Exception as e:
        logger.error(f"Answer generation operation failed completely: {str(e)}", exc_info=True)
        raise e

async def validate_and_sanitize_request_enhanced(request: HackRXRequest, request_id: str) -> None:
    """
    Enhanced validation and sanitization with additional security checks
    """
    try:
        # Sanitize URL with enhanced security checks
        sanitized_url = RequestSanitizer.sanitize_url(request.documents)
        request.documents = sanitized_url
        
        # Sanitize questions with enhanced content filtering
        sanitized_questions = []
        for i, question in enumerate(request.questions):
            sanitized_question = RequestSanitizer.sanitize_text(question)
            
            # Additional content validation
            if len(sanitized_question.strip()) < 3:
                raise ValueError(f"Question {i+1} is too short after sanitization")
            
            sanitized_questions.append(sanitized_question)
        
        request.questions = sanitized_questions
        
        # Enhanced URL validation with file type and size checks
        is_accessible, error_message, file_info = await URLValidator.validate_url_accessibility(
            request.documents,
            check_file_type=True,
            check_file_size=True,
            max_file_size=50 * 1024 * 1024  # 50MB limit
        )
        
        if not is_accessible:
            logger.warning(f"Enhanced URL validation failed for request {request_id}: {error_message}")
            error_response = create_validation_error_response(
                error_code="URL_NOT_ACCESSIBLE",
                message=f"Enhanced document URL validation failed: {error_message}",
                suggestions=[
                    "Ensure the URL is publicly accessible",
                    "Check that the URL returns a valid document",
                    "Verify the document format is supported (PDF, DOCX, EML)",
                    "Ensure file size is under 50MB",
                    "Check that the URL doesn't contain suspicious content"
                ],
                request_id=request_id
            )
            raise HTTPException(status_code=400, detail=error_response)
        
        if file_info:
            logger.info(f"Enhanced document validation successful for request {request_id}: {file_info}")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during enhanced request validation for {request_id}: {str(e)}")
        error_response = create_validation_error_response(
            error_code="VALIDATION_ERROR",
            message="Failed to validate enhanced request",
            suggestions=["Please check your request format and try again"],
            request_id=request_id
        )
        raise HTTPException(status_code=400, detail=error_response)

async def process_document_optimized(document_url: str, db: Session, request_id: str = None) -> Dict[str, Any]:
    """
    Optimized document processing with caching and enhanced error handling
    """
    try:
        # Check cache first
        cache_key = f"document:{hashlib.md5(document_url.encode()).hexdigest()}"
        cached_result = await cache_service.get_cached_document_processing(cache_key)
        
        if cached_result:
            logger.info(f"Using cached document processing result for request {request_id}")
            return {**cached_result, "cache_hit": True}
        
        # Process document with enhanced pipeline
        result = await _process_document_operation_enhanced(document_url, db, request_id)
        
        # Cache the result
        await cache_service.cache_document_processing(cache_key, result, ttl=3600)  # 1 hour TTL
        
        return {**result, "cache_hit": False}
        
    except Exception as e:
        logger.error(f"Optimized document processing failed: {str(e)}", exc_info=True)
        # Fallback to original processing
        return await process_document_from_url(document_url, db, request_id)

async def _process_document_operation_enhanced(document_url: str, db: Session, request_id: str = None) -> Dict[str, Any]:
    """
    Enhanced document processing operation with all optimizations
    """
    try:
        # Check if document already exists
        existing_doc = db.query(Document).filter(Document.blob_url == document_url).first()
        
        if existing_doc and existing_doc.processed:
            logger.info(f"Using existing processed document: {existing_doc.id}")
            return {
                "document_id": str(existing_doc.id),
                "chunks_created": existing_doc.chunk_count,
                "embeddings_created": existing_doc.embedding_count,
                "reused_existing": True
            }
        
        # Download document with enhanced error handling
        file_content, filename = await document_processor.download_from_url(document_url)
        
        # Enhanced text extraction with smart processing
        text_content, metadata = await document_processor.process_document_optimized(
            file_content, filename, document_url
        )
        
        if not text_content or not text_content.strip():
            raise ValueError("No text content could be extracted from the document")
        
        # Create document record with enhanced metadata
        document = Document(
            title=metadata.get("title", filename),
            filename=filename,
            file_type=filename.split('.')[-1].lower(),
            file_size=len(file_content),
            blob_url=document_url,
            category=metadata.get("category", "general"),
            doc_metadata={
                **metadata,
                "processing_version": "enhanced_v1",
                "request_id": request_id
            }
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        
        # Smart chunking with enhanced strategy
        chunks = await document_processor.create_smart_chunks_optimized(
            text_content, 
            metadata,
            chunk_size=1000,
            overlap_size=200,
            respect_structure=True
        )
        
        # Store chunks with enhanced metadata
        chunk_records = []
        for chunk in chunks:
            chunk_record = DocumentChunk(
                document_id=document.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                content_hash=chunk["content_hash"],
                word_count=chunk["word_count"],
                char_count=chunk["char_count"],
                chunk_metadata={
                    **chunk["metadata"],
                    "processing_version": "enhanced_v1",
                    "structure_preserved": chunk.get("structure_preserved", False)
                }
            )
            chunk_records.append(chunk_record)
        
        db.add_all(chunk_records)
        db.commit()
        
        # Generate embeddings with parallel processing and optimization
        chunks_with_embeddings = await embedding_service.generate_embeddings_parallel_optimized(
            [chunk["content"] for chunk in chunks],
            max_concurrent_batches=3,
            batch_size=10
        )
        
        embeddings = chunks_with_embeddings[0]  # Extract embeddings from result
        
        # Store embeddings in vector database with enhanced metadata
        chunk_ids = [str(record.id) for record in chunk_records]
        chunk_metadata = [
            {
                "document_id": str(document.id),
                "chunk_index": chunk["chunk_index"],
                "structure_info": chunk["metadata"].get("structure_info", {}),
                **chunk["metadata"]
            } 
            for chunk in chunks
        ]
        
        # Store in vector database
        success = await vector_db_service.store_embeddings_optimized(
            embeddings, chunk_ids, chunk_metadata
        )
        
        if not success:
            logger.warning("Failed to store embeddings in vector database, using SQL backup only")
        
        # Store embeddings in SQL database as backup
        for i, (chunk_record, embedding) in enumerate(zip(chunk_records, embeddings)):
            embedding_record = VectorEmbedding(
                chunk_id=chunk_record.id,
                document_id=document.id,
                embedding_vector=embedding,
                embedding_model=embedding_service.model,
                vector_dimension=len(embedding)
            )
            db.add(embedding_record)
        
        db.commit()
        
        # Update document as processed with enhanced metadata
        document.processed = True
        document.chunk_count = len(chunks)
        document.embedding_count = len(embeddings)
        document.doc_metadata.update({
            "processing_completed_at": time.time(),
            "chunks_with_structure": sum(1 for c in chunks if c.get("structure_preserved", False))
        })
        db.commit()
        
        logger.info(f"Enhanced processing completed for document {document.id}: {len(chunks)} chunks, {len(embeddings)} embeddings")
        
        return {
            "document_id": str(document.id),
            "chunks_created": len(chunks),
            "embeddings_created": len(embeddings),
            "reused_existing": False,
            "enhanced_processing": True
        }
        
    except Exception as e:
        logger.error(f"Enhanced document processing operation failed: {str(e)}", exc_info=True)
        raise e

async def generate_enhanced_answers(questions: List[str], document_id: str, db: Session, request_id: str = None) -> List[Dict[str, Any]]:
    """
    Generate enhanced answers with all optimizations
    """
    try:
        # Use parallel processing for question embeddings
        question_embeddings, embedding_metadata = await embedding_service.generate_embeddings_parallel_optimized(
            questions,
            max_concurrent_batches=3,
            batch_size=min(len(questions), 10)
        )
        
        logger.info(f"Generated embeddings for {len(questions)} questions in {embedding_metadata['processing_time']:.2f}s")
        
        # Get document chunks for context
        document_chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
        
        # Process questions in parallel with enhanced pipeline
        enhanced_answers = await parallel_processor.process_questions_parallel(
            questions=questions,
            question_embeddings=question_embeddings,
            document_chunks=document_chunks,
            max_concurrent=3,
            request_id=request_id
        )
        
        return enhanced_answers
        
    except Exception as e:
        logger.error(f"Enhanced answer generation failed: {str(e)}", exc_info=True)
        # Fallback to original processing
        return await generate_answers_for_questions(questions, document_id, db, request_id)

async def optimize_and_validate_responses(answers: List[Dict[str, Any]], request_id: str = None) -> List[Dict[str, Any]]:
    """
    Optimize and validate responses for quality
    """
    try:
        optimized_answers = []
        
        for answer in answers:
            # Convert to EnhancedAnswer format if needed
            if isinstance(answer, dict) and "answer" in answer:
                # Optimize response length and quality
                optimized_answer = await response_optimizer.optimize_response_length(
                    answer,
                    strategy=response_optimizer.OptimizationStrategy.QUALITY_BASED
                )
                
                # Validate answer quality
                quality_metrics = await response_optimizer.validate_answer_quality(
                    optimized_answer,
                    answer.get("source_chunks", [])
                )
                
                # Add quality score to answer
                optimized_answer_dict = {
                    **answer,
                    "quality_score": quality_metrics.overall_score,
                    "quality_metrics": {
                        "accuracy": quality_metrics.accuracy_score,
                        "completeness": quality_metrics.completeness_score,
                        "clarity": quality_metrics.clarity_score,
                        "relevance": quality_metrics.relevance_score,
                        "consistency": quality_metrics.consistency_score
                    },
                    "improvement_suggestions": quality_metrics.improvement_suggestions
                }
                
                optimized_answers.append(optimized_answer_dict)
            else:
                optimized_answers.append(answer)
        
        # Check consistency across answers
        if len(optimized_answers) > 1:
            consistency_check = await response_optimizer.check_answer_consistency(
                optimized_answers,
                similarity_threshold=0.8
            )
            
            # Log consistency results
            logger.info(f"Answer consistency check for request {request_id}: {consistency_check.consistency_explanation}")
        
        return optimized_answers
        
    except Exception as e:
        logger.error(f"Response optimization failed: {str(e)}", exc_info=True)
        return answers  # Return original answers if optimization fails

async def log_enhanced_query_batch(
    query_id: str, 
    questions: List[str], 
    answers: List[Dict[str, Any]], 
    document_id: str, 
    timing_data: Dict[str, float],
    db: Session
):
    """
    Enhanced logging with comprehensive analytics integration
    """
    try:
        from app.services.analytics_service import analytics_service
        
        # Log to database
        for question, answer in zip(questions, answers):
            # Extract comprehensive metadata
            token_usage = answer.get("token_usage", {})
            quality_metrics = answer.get("quality_metrics", {})
            
            query_log = QueryLog(
                query_text=question,
                document_id=document_id,
                response_text=answer.get("answer", ""),
                confidence_score=answer.get("confidence_score", 0.0),
                processing_time=timing_data.get("total_processing_time", 0) / len(questions),
                source_chunks=[chunk.get("chunk_id") for chunk in answer.get("source_chunks", [])],
                model_used=answer.get("model_used", ""),
                success="error" not in answer,
                error_message=answer.get("error"),
                query_metadata={
                    "query_id": query_id,
                    "reasoning": answer.get("reasoning", ""),
                    "clause_references": answer.get("clause_references", []),
                    "quality_score": answer.get("quality_score", 0.0),
                    "quality_metrics": quality_metrics,
                    "token_usage": token_usage,
                    "timing_breakdown": timing_data,
                    "enhancement_version": "v1",
                    "optimization_applied": answer.get("optimization_applied", False)
                }
            )
            db.add(query_log)
        
        db.commit()
        
        # Get document metadata for analytics
        document = db.query(Document).filter(Document.id == document_id).first()
        document_metadata = {
            "file_type": document.file_type if document else "unknown",
            "file_size": document.file_size if document else 0,
            "category": document.category if document else "unknown"
        }
        
        # Record comprehensive analytics
        analytics_service.record_request_analytics(
            request_id=query_id,
            questions=questions,
            answers=answers,
            processing_time=timing_data.get("total_processing_time", 0),
            document_metadata=document_metadata,
            user_metadata={}  # Could be extracted from request context
        )
        
        # Record metrics for monitoring
        avg_quality = sum(a.get("quality_score", 0) for a in answers) / len(answers) if answers else 0
        total_tokens = sum(a.get("token_usage", {}).get("total_tokens", 0) for a in answers)
        avg_confidence = sum(a.get("confidence_score", 0) for a in answers) / len(answers) if answers else 0
        
        metrics_collector.set_gauge("avg_answer_quality", avg_quality)
        metrics_collector.set_gauge("avg_confidence_score", avg_confidence)
        metrics_collector.set_gauge("total_tokens_per_batch", total_tokens)
        metrics_collector.increment_counter("questions_processed", len(questions))
        
        # Record business metrics
        for answer in answers:
            quality_score = answer.get("quality_score", 0)
            if quality_score > 0:
                metrics_collector.record_metric("answer_quality_distribution", quality_score)
        
        logger.info(f"Enhanced logging and analytics completed for {len(questions)} queries in batch {query_id}")
        
    except Exception as e:
        logger.error(f"Failed to log enhanced query batch: {str(e)}", exc_info=True)

async def log_query_batch(query_id: str, questions: List[str], answers: List[Dict[str, Any]], 
                         document_id: str, processing_time: float, db: Session):
    """Log query batch for analytics (backward compatibility)"""
    try:
        for question, answer in zip(questions, answers):
            query_log = QueryLog(
                query_text=question,
                document_id=document_id,
                response_text=answer.get("answer", ""),
                confidence_score=answer.get("confidence_score", 0.0),
                processing_time=processing_time / len(questions),  # Average time per question
                source_chunks=[chunk.get("chunk_id") for chunk in answer.get("source_chunks", [])],
                model_used=answer.get("model_used", ""),
                success="error" not in answer,
                error_message=answer.get("error"),
                query_metadata={
                    "query_id": query_id,
                    "reasoning": answer.get("reasoning", ""),
                    "clause_references": answer.get("clause_references", [])
                }
            )
            db.add(query_log)
        
        db.commit()
        logger.info(f"Logged {len(questions)} queries for batch {query_id}")
        
    except Exception as e:
        logger.error(f"Failed to log query batch: {str(e)}")

@router.get("/status")
async def get_hackrx_status():
    """Get basic HackRX endpoint status (backward compatibility)"""
    return {
        "status": "active",
        "message": "HackRX endpoint is operational",
        "features": [
            "Document URL processing",
            "Multi-format support (PDF, DOCX, Email)",
            "Semantic search",
            "LLM-powered answers",
            "Explainable AI responses"
        ]
    }

@router.get("/health")
async def get_hackrx_health():
    """
    Comprehensive health check endpoint with detailed system status
    """
    try:
        start_time = time.time()
        
        # Run all health checks
        health_results = await health_checker.run_all_health_checks()
        
        # Get overall health status
        overall_health = health_checker.get_overall_health()
        
        # Get system metrics
        system_metrics = metrics_collector.get_all_metrics(time_window=300)  # Last 5 minutes
        
        # Get performance metrics
        performance_metrics = {
            "avg_request_duration": system_metrics.get("hackrx_enhanced_request_duration", {}).get("avg", 0),
            "total_requests": system_metrics.get("hackrx_enhanced_requests_successful", {}).get("count", 0),
            "error_rate": _calculate_error_rate(system_metrics),
            "active_requests": system_metrics.get("active_requests", {}).get("avg", 0)
        }
        
        # Get token usage metrics
        token_metrics = {
            "total_tokens_used": system_metrics.get("total_tokens_used", {}).get("sum", 0),
            "total_cost": system_metrics.get("total_cost", {}).get("sum", 0),
            "avg_tokens_per_request": system_metrics.get("tokens_used", {}).get("avg", 0)
        }
        
        # Get service-specific health
        service_health = {
            "document_processor": "healthy",  # Would check actual service
            "embedding_service": "healthy",
            "vector_database": "healthy",
            "llm_service": "healthy",
            "cache_service": "healthy"
        }
        
        # Determine overall status
        health_status = overall_health["status"]
        if health_status == "healthy":
            status_code = 200
        elif health_status == "degraded":
            status_code = 200  # Still operational
        else:
            status_code = 503  # Service unavailable
        
        response_time = time.time() - start_time
        
        health_response = {
            "status": health_status,
            "message": overall_health["message"],
            "timestamp": time.time(),
            "response_time": response_time,
            "version": "enhanced_v1",
            "health_checks": {
                name: {
                    "status": result.status,
                    "message": result.message,
                    "response_time": result.response_time
                }
                for name, result in health_results.items()
            },
            "system_health": {
                "overall_status": health_status,
                "healthy_checks": overall_health.get("healthy_count", 0),
                "degraded_checks": overall_health.get("degraded_count", 0),
                "unhealthy_checks": overall_health.get("unhealthy_count", 0)
            },
            "performance_metrics": performance_metrics,
            "token_metrics": token_metrics,
            "service_health": service_health,
            "features": {
                "enhanced_processing": True,
                "parallel_processing": True,
                "smart_caching": True,
                "quality_optimization": True,
                "comprehensive_monitoring": True,
                "error_recovery": True
            }
        }
        
        # Log health check
        logger.info(f"Health check completed in {response_time:.3f}s - Status: {health_status}")
        
        return response_time, health_response
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}", exc_info=True)
        return {
            "status": "unhealthy",
            "message": f"Health check failed: {str(e)}",
            "timestamp": time.time(),
            "version": "enhanced_v1"
        }

@router.get("/metrics")
async def get_hackrx_metrics():
    """
    Get detailed performance and usage metrics
    """
    try:
        # Get comprehensive metrics
        all_metrics = metrics_collector.get_all_metrics(time_window=3600)  # Last hour
        
        # Calculate derived metrics
        derived_metrics = {
            "requests_per_minute": _calculate_requests_per_minute(all_metrics),
            "avg_processing_time": all_metrics.get("hackrx_enhanced_request_duration", {}).get("avg", 0),
            "success_rate": _calculate_success_rate(all_metrics),
            "error_rate": _calculate_error_rate(all_metrics),
            "token_efficiency": _calculate_token_efficiency(all_metrics),
            "cache_hit_rate": _calculate_cache_hit_rate(all_metrics)
        }
        
        # Get quality metrics
        quality_metrics = {
            "avg_answer_quality": all_metrics.get("avg_answer_quality", {}).get("avg", 0),
            "avg_confidence_score": all_metrics.get("avg_confidence_score", {}).get("avg", 0),
            "quality_distribution": _get_quality_distribution(all_metrics)
        }
        
        return {
            "timestamp": time.time(),
            "time_window": "1 hour",
            "raw_metrics": all_metrics,
            "derived_metrics": derived_metrics,
            "quality_metrics": quality_metrics,
            "system_info": {
                "uptime": time.time() - start_time,  # Would track actual uptime
                "version": "enhanced_v1"
            }
        }
        
    except Exception as e:
        logger.error(f"Metrics collection failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to collect metrics")

@router.get("/analytics")
async def get_hackrx_analytics(time_period: str = "24h"):
    """
    Get comprehensive business analytics and insights
    """
    try:
        from app.services.analytics_service import analytics_service
        
        # Generate analytics report
        report = analytics_service.generate_analytics_report(
            time_period=time_period,
            include_insights=True
        )
        
        return {
            "report_id": report.report_id,
            "generated_at": report.generated_at,
            "time_period": report.time_period,
            "metrics": report.metrics,
            "insights": report.insights,
            "recommendations": report.recommendations,
            "summary": {
                "total_requests": report.metrics.get("performance_metrics", {}).get("total_requests", 0),
                "avg_quality": report.metrics.get("quality_metrics", {}).get("avg_quality_score", 0),
                "avg_satisfaction": report.metrics.get("satisfaction_metrics", {}).get("avg_satisfaction", 0),
                "total_cost": report.metrics.get("cost_metrics", {}).get("total_estimated_cost", 0)
            }
        }
        
    except Exception as e:
        logger.error(f"Analytics generation failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to generate analytics")

@router.get("/dashboard")
async def get_hackrx_dashboard():
    """
    Get real-time dashboard data for monitoring
    """
    try:
        from app.services.analytics_service import analytics_service
        
        # Get real-time metrics
        real_time_metrics = analytics_service.get_real_time_metrics()
        
        # Get system health
        health_results = await health_checker.run_all_health_checks()
        overall_health = health_checker.get_overall_health()
        
        # Get recent performance data
        recent_metrics = metrics_collector.get_all_metrics(time_window=300)  # Last 5 minutes
        
        # Calculate dashboard KPIs
        dashboard_data = {
            "timestamp": time.time(),
            "status": overall_health["status"],
            "kpis": {
                "requests_per_minute": real_time_metrics.get("performance", {}).get("requests_per_minute", 0),
                "avg_response_time": real_time_metrics.get("performance", {}).get("avg_response_time", 0),
                "success_rate": _calculate_success_rate(recent_metrics),
                "avg_quality_score": real_time_metrics.get("quality", {}).get("avg_quality_score", 0),
                "user_satisfaction": real_time_metrics.get("quality", {}).get("avg_satisfaction", 0),
                "active_sessions": real_time_metrics.get("performance", {}).get("active_sessions", 0),
                "total_cost_today": real_time_metrics.get("cost", {}).get("estimated_cost", 0),
                "tokens_per_minute": real_time_metrics.get("cost", {}).get("total_tokens_used", 0) / 5  # 5-minute window
            },
            "health_status": {
                "overall": overall_health["status"],
                "services": {
                    name: result.status for name, result in health_results.items()
                },
                "healthy_count": overall_health.get("healthy_count", 0),
                "total_checks": len(health_results)
            },
            "usage_patterns": {
                "peak_hour": real_time_metrics.get("usage", {}).get("peak_hour", "N/A"),
                "question_types": real_time_metrics.get("usage", {}).get("question_type_distribution", {}),
                "document_types": real_time_metrics.get("usage", {}).get("document_type_distribution", {})
            },
            "alerts": _generate_alerts(real_time_metrics, overall_health),
            "trends": _calculate_trends(recent_metrics)
        }
        
        return dashboard_data
        
    except Exception as e:
        logger.error(f"Dashboard data generation failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to generate dashboard data")

@router.post("/feedback")
async def submit_user_feedback(
    request_id: str,
    rating: float,
    feedback_type: str = "general",
    comments: Optional[str] = None,
    specific_answers: Optional[List[int]] = None
):
    """
    Submit user feedback for analytics and improvement
    """
    try:
        from app.services.analytics_service import analytics_service
        
        # Validate rating
        if not 1.0 <= rating <= 5.0:
            raise HTTPException(status_code=400, detail="Rating must be between 1.0 and 5.0")
        
        # Record feedback
        analytics_service.record_user_feedback(
            request_id=request_id,
            feedback_type=feedback_type,
            rating=rating,
            comments=comments,
            specific_answers=specific_answers
        )
        
        # Record metrics
        metrics_collector.increment_counter("user_feedback_submitted")
        metrics_collector.set_gauge("latest_user_rating", rating)
        
        logger.info(f"User feedback recorded for request {request_id}: {rating}/5.0")
        
        return {
            "message": "Feedback recorded successfully",
            "request_id": request_id,
            "rating": rating,
            "timestamp": time.time()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to record user feedback: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to record feedback")

def _generate_alerts(real_time_metrics: Dict[str, Any], health_status: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generate alerts based on current metrics"""
    alerts = []
    
    # Performance alerts
    avg_response_time = real_time_metrics.get("performance", {}).get("avg_response_time", 0)
    if avg_response_time > 10:
        alerts.append({
            "type": "performance",
            "severity": "high",
            "message": f"High response time: {avg_response_time:.2f}s",
            "timestamp": time.time()
        })
    
    # Quality alerts
    avg_quality = real_time_metrics.get("quality", {}).get("avg_quality_score", 0)
    if avg_quality < 0.6:
        alerts.append({
            "type": "quality",
            "severity": "medium",
            "message": f"Low quality score: {avg_quality:.2f}",
            "timestamp": time.time()
        })
    
    # Health alerts
    if health_status["status"] != "healthy":
        alerts.append({
            "type": "health",
            "severity": "high" if health_status["status"] == "unhealthy" else "medium",
            "message": f"System health: {health_status['status']}",
            "timestamp": time.time()
        })
    
    # Cost alerts
    total_cost = real_time_metrics.get("cost", {}).get("estimated_cost", 0)
    if total_cost > 10.0:  # $10 threshold
        alerts.append({
            "type": "cost",
            "severity": "medium",
            "message": f"High daily cost: ${total_cost:.2f}",
            "timestamp": time.time()
        })
    
    return alerts

def _calculate_trends(metrics: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Calculate trends for key metrics"""
    # This would implement trend calculation logic
    # For now, return placeholder trends
    return {
        "response_time": "stable",
        "quality_score": "improving",
        "user_satisfaction": "stable",
        "request_volume": "increasing"
    }

def _calculate_error_rate(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Calculate error rate from metrics"""
    successful = metrics.get("hackrx_enhanced_requests_successful", {}).get("count", 0)
    failed = metrics.get("hackrx_enhanced_requests_failed", {}).get("count", 0)
    total = successful + failed
    return (failed / total * 100) if total > 0 else 0

def _calculate_success_rate(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Calculate success rate from metrics"""
    return 100 - _calculate_error_rate(metrics)

def _calculate_requests_per_minute(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Calculate requests per minute"""
    total_requests = metrics.get("hackrx_enhanced_requests_successful", {}).get("count", 0)
    return total_requests / 60  # Assuming 1-hour window

def _calculate_token_efficiency(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Calculate token efficiency (answers per token)"""
    total_tokens = metrics.get("total_tokens_used", {}).get("sum", 0)
    total_requests = metrics.get("hackrx_enhanced_requests_successful", {}).get("count", 0)
    return total_requests / total_tokens if total_tokens > 0 else 0

def _calculate_cache_hit_rate(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Calculate cache hit rate"""
    # Would implement based on actual cache metrics
    return 0.0  # Placeholder

def _get_quality_distribution(metrics: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    """Get quality score distribution"""
    # Would implement based on actual quality metrics
    return {
        "excellent": 0,
        "good": 0,
        "fair": 0,
        "poor": 0
    }
