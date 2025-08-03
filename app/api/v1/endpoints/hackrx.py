"""
HackRX API endpoint - Main endpoint for the challenge
"""

import asyncio
import time
import uuid
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Request
from fastapi.exceptions import RequestValidationError
from sqlalchemy.orm import Session
from pydantic import ValidationError

from ...core.database import get_db
from ...core.logging import logger, performance_logger, set_correlation_id, get_correlation_id
from ...core.monitoring import metrics_collector
from ...core.error_recovery import error_recovery_service, with_recovery
from ...core.validation import (
    URLValidator, 
    RequestSanitizer, 
    create_validation_error_response,
    create_processing_error_response
)
from ...models.schemas import (
    HackRXRequest, 
    HackRXResponse, 
    DetailedErrorResponse,
    ValidationError as ValidationErrorModel
)
from ...models.database import Document, DocumentChunk, VectorEmbedding, QueryLog
from ...services.document_processor import document_processor
from ...services.embedding_service import embedding_service
from ...services.vector_database import vector_db_service
from ...services.llm_service import llm_service
from ...services.fallback_handlers import (
    document_fallback,
    embedding_fallback,
    llm_fallback,
    partial_success_handler
)

router = APIRouter()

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
    Main HackRX endpoint for processing documents and answering queries
    
    This endpoint:
    1. Validates and sanitizes the request
    2. Checks document URL accessibility and file constraints
    3. Downloads and processes the document from the provided URL
    4. Creates text chunks and generates embeddings
    5. Performs semantic search for each question
    6. Uses LLM to generate contextual answers
    7. Returns structured answers with comprehensive error handling
    """
    start_time = time.time()
    query_id = str(uuid.uuid4())
    
    # Set correlation ID for this request
    set_correlation_id(query_id)
    
    try:
        logger.info(f"Processing HackRX request {query_id} with {len(request.questions)} questions")
        
        # Record operation start
        performance_logger.log_operation_timing(
            operation_name="hackrx_request_start",
            duration=0.0,
            success=True,
            request_id=query_id,
            additional_metrics={
                "question_count": len(request.questions),
                "document_url": request.documents
            }
        )
        
        # Step 1: Enhanced validation and sanitization
        await validate_and_sanitize_request(request, query_id)
        
        # Step 2: Download and process document
        document_data = await process_document_from_url(request.documents, db, query_id)
        
        # Step 3: Generate answers for all questions
        answers = await generate_answers_for_questions(
            request.questions, 
            document_data["document_id"], 
            db,
            query_id
        )
        
        # Step 4: Log query for analytics
        background_tasks.add_task(
            log_query_batch,
            query_id,
            request.questions,
            answers,
            document_data["document_id"],
            time.time() - start_time,
            db
        )
        
        # Extract just the answer text for response
        answer_texts = [answer.get("answer", "") for answer in answers]
        
        processing_time = time.time() - start_time
        logger.info(f"Completed HackRX request {query_id} in {processing_time:.2f}s")
        
        # Record successful completion
        performance_logger.log_operation_timing(
            operation_name="hackrx_request_complete",
            duration=processing_time,
            success=True,
            request_id=query_id,
            additional_metrics={
                "question_count": len(request.questions),
                "answer_count": len(answer_texts),
                "document_processed": bool(document_data)
            }
        )
        
        # Record metrics
        metrics_collector.record_timer("hackrx_request_duration", processing_time)
        metrics_collector.increment_counter("hackrx_requests_successful")
        
        return HackRXResponse(answers=answer_texts)
        
    except ValidationError as e:
        processing_time = time.time() - start_time
        logger.warning(f"Validation error for request {query_id}: {str(e)}")
        
        # Record error metrics
        metrics_collector.record_error("validation_error", "hackrx_request")
        metrics_collector.increment_counter("hackrx_requests_failed", labels={"error_type": "validation"})
        
        performance_logger.log_operation_timing(
            operation_name="hackrx_request_failed",
            duration=processing_time,
            success=False,
            request_id=query_id,
            additional_metrics={"error_type": "validation_error"}
        )
        
        error_response = create_validation_error_response(
            error_code="VALIDATION_FAILED",
            message="Request validation failed",
            validation_errors=[
                {"field": err["loc"][-1], "message": err["msg"], "invalid_value": err.get("input")}
                for err in e.errors()
            ],
            suggestions=[
                "Check that all required fields are provided",
                "Ensure document URL is valid and accessible",
                "Verify questions are not empty and within length limits"
            ],
            request_id=query_id
        )
        raise HTTPException(status_code=400, detail=error_response)
        
    except HTTPException:
        # Re-raise HTTP exceptions (already handled)
        raise
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Unexpected error processing HackRX request {query_id}: {str(e)}", exc_info=True)
        
        # Record error metrics
        metrics_collector.record_error("internal_error", "hackrx_request")
        metrics_collector.increment_counter("hackrx_requests_failed", labels={"error_type": "internal"})
        
        performance_logger.log_operation_timing(
            operation_name="hackrx_request_failed",
            duration=processing_time,
            success=False,
            request_id=query_id,
            additional_metrics={
                "error_type": "internal_error",
                "exception_type": type(e).__name__
            }
        )
        
        error_response = create_processing_error_response(
            error_code="INTERNAL_ERROR",
            message="An unexpected error occurred while processing your request",
            details={"error_type": type(e).__name__},
            suggestions=[
                "Please try again in a few moments",
                "If the problem persists, contact support with request ID"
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

async def log_query_batch(query_id: str, questions: List[str], answers: List[Dict[str, Any]], 
                         document_id: str, processing_time: float, db: Session):
    """Log query batch for analytics"""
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
    """Get HackRX endpoint status"""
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
