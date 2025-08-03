"""
HackRX API endpoint - Main endpoint for the challenge
"""

import asyncio
import time
import uuid
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.logging import logger
from ...models.schemas import HackRXRequest, HackRXResponse, ErrorResponse
from ...models.database import Document, DocumentChunk, VectorEmbedding, QueryLog
from ...services.document_processor import document_processor
from ...services.embedding_service import embedding_service
from ...services.vector_database import vector_db_service
from ...services.llm_service import llm_service

router = APIRouter()

@router.post("/run", response_model=HackRXResponse)
async def run_hackrx_query(
    request: HackRXRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Main HackRX endpoint for processing documents and answering queries
    
    This endpoint:
    1. Downloads and processes the document from the provided URL
    2. Creates text chunks and generates embeddings
    3. Performs semantic search for each question
    4. Uses LLM to generate contextual answers
    5. Returns structured answers
    """
    start_time = time.time()
    query_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Processing HackRX request {query_id} with {len(request.questions)} questions")
        
        # Step 1: Download and process document
        document_data = await process_document_from_url(request.documents, db)
        
        # Step 2: Generate answers for all questions
        answers = await generate_answers_for_questions(
            request.questions, 
            document_data["document_id"], 
            db
        )
        
        # Step 3: Log query for analytics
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
        
        return HackRXResponse(answers=answer_texts)
        
    except Exception as e:
        logger.error(f"Error processing HackRX request {query_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process request: {str(e)}"
        )

async def process_document_from_url(document_url: str, db: Session) -> Dict[str, Any]:
    """Process document from URL and store in database"""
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
        
        # Download document
        file_content, filename = await document_processor.download_from_url(document_url)
        
        # Extract text
        text_content, metadata = document_processor.process_document(file_content, filename)
        
        # Create document record
        document = Document(
            title=filename,
            filename=filename,
            file_type=filename.split('.')[-1].lower(),
            file_size=len(file_content),
            blob_url=document_url,
            category="insurance",  # Default category
            metadata=metadata
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        
        # Create text chunks
        chunks = document_processor.create_text_chunks(text_content, metadata)
        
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
                metadata=chunk["metadata"]
            )
            chunk_records.append(chunk_record)
        
        db.add_all(chunk_records)
        db.commit()
        
        # Generate embeddings
        chunks_with_embeddings = await embedding_service.generate_embeddings_for_chunks(chunks)
        
        # Store embeddings in vector database
        embeddings = [chunk["embedding"] for chunk in chunks_with_embeddings]
        chunk_ids = [str(record.id) for record in chunk_records]
        chunk_metadata = [{"document_id": str(document.id), **chunk["metadata"]} for chunk in chunks]
        
        success = await vector_db_service.store_embeddings(embeddings, chunk_ids, chunk_metadata)
        
        if not success:
            logger.warning("Failed to store embeddings in vector database")
        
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
            "embeddings_created": len(embeddings)
        }
        
    except Exception as e:
        logger.error(f"Failed to process document from URL: {str(e)}")
        raise

async def generate_answers_for_questions(questions: List[str], document_id: str, db: Session) -> List[Dict[str, Any]]:
    """Generate answers for multiple questions"""
    try:
        # Get embeddings for questions
        question_embeddings = await embedding_service.generate_embeddings_batch(questions)
        
        # Perform semantic search for each question
        all_context_chunks = []
        for question, question_embedding in zip(questions, question_embeddings):
            # Search for relevant chunks
            similar_chunks = await vector_db_service.search_similar(question_embedding, top_k=5)
            
            # Enrich chunks with content from database
            enriched_chunks = []
            for chunk_data in similar_chunks:
                chunk_id = chunk_data["chunk_id"]
                chunk_record = db.query(DocumentChunk).filter(DocumentChunk.id == chunk_id).first()
                
                if chunk_record:
                    enriched_chunk = {
                        "chunk_id": chunk_id,
                        "content": chunk_record.content,
                        "similarity_score": chunk_data["similarity_score"],
                        "metadata": {
                            **chunk_data.get("metadata", {}),
                            "chunk_index": chunk_record.chunk_index,
                            "word_count": chunk_record.word_count
                        }
                    }
                    enriched_chunks.append(enriched_chunk)
            
            all_context_chunks.append(enriched_chunks)
        
        # Generate answers using LLM
        answers = await llm_service.process_multiple_queries(questions, all_context_chunks)
        
        return answers
        
    except Exception as e:
        logger.error(f"Failed to generate answers: {str(e)}")
        raise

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
                metadata={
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
