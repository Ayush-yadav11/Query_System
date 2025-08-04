"""
Search endpoints for document querying
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.logging import logger
from app.models.schemas import (
    DocumentSearchRequest, DocumentSearchResponse, DocumentChunk, 
    AnswerWithExplanation, DetailedQueryResponse
)
from app.models.database import Document, DocumentChunk as DBDocumentChunk, VectorEmbedding
from app.services.embedding_service import embedding_service
from app.services.vector_database import vector_db_service
from app.services.llm_service import llm_service

router = APIRouter()

@router.post("/semantic", response_model=DocumentSearchResponse)
async def semantic_search(
    request: DocumentSearchRequest,
    document_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Perform semantic search across documents"""
    try:
        logger.info(f"Performing semantic search for: '{request.query}'")
        
        # Generate embedding for query
        query_embedding = await embedding_service.generate_embedding(request.query)
        
        # Perform vector search
        similar_chunks = await vector_db_service.search_similar(
            query_embedding, 
            top_k=request.top_k,
            threshold=request.threshold
        )
        
        # Enrich with database content
        enriched_chunks = []
        for chunk_data in similar_chunks:
            chunk_id = chunk_data["chunk_id"]
            
            # Filter by document if specified
            chunk_query = db.query(DBDocumentChunk).filter(DBDocumentChunk.id == chunk_id)
            if document_id:
                chunk_query = chunk_query.filter(DBDocumentChunk.document_id == document_id)
            
            chunk_record = chunk_query.first()
            
            if chunk_record:
                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    content=chunk_record.content,
                    similarity_score=chunk_data["similarity_score"],
                    metadata={
                        **chunk_data.get("metadata", {}),
                        "document_id": str(chunk_record.document_id),
                        "chunk_index": chunk_record.chunk_index,
                        "word_count": chunk_record.word_count
                    }
                )
                enriched_chunks.append(chunk)
        
        logger.info(f"Found {len(enriched_chunks)} relevant chunks")
        
        return DocumentSearchResponse(
            query=request.query,
            chunks=enriched_chunks,
            total_results=len(enriched_chunks)
        )
        
    except Exception as e:
        logger.error(f"Error in semantic search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/query", response_model=DetailedQueryResponse)
async def intelligent_query(
    request: DocumentSearchRequest,
    document_id: Optional[str] = None,
    explain: bool = Query(True, description="Include detailed explanations"),
    db: Session = Depends(get_db)
):
    """Perform intelligent query with LLM-generated answers"""
    try:
        import uuid
        query_id = str(uuid.uuid4())
        
        logger.info(f"Processing intelligent query {query_id}: '{request.query}'")
        
        # Generate embedding for query
        query_embedding = await embedding_service.generate_embedding(request.query)
        
        # Perform vector search
        similar_chunks = await vector_db_service.search_similar(
            query_embedding, 
            top_k=request.top_k,
            threshold=request.threshold
        )
        
        # Enrich chunks with content from database
        enriched_chunks = []
        for chunk_data in similar_chunks:
            chunk_id = chunk_data["chunk_id"]
            
            # Filter by document if specified
            chunk_query = db.query(DBDocumentChunk).filter(DBDocumentChunk.id == chunk_id)
            if document_id:
                chunk_query = chunk_query.filter(DBDocumentChunk.document_id == document_id)
            
            chunk_record = chunk_query.first()
            
            if chunk_record:
                enriched_chunk = {
                    "chunk_id": chunk_id,
                    "content": chunk_record.content,
                    "similarity_score": chunk_data["similarity_score"],
                    "metadata": {
                        **chunk_data.get("metadata", {}),
                        "document_id": str(chunk_record.document_id),
                        "chunk_index": chunk_record.chunk_index,
                        "word_count": chunk_record.word_count
                    }
                }
                enriched_chunks.append(enriched_chunk)
        
        if not enriched_chunks:
            logger.warning(f"No relevant chunks found for query: '{request.query}'")
            return DetailedQueryResponse(
                query_id=query_id,
                answers=[AnswerWithExplanation(
                    question=request.query,
                    answer="I couldn't find relevant information in the documents to answer your question.",
                    confidence_score=0.0,
                    source_chunks=[],
                    reasoning="No relevant document chunks were found that match your query.",
                    clause_references=[]
                )],
                processing_time=0.0,
                document_id=document_id
            )
        
        # Generate answer using LLM
        llm_result = await llm_service.process_query(request.query, enriched_chunks)
        
        # Convert enriched chunks to DocumentChunk schema
        source_chunks = []
        for chunk in enriched_chunks:
            doc_chunk = DocumentChunk(
                chunk_id=chunk["chunk_id"],
                content=chunk["content"],
                similarity_score=chunk["similarity_score"],
                metadata=chunk["metadata"]
            )
            source_chunks.append(doc_chunk)
        
        # Create detailed answer
        answer = AnswerWithExplanation(
            question=request.query,
            answer=llm_result.get("answer", ""),
            confidence_score=llm_result.get("confidence_score", 0.0),
            source_chunks=source_chunks,
            reasoning=llm_result.get("reasoning", ""),
            clause_references=llm_result.get("clause_references", [])
        )
        
        processing_time = llm_result.get("processing_time", 0.0)
        
        logger.info(f"Completed intelligent query {query_id} in {processing_time:.2f}s")
        
        return DetailedQueryResponse(
            query_id=query_id,
            answers=[answer],
            processing_time=processing_time,
            document_id=document_id
        )
        
    except Exception as e:
        logger.error(f"Error in intelligent query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents/{document_id}/search", response_model=DocumentSearchResponse)
async def search_within_document(
    document_id: str,
    query: str = Query(..., description="Search query"),
    top_k: int = Query(10, description="Number of results to return"),
    threshold: float = Query(0.7, description="Similarity threshold"),
    db: Session = Depends(get_db)
):
    """Search within a specific document"""
    try:
        # Verify document exists
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Create search request
        search_request = DocumentSearchRequest(
            query=query,
            top_k=top_k,
            threshold=threshold
        )
        
        # Perform semantic search within document
        result = await semantic_search(search_request, document_id=document_id, db=db)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error searching within document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents/{document_id}/query", response_model=DetailedQueryResponse)
async def query_within_document(
    document_id: str,
    query: str = Query(..., description="Query text"),
    top_k: int = Query(5, description="Number of context chunks"),
    threshold: float = Query(0.7, description="Similarity threshold"),
    explain: bool = Query(True, description="Include detailed explanations"),
    db: Session = Depends(get_db)
):
    """Perform intelligent query within a specific document"""
    try:
        # Verify document exists
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Create search request
        search_request = DocumentSearchRequest(
            query=query,
            top_k=top_k,
            threshold=threshold
        )
        
        # Perform intelligent query within document
        result = await intelligent_query(
            search_request, 
            document_id=document_id, 
            explain=explain, 
            db=db
        )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error querying within document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/suggestions")
async def get_query_suggestions(
    document_id: Optional[str] = None,
    category: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get suggested queries based on document content"""
    try:
        # Base suggestions for different categories
        suggestions = {
            "insurance": [
                "What is the coverage period?",
                "What are the exclusions?",
                "What is the deductible amount?",
                "What documents are required for claims?",
                "What is the premium payment schedule?"
            ],
            "legal": [
                "What are the termination clauses?",
                "What are the liability limitations?",
                "What is the dispute resolution process?",
                "What are the compliance requirements?",
                "What are the penalty provisions?"
            ],
            "hr": [
                "What are the leave policies?",
                "What are the performance evaluation criteria?",
                "What are the compensation structures?",
                "What are the disciplinary procedures?",
                "What are the training requirements?"
            ],
            "compliance": [
                "What are the regulatory requirements?",
                "What are the reporting obligations?",
                "What are the audit procedures?",
                "What are the risk management protocols?",
                "What are the documentation standards?"
            ]
        }
        
        # Get document-specific category if document_id provided
        if document_id:
            document = db.query(Document).filter(Document.id == document_id).first()
            if document and document.category:
                category = document.category
        
        # Return suggestions based on category
        if category and category in suggestions:
            return {
                "category": category,
                "suggestions": suggestions[category]
            }
        else:
            # Return general suggestions
            all_suggestions = []
            for cat_suggestions in suggestions.values():
                all_suggestions.extend(cat_suggestions[:2])  # Take 2 from each category
            
            return {
                "category": "general",
                "suggestions": all_suggestions
            }
        
    except Exception as e:
        logger.error(f"Error getting query suggestions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
