"""
Document management endpoints
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from sqlalchemy.orm import Session
import hashlib
import asyncio

from app.core.database import get_db
from app.core.logging import logger
from app.models.schemas import (
    DocumentUploadResponse, DocumentInfo, DocumentListResponse, ErrorResponse
)
from app.models.database import Document, DocumentChunk, VectorEmbedding

router = APIRouter()

@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    page: int = 1,
    page_size: int = 10,
    category: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List all documents with pagination"""
    try:
        # Build query
        query = db.query(Document)
        
        if category:
            query = query.filter(Document.category == category)
        
        # Get total count
        total_count = query.count()
        
        # Apply pagination
        offset = (page - 1) * page_size
        documents = query.offset(offset).limit(page_size).all()
        
        # Convert to response format
        document_infos = []
        for doc in documents:
            document_info = DocumentInfo(
                document_id=str(doc.id),
                title=doc.title,
                filename=doc.filename,
                category=doc.category,
                file_type=doc.file_type,
                file_size=doc.file_size,
                upload_timestamp=doc.upload_timestamp,
                chunk_count=doc.chunk_count,
                embedding_count=doc.embedding_count
            )
            document_infos.append(document_info)
        
        return DocumentListResponse(
            documents=document_infos,
            total_count=total_count,
            page=page,
            page_size=page_size
        )
        
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{document_id}", response_model=DocumentInfo)
async def get_document(
    document_id: str,
    db: Session = Depends(get_db)
):
    """Get specific document information"""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return DocumentInfo(
            document_id=str(document.id),
            title=document.title,
            filename=document.filename,
            category=document.category,
            file_type=document.file_type,
            file_size=document.file_size,
            upload_timestamp=document.upload_timestamp,
            chunk_count=document.chunk_count,
            embedding_count=document.embedding_count
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """Upload a document file (PDF, DOCX, EML) - Simplified version"""
    import uuid
    import time
    
    start_time = time.time()
    
    try:
        logger.info(f"Starting upload of document: {file.filename}")
        
        # Validate file type
        allowed_extensions = ['pdf', 'docx', 'eml']
        file_extension = file.filename.split('.')[-1].lower() if '.' in file.filename else ''
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"File type '{file_extension}' not supported. Allowed types: {', '.join(allowed_extensions)}"
            )
        
        # Read file content
        file_content = await file.read()
        file_size = len(file_content)
        
        # Check file size (50MB limit)
        max_size = 50 * 1024 * 1024  # 50MB
        if file_size > max_size:
            raise HTTPException(
                status_code=400,
                detail=f"File size ({file_size / (1024*1024):.1f}MB) exceeds maximum allowed size (50MB)"
            )
        
        logger.info(f"File validated: {file.filename}, size: {file_size / (1024*1024):.2f}MB")
        
        # Import services
        from app.services.document_processor import document_processor
        
        # Process document - extract text
        logger.info("Extracting text from document...")
        text_content, metadata = document_processor.process_document(
            file_content=file_content,
            filename=file.filename
        )
        
        logger.info(f"Text extracted: {len(text_content)} characters")
        
        # Create chunks from the extracted text
        logger.info("Creating text chunks...")
        chunks = document_processor.create_text_chunks(text_content, metadata)
        
        logger.info(f"Created {len(chunks)} chunks")
        
        # Create document record
        document_id = str(uuid.uuid4())
        
        document = Document(
            id=document_id,
            title=title or file.filename,
            filename=file.filename,
            file_type=file_extension,
            file_size=file_size,
            category=category,
            processed=True,
            chunk_count=len(chunks),
            embedding_count=0  # Will update after embeddings
        )
        
        db.add(document)
        db.flush()  # Get the document ID
        
        logger.info(f"Document record created with ID: {document_id}")
        
        # Create document chunks
        chunk_records = []
        for i, chunk in enumerate(chunks):
            chunk_record = DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                chunk_index=i,
                content=chunk.get('content', chunk) if isinstance(chunk, dict) else chunk,
                content_hash=hashlib.sha256(str(chunk).encode()).hexdigest()[:16],
                page_number=chunk.get('page_number') if isinstance(chunk, dict) else None,
                section_title=chunk.get('section_title') if isinstance(chunk, dict) else None,
                word_count=len(str(chunk).split()),
                char_count=len(str(chunk)),
                chunk_metadata=chunk.get('metadata', {}) if isinstance(chunk, dict) else {}
            )
            chunk_records.append(chunk_record)
            db.add(chunk_record)
        
        logger.info(f"Created {len(chunk_records)} chunk records")
        
        # Commit document and chunks first
        db.commit()
        
        logger.info("Document and chunks saved to database")
        
        # Try to generate embeddings (but don't fail if it doesn't work)
        embedding_count = 0
        try:
            logger.info("Attempting to generate embeddings...")
            from app.services.embedding_service import embedding_service
            
            # Prepare chunks for embedding
            chunks_for_embedding = []
            for chunk_record in chunk_records:
                chunks_for_embedding.append({
                    'content': chunk_record.content,
                    'metadata': {
                        'document_id': document_id,
                        'chunk_id': chunk_record.id,
                        'chunk_index': chunk_record.chunk_index
                    }
                })
            
            # Generate embeddings with timeout
            chunks_with_embeddings, token_usages = await asyncio.wait_for(
                embedding_service.generate_embeddings_for_chunks(chunks_for_embedding),
                timeout=120.0  # 2 minute timeout
            )
            
            # Store embeddings
            for chunk_record, chunk_with_embedding in zip(chunk_records, chunks_with_embeddings):
                if 'embedding' in chunk_with_embedding:
                    embedding_record = VectorEmbedding(
                        id=str(uuid.uuid4()),
                        chunk_id=chunk_record.id,
                        document_id=document_id,
                        embedding_vector=chunk_with_embedding['embedding'],
                        embedding_model="models/embedding-001",
                        vector_dimension=len(chunk_with_embedding['embedding'])
                    )
                    db.add(embedding_record)
                    embedding_count += 1
            
            # Update document with embedding count
            document.embedding_count = embedding_count
            db.commit()
            
            logger.info(f"Generated {embedding_count} embeddings")
            
        except Exception as embedding_error:
            logger.warning(f"Embedding generation failed: {str(embedding_error)}")
            logger.info("Document uploaded successfully but without embeddings")
        
        processing_time = time.time() - start_time
        
        logger.info(f"Successfully uploaded document: {file.filename} in {processing_time:.2f}s")
        
        return DocumentUploadResponse(
            document_id=document_id,
            message=f"Document uploaded successfully with {len(chunks)} chunks and {embedding_count} embeddings",
            chunks_created=len(chunks),
            embeddings_created=embedding_count
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to upload document: {str(e)}")

@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db)
):
    """Delete a document and all associated data"""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Get all chunk IDs for vector database cleanup
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
        chunk_ids = [str(chunk.id) for chunk in chunks]
        
        # Delete from vector database
        if chunk_ids:
            from app.services.vector_database import vector_db_service
            await vector_db_service.delete_embeddings(chunk_ids)
        
        # Delete from SQL database (cascading)
        db.query(VectorEmbedding).filter(VectorEmbedding.document_id == document_id).delete()
        db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()
        db.query(Document).filter(Document.id == document_id).delete()
        
        db.commit()
        
        logger.info(f"Deleted document {document_id} and {len(chunk_ids)} associated chunks")
        
        return {"message": f"Document {document_id} deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {str(e)}")
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{document_id}/chunks")
async def get_document_chunks(
    document_id: str,
    page: int = 1,
    page_size: int = 10,
    db: Session = Depends(get_db)
):
    """Get chunks for a specific document"""
    try:
        # Verify document exists
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Get chunks with pagination
        offset = (page - 1) * page_size
        chunks = db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).offset(offset).limit(page_size).all()
        
        total_count = db.query(DocumentChunk).filter(
            DocumentChunk.document_id == document_id
        ).count()
        
        chunk_data = []
        for chunk in chunks:
            chunk_data.append({
                "chunk_id": str(chunk.id),
                "chunk_index": chunk.chunk_index,
                "content": chunk.content[:500] + "..." if len(chunk.content) > 500 else chunk.content,
                "word_count": chunk.word_count,
                "char_count": chunk.char_count,
                "created_timestamp": chunk.created_timestamp,
                "metadata": chunk.metadata
            })
        
        return {
            "document_id": document_id,
            "chunks": chunk_data,
            "total_count": total_count,
            "page": page,
            "page_size": page_size
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting chunks for document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{document_id}/stats")
async def get_document_stats(
    document_id: str,
    db: Session = Depends(get_db)
):
    """Get document statistics"""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Get chunk statistics
        chunk_stats = db.query(
            db.func.count(DocumentChunk.id).label('total_chunks'),
            db.func.sum(DocumentChunk.word_count).label('total_words'),
            db.func.sum(DocumentChunk.char_count).label('total_chars'),
            db.func.avg(DocumentChunk.word_count).label('avg_words_per_chunk'),
            db.func.avg(DocumentChunk.char_count).label('avg_chars_per_chunk')
        ).filter(DocumentChunk.document_id == document_id).first()
        
        # Get embedding count
        embedding_count = db.query(VectorEmbedding).filter(
            VectorEmbedding.document_id == document_id
        ).count()
        
        return {
            "document_id": document_id,
            "title": document.title,
            "file_type": document.file_type,
            "file_size": document.file_size,
            "processed": document.processed,
            "statistics": {
                "total_chunks": chunk_stats.total_chunks or 0,
                "total_words": chunk_stats.total_words or 0,
                "total_characters": chunk_stats.total_chars or 0,
                "average_words_per_chunk": float(chunk_stats.avg_words_per_chunk or 0),
                "average_chars_per_chunk": float(chunk_stats.avg_chars_per_chunk or 0),
                "embeddings_created": embedding_count
            },
            "upload_timestamp": document.upload_timestamp,
            "metadata": document.metadata
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting stats for document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
