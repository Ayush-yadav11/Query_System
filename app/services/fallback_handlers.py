"""
Fallback handlers for service failures and graceful degradation
"""

import asyncio
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta

from ..core.logging import logger
from ..core.config import settings
from ..models.database import Document, DocumentChunk, VectorEmbedding, QueryLog
from .cache_service import cache_service

class DocumentProcessingFallback:
    """Fallback mechanisms for document processing failures"""
    
    @staticmethod
    async def simple_text_extraction(file_content: bytes, filename: str) -> Tuple[str, Dict[str, Any]]:
        """
        Simple text extraction fallback when advanced processing fails
        
        Args:
            file_content: Raw file content
            filename: Original filename
            
        Returns:
            Tuple of (extracted text, metadata)
        """
        try:
            # Try to decode as plain text
            text_content = file_content.decode('utf-8', errors='ignore')
            
            # Basic cleanup
            text_content = text_content.replace('\x00', '')  # Remove null bytes
            text_content = '\n'.join(line.strip() for line in text_content.split('\n') if line.strip())
            
            metadata = {
                "extraction_method": "fallback_text_decode",
                "file_size": len(file_content),
                "character_count": len(text_content),
                "word_count": len(text_content.split()),
                "extraction_timestamp": datetime.utcnow().isoformat(),
                "degraded_mode": True,
                "warnings": ["Advanced document processing failed, using simple text extraction"]
            }
            
            logger.warning(f"Using fallback text extraction for {filename}")
            return text_content, metadata
            
        except Exception as e:
            logger.error(f"Fallback text extraction failed: {str(e)}")
            # Return minimal content to prevent complete failure
            return f"Document processing failed for {filename}. Content unavailable.", {
                "extraction_method": "fallback_failed",
                "error": str(e),
                "degraded_mode": True
            }
    
    @staticmethod
    async def basic_chunking(text: str, chunk_size: int = 1000) -> List[Dict[str, Any]]:
        """
        Basic text chunking fallback when smart chunking fails
        
        Args:
            text: Input text
            chunk_size: Target chunk size
            
        Returns:
            List of chunk dictionaries
        """
        try:
            chunks = []
            words = text.split()
            
            current_chunk = []
            current_size = 0
            
            for word in words:
                if current_size + len(word) + 1 > chunk_size and current_chunk:
                    # Create chunk
                    chunk_text = ' '.join(current_chunk)
                    chunks.append({
                        "chunk_index": len(chunks),
                        "content": chunk_text,
                        "content_hash": hashlib.md5(chunk_text.encode()).hexdigest(),
                        "word_count": len(current_chunk),
                        "char_count": len(chunk_text),
                        "metadata": {
                            "chunking_method": "fallback_basic",
                            "degraded_mode": True
                        }
                    })
                    
                    current_chunk = [word]
                    current_size = len(word)
                else:
                    current_chunk.append(word)
                    current_size += len(word) + 1
            
            # Add final chunk
            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    "chunk_index": len(chunks),
                    "content": chunk_text,
                    "content_hash": hashlib.md5(chunk_text.encode()).hexdigest(),
                    "word_count": len(current_chunk),
                    "char_count": len(chunk_text),
                    "metadata": {
                        "chunking_method": "fallback_basic",
                        "degraded_mode": True
                    }
                })
            
            logger.warning(f"Using basic chunking fallback, created {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Basic chunking fallback failed: {str(e)}")
            # Return single chunk as last resort
            return [{
                "chunk_index": 0,
                "content": text[:chunk_size],
                "content_hash": hashlib.md5(text[:chunk_size].encode()).hexdigest(),
                "word_count": len(text[:chunk_size].split()),
                "char_count": len(text[:chunk_size]),
                "metadata": {
                    "chunking_method": "fallback_emergency",
                    "degraded_mode": True,
                    "error": str(e)
                }
            }]

class EmbeddingServiceFallback:
    """Fallback mechanisms for embedding service failures"""
    
    @staticmethod
    async def cached_embeddings_lookup(texts: List[str]) -> Tuple[List[Optional[List[float]]], List[bool]]:
        """
        Look up cached embeddings for texts
        
        Args:
            texts: List of input texts
            
        Returns:
            Tuple of (embeddings list, cache hit flags)
        """
        embeddings = []
        cache_hits = []
        
        for text in texts:
            cache_key = f"embedding:{hashlib.md5(text.encode()).hexdigest()}"
            cached_embedding = await cache_service.get(cache_key)
            
            if cached_embedding:
                embeddings.append(json.loads(cached_embedding))
                cache_hits.append(True)
                logger.debug(f"Found cached embedding for text of length {len(text)}")
            else:
                embeddings.append(None)
                cache_hits.append(False)
        
        return embeddings, cache_hits
    
    @staticmethod
    async def simple_text_similarity(query_text: str, document_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Simple text similarity fallback when vector search fails
        
        Args:
            query_text: Query text
            document_chunks: List of document chunks
            
        Returns:
            List of chunks with similarity scores
        """
        try:
            query_words = set(query_text.lower().split())
            results = []
            
            for chunk in document_chunks:
                chunk_text = chunk.get("content", "")
                chunk_words = set(chunk_text.lower().split())
                
                # Calculate Jaccard similarity
                intersection = len(query_words.intersection(chunk_words))
                union = len(query_words.union(chunk_words))
                similarity_score = intersection / union if union > 0 else 0.0
                
                # Boost score for exact phrase matches
                if query_text.lower() in chunk_text.lower():
                    similarity_score += 0.3
                
                results.append({
                    "chunk_id": chunk.get("chunk_id", "unknown"),
                    "content": chunk_text,
                    "similarity_score": min(similarity_score, 1.0),
                    "metadata": {
                        **chunk.get("metadata", {}),
                        "similarity_method": "fallback_jaccard",
                        "degraded_mode": True
                    }
                })
            
            # Sort by similarity score
            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            
            logger.warning(f"Using simple text similarity fallback, found {len(results)} chunks")
            return results[:10]  # Return top 10 results
            
        except Exception as e:
            logger.error(f"Simple text similarity fallback failed: {str(e)}")
            return []

class LLMServiceFallback:
    """Fallback mechanisms for LLM service failures"""
    
    @staticmethod
    async def template_based_response(question: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Template-based response generation when LLM fails
        
        Args:
            question: User question
            context_chunks: Available context chunks
            
        Returns:
            Response dictionary
        """
        try:
            # Extract relevant text from chunks
            context_text = "\n\n".join([
                chunk.get("content", "")[:500]  # Limit chunk size
                for chunk in context_chunks[:3]  # Use top 3 chunks
            ])
            
            # Generate template response based on question type
            question_lower = question.lower()
            
            if any(word in question_lower for word in ["what", "define", "definition"]):
                answer = f"Based on the available document content, here is the relevant information regarding your question about definitions:\n\n{context_text}"
            elif any(word in question_lower for word in ["how", "procedure", "process"]):
                answer = f"Based on the document, here are the relevant procedures or processes:\n\n{context_text}"
            elif any(word in question_lower for word in ["when", "time", "date"]):
                answer = f"Based on the document, here is the relevant timing information:\n\n{context_text}"
            elif any(word in question_lower for word in ["where", "location", "place"]):
                answer = f"Based on the document, here is the relevant location information:\n\n{context_text}"
            elif any(word in question_lower for word in ["why", "reason", "because"]):
                answer = f"Based on the document, here is the relevant reasoning or explanation:\n\n{context_text}"
            else:
                answer = f"Based on the available document content, here is the relevant information:\n\n{context_text}"
            
            # Add disclaimer
            answer += "\n\n[Note: This response was generated using a simplified fallback method due to service limitations. For more detailed analysis, please try again later.]"
            
            return {
                "answer": answer,
                "confidence_score": 0.3,  # Low confidence for fallback
                "reasoning": "Response generated using template-based fallback due to LLM service unavailability",
                "source_chunks": context_chunks[:3],
                "clause_references": [],
                "degraded_mode": True,
                "fallback_method": "template_based"
            }
            
        except Exception as e:
            logger.error(f"Template-based response fallback failed: {str(e)}")
            return {
                "answer": "I apologize, but I'm unable to process your question at this time due to service limitations. Please try again later.",
                "confidence_score": 0.0,
                "reasoning": "All response generation methods failed",
                "source_chunks": [],
                "clause_references": [],
                "degraded_mode": True,
                "error": str(e)
            }
    
    @staticmethod
    async def cached_similar_response(question: str) -> Optional[Dict[str, Any]]:
        """
        Look for cached responses to similar questions
        
        Args:
            question: User question
            
        Returns:
            Cached response if found, None otherwise
        """
        try:
            # Generate cache key based on question similarity
            question_normalized = ' '.join(sorted(question.lower().split()))
            cache_key = f"similar_response:{hashlib.md5(question_normalized.encode()).hexdigest()}"
            
            cached_response = await cache_service.get(cache_key)
            if cached_response:
                response = json.loads(cached_response)
                response["degraded_mode"] = True
                response["fallback_method"] = "cached_similar"
                response["confidence_score"] = max(0.1, response.get("confidence_score", 0.5) - 0.2)
                
                logger.info(f"Found cached similar response for question: {question[:50]}...")
                return response
            
            return None
            
        except Exception as e:
            logger.error(f"Cached similar response lookup failed: {str(e)}")
            return None

class PartialSuccessHandler:
    """Handler for partial success scenarios in multi-question requests"""
    
    @staticmethod
    async def handle_partial_document_processing(
        error: Exception,
        document_url: str,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Handle partial success in document processing
        
        Args:
            error: The error that occurred
            document_url: Document URL
            **kwargs: Additional arguments
            
        Returns:
            Partial result dictionary
        """
        try:
            logger.warning(f"Handling partial document processing failure: {str(error)}")
            
            # Try to get any cached or previously processed version
            cache_key = f"document:{hashlib.md5(document_url.encode()).hexdigest()}"
            cached_doc = await cache_service.get(cache_key)
            
            if cached_doc:
                doc_data = json.loads(cached_doc)
                doc_data["degraded_mode"] = True
                doc_data["partial_success"] = True
                doc_data["warning"] = "Using cached document data due to processing failure"
                return doc_data
            
            # Return minimal document info
            return {
                "document_id": f"fallback_{hashlib.md5(document_url.encode()).hexdigest()[:8]}",
                "chunks_created": 0,
                "embeddings_created": 0,
                "degraded_mode": True,
                "partial_success": True,
                "error": str(error),
                "warning": "Document processing failed, limited functionality available"
            }
            
        except Exception as fallback_error:
            logger.error(f"Partial document processing handler failed: {str(fallback_error)}")
            raise fallback_error
    
    @staticmethod
    async def handle_partial_question_processing(
        error: Exception,
        questions: List[str],
        processed_answers: List[Dict[str, Any]],
        failed_indices: List[int],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Handle partial success in multi-question processing
        
        Args:
            error: The error that occurred
            questions: Original questions list
            processed_answers: Successfully processed answers
            failed_indices: Indices of failed questions
            **kwargs: Additional arguments
            
        Returns:
            Complete answers list with fallback responses for failed questions
        """
        try:
            logger.warning(f"Handling partial question processing, {len(failed_indices)} questions failed")
            
            complete_answers = processed_answers.copy()
            
            # Generate fallback responses for failed questions
            for idx in failed_indices:
                if idx < len(questions):
                    fallback_answer = {
                        "answer": f"I apologize, but I encountered an error while processing this question: '{questions[idx]}'. Please try rephrasing the question or try again later.",
                        "confidence_score": 0.0,
                        "reasoning": f"Question processing failed due to: {str(error)}",
                        "source_chunks": [],
                        "clause_references": [],
                        "degraded_mode": True,
                        "partial_success": True,
                        "error": str(error)
                    }
                    
                    # Insert at correct position
                    while len(complete_answers) <= idx:
                        complete_answers.append(fallback_answer)
                    
                    if len(complete_answers) > idx:
                        complete_answers[idx] = fallback_answer
            
            return complete_answers
            
        except Exception as fallback_error:
            logger.error(f"Partial question processing handler failed: {str(fallback_error)}")
            # Return basic error responses for all questions
            return [
                {
                    "answer": "Service temporarily unavailable. Please try again later.",
                    "confidence_score": 0.0,
                    "reasoning": "Multiple service failures occurred",
                    "source_chunks": [],
                    "clause_references": [],
                    "degraded_mode": True,
                    "error": str(fallback_error)
                }
                for _ in questions
            ]

# Global fallback handler instances
document_fallback = DocumentProcessingFallback()
embedding_fallback = EmbeddingServiceFallback()
llm_fallback = LLMServiceFallback()
partial_success_handler = PartialSuccessHandler()