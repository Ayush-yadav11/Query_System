"""
Gemini embedding service for generating text embeddings
"""

import asyncio
from typing import List, Dict, Any, Optional, Tuple
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.config import settings
from ..core.logging import logger
from ..core.token_monitor import token_monitor, TokenUsage
from .parallel_processor import parallel_processor, ProcessingMode
from .cache_service import cache_service

class EmbeddingService:
    """Service for generating text embeddings using Google Gemini"""
    
    def __init__(self):
        # Initialize Gemini client
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = settings.EMBEDDING_MODEL
        self.max_tokens = 2048  # Maximum tokens for Gemini embeddings
        self.batch_size = 100   # Process embeddings in batches
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embedding(self, text: str) -> Tuple[List[float], TokenUsage]:
        """
        Generate embedding for a single text with token monitoring
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (embedding vector, token usage)
        """
        try:
            # Estimate tokens before processing
            estimated_tokens = token_monitor.estimate_tokens(text, self.model)
            
            # Check budget
            can_proceed, budget_message = token_monitor.check_budget(estimated_tokens)
            if not can_proceed:
                raise ValueError(f"Token budget exceeded: {budget_message}")
            
            # Optimize text if needed
            optimized_text = token_monitor.optimize_text_for_tokens(text, self.max_tokens, self.model)
            actual_tokens = token_monitor.estimate_tokens(optimized_text, self.model)
            
            response = await asyncio.to_thread(
                genai.embed_content,
                model=self.model,
                content=optimized_text,
                task_type="retrieval_document"
            )
            
            # Handle different response formats
            if isinstance(response, dict) and 'embedding' in response:
                embedding = response['embedding']
            else:
                # For newer API versions, response might be different
                embedding = response.embedding if hasattr(response, 'embedding') else response
            
            # Record actual usage
            usage = token_monitor.record_usage(
                prompt_tokens=actual_tokens,
                completion_tokens=0,
                model=self.model,
                operation_type="embedding"
            )
            
            logger.debug(f"Generated embedding for text of length {len(optimized_text)}, tokens: {actual_tokens}")
            return embedding, usage
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embeddings_batch(self, texts: List[str]) -> Tuple[List[List[float]], List[TokenUsage]]:
        """
        Generate embeddings for a batch of texts with token monitoring
        
        Args:
            texts: List of input texts
            
        Returns:
            Tuple of (list of embedding vectors, list of token usage records)
        """
        try:
            # Estimate total tokens for batch
            total_estimated_tokens = sum(token_monitor.estimate_tokens(text, self.model) for text in texts)
            
            # Check budget
            can_proceed, budget_message = token_monitor.check_budget(total_estimated_tokens)
            if not can_proceed:
                raise ValueError(f"Token budget exceeded for batch: {budget_message}")
            
            # Optimize texts if needed
            processed_texts = []
            token_usages = []
            
            for text in texts:
                optimized_text = token_monitor.optimize_text_for_tokens(text, self.max_tokens, self.model)
                processed_texts.append(optimized_text)
            
            # Gemini doesn't support batch embeddings, so process individually
            embeddings = []
            for text in processed_texts:
                response = await asyncio.to_thread(
                    genai.embed_content,
                    model=self.model,
                    content=text,
                    task_type="retrieval_document"
                )
                
                # Handle different response formats
                if isinstance(response, dict) and 'embedding' in response:
                    embedding = response['embedding']
                else:
                    embedding = response.embedding if hasattr(response, 'embedding') else response
                    
                embeddings.append(embedding)
                # Small delay to respect rate limits
                await asyncio.sleep(0.1)
            
            # Record usage for each text in batch
            for text in processed_texts:
                actual_tokens = token_monitor.estimate_tokens(text, self.model)
                usage = token_monitor.record_usage(
                    prompt_tokens=actual_tokens,
                    completion_tokens=0,
                    model=self.model,
                    operation_type="embedding_batch"
                )
                token_usages.append(usage)
            
            logger.info(f"Generated {len(embeddings)} embeddings in batch, total tokens: {sum(u.total_tokens for u in token_usages)}")
            return embeddings, token_usages
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise
    
    async def generate_embeddings_for_chunks(self, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[TokenUsage]]:
        """
        Generate embeddings for document chunks with token monitoring and caching
        
        Args:
            chunks: List of text chunks with metadata
            
        Returns:
            Tuple of (list of chunks with embeddings, list of token usage records)
        """
        try:
            # Check if we can use cached embeddings
            document_id = chunks[0].get('metadata', {}).get('document_id') if chunks else None
            content_hash = None
            
            if document_id:
                # Generate content hash for all chunks
                combined_content = ''.join(chunk['content'] for chunk in chunks)
                content_hash = cache_service.generate_file_hash(combined_content.encode())
                
                # Try to get cached embeddings
                cached_embeddings = await cache_service.get_document_embeddings(document_id, content_hash)
                if cached_embeddings and len(cached_embeddings) == len(chunks):
                    logger.info(f"Using cached embeddings for document {document_id}: {len(cached_embeddings)} embeddings")
                    
                    # Add embeddings to chunks
                    chunks_with_embeddings = []
                    for chunk, embedding in zip(chunks, cached_embeddings):
                        chunk_with_embedding = chunk.copy()
                        chunk_with_embedding['embedding'] = embedding
                        chunks_with_embeddings.append(chunk_with_embedding)
                    
                    # Return with empty token usage since we used cache
                    return chunks_with_embeddings, []
            
            # Generate embeddings if not cached
            texts = [chunk['content'] for chunk in chunks]
            
            # Process in batches
            all_embeddings = []
            all_token_usages = []
            
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_embeddings, batch_usages = await self.generate_embeddings_batch(batch_texts)
                all_embeddings.extend(batch_embeddings)
                all_token_usages.extend(batch_usages)
                
                # Add small delay between batches to respect rate limits
                if i + self.batch_size < len(texts):
                    await asyncio.sleep(1)
            
            # Cache the embeddings if we have document info
            if document_id and content_hash:
                await cache_service.cache_document_embeddings(document_id, content_hash, all_embeddings)
            
            # Add embeddings to chunks
            chunks_with_embeddings = []
            for chunk, embedding in zip(chunks, all_embeddings):
                chunk_with_embedding = chunk.copy()
                chunk_with_embedding['embedding'] = embedding
                chunks_with_embeddings.append(chunk_with_embedding)
            
            total_tokens = sum(usage.total_tokens for usage in all_token_usages)
            total_cost = sum(usage.estimated_cost for usage in all_token_usages)
            
            logger.info(f"Generated embeddings for {len(chunks_with_embeddings)} chunks, "
                       f"total tokens: {total_tokens}, estimated cost: ${total_cost:.4f}")
            return chunks_with_embeddings, all_token_usages
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings for chunks: {str(e)}")
            raise
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate number of tokens in text using token monitor
        
        Args:
            text: Input text
            
        Returns:
            Estimated token count
        """
        return token_monitor.estimate_tokens(text, self.model)
    
    def truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        """
        Truncate text to fit within token limit using token monitor
        
        Args:
            text: Input text
            max_tokens: Maximum tokens (default: model limit)
            
        Returns:
            Truncated text
        """
        max_tokens = max_tokens or self.max_tokens
        return token_monitor.optimize_text_for_tokens(text, max_tokens, self.model)
    
    async def generate_embeddings_optimized(self, texts: List[str], 
                                          max_tokens_per_text: Optional[int] = None) -> Tuple[List[List[float]], Dict[str, Any]]:
        """
        Generate embeddings with comprehensive optimization and monitoring
        
        Args:
            texts: List of input texts
            max_tokens_per_text: Maximum tokens per text (optional)
            
        Returns:
            Tuple of (embeddings, optimization metadata)
        """
        try:
            start_time = asyncio.get_event_loop().time()
            
            # Pre-process and optimize texts
            optimized_texts = []
            original_token_counts = []
            optimized_token_counts = []
            
            for text in texts:
                original_tokens = self.estimate_tokens(text)
                original_token_counts.append(original_tokens)
                
                if max_tokens_per_text and original_tokens > max_tokens_per_text:
                    optimized_text = self.truncate_text(text, max_tokens_per_text)
                else:
                    optimized_text = text
                
                optimized_texts.append(optimized_text)
                optimized_token_counts.append(self.estimate_tokens(optimized_text))
            
            # Generate embeddings with monitoring
            embeddings, token_usages = await self.generate_embeddings_for_chunks([
                {"content": text} for text in optimized_texts
            ])
            
            # Extract just the embeddings
            embedding_vectors = [chunk['embedding'] for chunk in embeddings]
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            # Compile optimization metadata
            metadata = {
                "processing_time": processing_time,
                "original_total_tokens": sum(original_token_counts),
                "optimized_total_tokens": sum(optimized_token_counts),
                "tokens_saved": sum(original_token_counts) - sum(optimized_token_counts),
                "total_cost": sum(usage.estimated_cost for usage in token_usages),
                "texts_processed": len(texts),
                "texts_optimized": sum(1 for orig, opt in zip(original_token_counts, optimized_token_counts) if orig != opt),
                "average_tokens_per_text": sum(optimized_token_counts) / len(optimized_token_counts) if optimized_token_counts else 0,
                "budget_status": token_monitor.get_budget_status()
            }
            
            logger.info(f"Optimized embedding generation: {metadata['texts_processed']} texts, "
                       f"{metadata['tokens_saved']} tokens saved, ${metadata['total_cost']:.4f} cost")
            
            return embedding_vectors, metadata
            
        except Exception as e:
            logger.error(f"Failed to generate optimized embeddings: {str(e)}")
            raise
    
    def get_token_usage_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get token usage statistics for embedding operations"""
        return token_monitor.get_usage_stats(hours)
    
    async def generate_embeddings_parallel_optimized(
        self, 
        texts: List[str], 
        max_concurrent_batches: int = 3,
        batch_size: int = 20
    ) -> Tuple[List[List[float]], Dict[str, Any]]:
        """
        Generate embeddings with parallel batch processing and optimization
        
        Args:
            texts: List of texts to embed
            max_concurrent_batches: Maximum number of concurrent API calls
            batch_size: Size of each batch for API calls
            
        Returns:
            Tuple of (embeddings, processing_metadata)
        """
        start_time = asyncio.get_event_loop().time()
        
        # Pre-process and optimize texts
        optimized_texts = []
        original_token_counts = []
        
        for text in texts:
            original_tokens = self.estimate_tokens(text)
            original_token_counts.append(original_tokens)
            
            # Optimize text if needed
            if original_tokens > self.max_tokens:
                optimized_text = self.truncate_text(text, self.max_tokens)
            else:
                optimized_text = text
            
            optimized_texts.append(optimized_text)
        
        # Define batch embedding generator
        async def generate_batch_embeddings(text_batch: List[str]) -> List[List[float]]:
            """Generate embeddings for a batch of texts"""
            try:
                embeddings, _ = await self.generate_embeddings_batch(text_batch)
                return embeddings
            except Exception as e:
                logger.error(f"Failed to generate embeddings for batch: {str(e)}")
                # Return zero embeddings as fallback
                return [[0.0] * 1536] * len(text_batch)
        
        # Use parallel processor for batch processing
        embeddings, processing_stats = await parallel_processor.generate_embeddings_parallel(
            optimized_texts,
            generate_batch_embeddings,
            batch_size=batch_size
        )
        
        processing_time = asyncio.get_event_loop().time() - start_time
        
        # Compile metadata
        metadata = {
            "processing_time": processing_time,
            "texts_processed": len(texts),
            "original_total_tokens": sum(original_token_counts),
            "optimized_total_tokens": sum(self.estimate_tokens(text) for text in optimized_texts),
            "tokens_saved": sum(original_token_counts) - sum(self.estimate_tokens(text) for text in optimized_texts),
            "batch_processing_stats": {
                "total_tasks": processing_stats.total_tasks,
                "successful_tasks": processing_stats.successful_tasks,
                "failed_tasks": processing_stats.failed_tasks,
                "throughput_per_second": processing_stats.throughput_per_second,
                "average_task_time": processing_stats.average_task_time
            },
            "parallel_efficiency": processing_stats.throughput_per_second * processing_time / len(texts) if len(texts) > 0 else 0,
            "resource_utilization": parallel_processor.get_resource_status()
        }
        
        logger.info(f"Parallel embedding generation completed: {len(texts)} texts, "
                   f"{processing_stats.successful_tasks}/{processing_stats.total_tasks} batches successful, "
                   f"{processing_time:.2f}s total, {processing_stats.throughput_per_second:.2f} batches/sec")
        
        return embeddings, metadata

# Global instance
embedding_service = EmbeddingService()
