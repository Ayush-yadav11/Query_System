"""
OpenAI embedding service for generating text embeddings
"""

import asyncio
from typing import List, Dict, Any, Optional
import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.config import settings
from ..core.logging import logger

class EmbeddingService:
    """Service for generating text embeddings using OpenAI"""
    
    def __init__(self):
        # Initialize OpenAI client
        openai.api_key = settings.OPENAI_API_KEY
        self.model = settings.EMBEDDING_MODEL
        self.max_tokens = 8191  # Maximum tokens for text-embedding-ada-002
        self.batch_size = 100   # Process embeddings in batches
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        try:
            # Truncate text if too long
            if len(text) > self.max_tokens * 4:  # Rough estimation: 1 token ≈ 4 chars
                text = text[:self.max_tokens * 4]
            
            response = await openai.Embedding.acreate(
                model=self.model,
                input=text
            )
            
            embedding = response['data'][0]['embedding']
            logger.debug(f"Generated embedding for text of length {len(text)}")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        try:
            # Truncate texts if too long
            processed_texts = []
            for text in texts:
                if len(text) > self.max_tokens * 4:
                    text = text[:self.max_tokens * 4]
                processed_texts.append(text)
            
            response = await openai.Embedding.acreate(
                model=self.model,
                input=processed_texts
            )
            
            embeddings = [item['embedding'] for item in response['data']]
            logger.info(f"Generated {len(embeddings)} embeddings in batch")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise
    
    async def generate_embeddings_for_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for document chunks
        
        Args:
            chunks: List of text chunks with metadata
            
        Returns:
            List of chunks with embeddings
        """
        try:
            # Extract texts from chunks
            texts = [chunk['content'] for chunk in chunks]
            
            # Process in batches
            all_embeddings = []
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_embeddings = await self.generate_embeddings_batch(batch_texts)
                all_embeddings.extend(batch_embeddings)
                
                # Add small delay between batches to respect rate limits
                if i + self.batch_size < len(texts):
                    await asyncio.sleep(1)
            
            # Add embeddings to chunks
            chunks_with_embeddings = []
            for chunk, embedding in zip(chunks, all_embeddings):
                chunk_with_embedding = chunk.copy()
                chunk_with_embedding['embedding'] = embedding
                chunks_with_embeddings.append(chunk_with_embedding)
            
            logger.info(f"Generated embeddings for {len(chunks_with_embeddings)} chunks")
            return chunks_with_embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings for chunks: {str(e)}")
            raise
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate number of tokens in text
        
        Args:
            text: Input text
            
        Returns:
            Estimated token count
        """
        # Rough estimation: 1 token ≈ 4 characters for English text
        return len(text) // 4
    
    def truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        """
        Truncate text to fit within token limit
        
        Args:
            text: Input text
            max_tokens: Maximum tokens (default: model limit)
            
        Returns:
            Truncated text
        """
        max_tokens = max_tokens or self.max_tokens
        max_chars = max_tokens * 4  # Rough estimation
        
        if len(text) <= max_chars:
            return text
        
        # Truncate and try to end at sentence boundary
        truncated = text[:max_chars]
        last_sentence = max(
            truncated.rfind('.'),
            truncated.rfind('!'),
            truncated.rfind('?')
        )
        
        if last_sentence > max_chars * 0.8:  # If sentence boundary is close enough
            return truncated[:last_sentence + 1]
        else:
            return truncated

# Global instance
embedding_service = EmbeddingService()
