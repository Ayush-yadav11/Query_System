"""
Vector database service for embedding storage and retrieval
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import asyncio
import json
import uuid

# Vector database imports
try:
    import pinecone
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

from ..core.config import settings
from ..core.logging import logger

class VectorDatabaseService:
    """Service for managing vector embeddings and similarity search"""
    
    def __init__(self):
        self.dimension = settings.VECTOR_DIMENSION
        self.index_name = settings.PINECONE_INDEX_NAME
        self.top_k = settings.TOP_K_RESULTS
        self.threshold = settings.SIMILARITY_THRESHOLD
        
        # Initialize vector database
        self.pinecone_index = None
        self.faiss_index = None
        self.faiss_id_map = {}  # Map FAISS IDs to chunk IDs
        
        self._initialize_vector_db()
    
    def _initialize_vector_db(self):
        """Initialize vector database (Pinecone or FAISS)"""
        try:
            if PINECONE_AVAILABLE and settings.PINECONE_API_KEY:
                self._initialize_pinecone()
            elif FAISS_AVAILABLE:
                self._initialize_faiss()
            else:
                logger.warning("No vector database available. Install pinecone-client or faiss-cpu")
        except Exception as e:
            logger.error(f"Failed to initialize vector database: {str(e)}")
            # Fallback to in-memory storage
            self.vectors = {}
            self.metadata = {}
    
    def _initialize_pinecone(self):
        """Initialize Pinecone vector database"""
        try:
            pinecone.init(
                api_key=settings.PINECONE_API_KEY,
                environment=settings.PINECONE_ENVIRONMENT
            )
            
            # Check if index exists, create if not
            if self.index_name not in pinecone.list_indexes():
                pinecone.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine"
                )
                logger.info(f"Created Pinecone index: {self.index_name}")
            
            self.pinecone_index = pinecone.Index(self.index_name)
            logger.info("Pinecone initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Pinecone: {str(e)}")
            raise
    
    def _initialize_faiss(self):
        """Initialize FAISS vector database"""
        try:
            # Create FAISS index with cosine similarity
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            logger.info("FAISS initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize FAISS: {str(e)}")
            raise
    
    async def store_embeddings(self, embeddings: List[List[float]], chunk_ids: List[str], 
                              metadata: List[Dict[str, Any]]) -> bool:
        """
        Store embeddings in vector database
        
        Args:
            embeddings: List of embedding vectors
            chunk_ids: List of chunk IDs
            metadata: List of metadata dictionaries
            
        Returns:
            Success status
        """
        try:
            if self.pinecone_index:
                return await self._store_in_pinecone(embeddings, chunk_ids, metadata)
            elif self.faiss_index is not None:
                return await self._store_in_faiss(embeddings, chunk_ids, metadata)
            else:
                # Fallback to in-memory storage
                return await self._store_in_memory(embeddings, chunk_ids, metadata)
                
        except Exception as e:
            logger.error(f"Failed to store embeddings: {str(e)}")
            return False
    
    async def _store_in_pinecone(self, embeddings: List[List[float]], chunk_ids: List[str], 
                                metadata: List[Dict[str, Any]]) -> bool:
        """Store embeddings in Pinecone"""
        try:
            vectors = []
            for i, (embedding, chunk_id, meta) in enumerate(zip(embeddings, chunk_ids, metadata)):
                vectors.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": meta
                })
            
            # Upsert in batches
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.pinecone_index.upsert(vectors=batch)
            
            logger.info(f"Stored {len(embeddings)} embeddings in Pinecone")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store in Pinecone: {str(e)}")
            return False
    
    async def _store_in_faiss(self, embeddings: List[List[float]], chunk_ids: List[str], 
                             metadata: List[Dict[str, Any]]) -> bool:
        """Store embeddings in FAISS"""
        try:
            # Normalize embeddings for cosine similarity
            embeddings_array = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(embeddings_array)
            
            # Add to FAISS index
            start_id = self.faiss_index.ntotal
            self.faiss_index.add(embeddings_array)
            
            # Update ID mapping
            for i, (chunk_id, meta) in enumerate(zip(chunk_ids, metadata)):
                faiss_id = start_id + i
                self.faiss_id_map[faiss_id] = {
                    "chunk_id": chunk_id,
                    "metadata": meta
                }
            
            logger.info(f"Stored {len(embeddings)} embeddings in FAISS")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store in FAISS: {str(e)}")
            return False
    
    async def _store_in_memory(self, embeddings: List[List[float]], chunk_ids: List[str], 
                              metadata: List[Dict[str, Any]]) -> bool:
        """Store embeddings in memory (fallback)"""
        try:
            if not hasattr(self, 'vectors'):
                self.vectors = {}
                self.metadata = {}
            
            for embedding, chunk_id, meta in zip(embeddings, chunk_ids, metadata):
                self.vectors[chunk_id] = np.array(embedding)
                self.metadata[chunk_id] = meta
            
            logger.info(f"Stored {len(embeddings)} embeddings in memory")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store in memory: {str(e)}")
            return False
    
    async def search_similar(self, query_embedding: List[float], top_k: Optional[int] = None,
                           threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            threshold: Similarity threshold
            
        Returns:
            List of similar chunks with scores
        """
        top_k = top_k or self.top_k
        threshold = threshold or self.threshold
        
        try:
            if self.pinecone_index:
                return await self._search_pinecone(query_embedding, top_k, threshold)
            elif self.faiss_index is not None:
                return await self._search_faiss(query_embedding, top_k, threshold)
            else:
                return await self._search_memory(query_embedding, top_k, threshold)
                
        except Exception as e:
            logger.error(f"Failed to search similar embeddings: {str(e)}")
            return []
    
    async def _search_pinecone(self, query_embedding: List[float], top_k: int, 
                              threshold: float) -> List[Dict[str, Any]]:
        """Search in Pinecone"""
        try:
            results = self.pinecone_index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            similar_chunks = []
            for match in results.matches:
                if match.score >= threshold:
                    similar_chunks.append({
                        "chunk_id": match.id,
                        "similarity_score": match.score,
                        "metadata": match.metadata
                    })
            
            logger.info(f"Found {len(similar_chunks)} similar chunks in Pinecone")
            return similar_chunks
            
        except Exception as e:
            logger.error(f"Failed to search Pinecone: {str(e)}")
            return []
    
    async def _search_faiss(self, query_embedding: List[float], top_k: int, 
                           threshold: float) -> List[Dict[str, Any]]:
        """Search in FAISS"""
        try:
            # Normalize query for cosine similarity
            query_array = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(query_array)
            
            # Search
            scores, indices = self.faiss_index.search(query_array, top_k)
            
            similar_chunks = []
            for score, idx in zip(scores[0], indices[0]):
                if idx != -1 and score >= threshold:
                    faiss_data = self.faiss_id_map.get(idx, {})
                    similar_chunks.append({
                        "chunk_id": faiss_data.get("chunk_id", str(idx)),
                        "similarity_score": float(score),
                        "metadata": faiss_data.get("metadata", {})
                    })
            
            logger.info(f"Found {len(similar_chunks)} similar chunks in FAISS")
            return similar_chunks
            
        except Exception as e:
            logger.error(f"Failed to search FAISS: {str(e)}")
            return []
    
    async def _search_memory(self, query_embedding: List[float], top_k: int, 
                            threshold: float) -> List[Dict[str, Any]]:
        """Search in memory (fallback)"""
        try:
            if not hasattr(self, 'vectors') or not self.vectors:
                return []
            
            query_vector = np.array(query_embedding)
            similarities = []
            
            for chunk_id, vector in self.vectors.items():
                # Cosine similarity
                similarity = np.dot(query_vector, vector) / (
                    np.linalg.norm(query_vector) * np.linalg.norm(vector)
                )
                
                if similarity >= threshold:
                    similarities.append({
                        "chunk_id": chunk_id,
                        "similarity_score": float(similarity),
                        "metadata": self.metadata.get(chunk_id, {})
                    })
            
            # Sort by similarity and return top_k
            similarities.sort(key=lambda x: x["similarity_score"], reverse=True)
            similar_chunks = similarities[:top_k]
            
            logger.info(f"Found {len(similar_chunks)} similar chunks in memory")
            return similar_chunks
            
        except Exception as e:
            logger.error(f"Failed to search memory: {str(e)}")
            return []
    
    async def delete_embeddings(self, chunk_ids: List[str]) -> bool:
        """
        Delete embeddings from vector database
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            Success status
        """
        try:
            if self.pinecone_index:
                self.pinecone_index.delete(ids=chunk_ids)
            elif hasattr(self, 'vectors'):
                for chunk_id in chunk_ids:
                    self.vectors.pop(chunk_id, None)
                    self.metadata.pop(chunk_id, None)
            
            logger.info(f"Deleted {len(chunk_ids)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete embeddings: {str(e)}")
            return False

# Global instance
vector_db_service = VectorDatabaseService()
