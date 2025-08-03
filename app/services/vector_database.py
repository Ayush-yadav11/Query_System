"""
Vector database service for embedding storage and retrieval with hybrid similarity scoring
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Set
import asyncio
import json
import uuid
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum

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


class SimilarityMethod(Enum):
    """Similarity scoring methods"""
    SEMANTIC_ONLY = "semantic_only"
    KEYWORD_ONLY = "keyword_only"
    HYBRID = "hybrid"
    MULTI_FACTOR = "multi_factor"


@dataclass
class SimilarityScore:
    """Comprehensive similarity scoring"""
    chunk_id: str
    semantic_score: float
    keyword_score: float
    structure_score: float
    position_score: float
    metadata_score: float
    final_score: float
    ranking_factors: Dict[str, float]


@dataclass
class SearchResult:
    """Enhanced search result with detailed scoring"""
    chunk_id: str
    content: str
    similarity_score: float
    metadata: Dict[str, Any]
    scoring_details: SimilarityScore
    rank: int

class VectorDatabaseService:
    """Service for managing vector embeddings and similarity search with hybrid scoring"""
    
    def __init__(self):
        self.dimension = settings.VECTOR_DIMENSION
        self.index_name = settings.PINECONE_INDEX_NAME
        self.top_k = settings.TOP_K_RESULTS
        self.threshold = settings.SIMILARITY_THRESHOLD
        
        # Hybrid scoring weights
        self.semantic_weight = 0.6
        self.keyword_weight = 0.2
        self.structure_weight = 0.1
        self.position_weight = 0.05
        self.metadata_weight = 0.05
        
        # Initialize vector database
        self.pinecone_index = None
        self.faiss_index = None
        self.faiss_id_map = {}  # Map FAISS IDs to chunk IDs
        
        # Cache for processed queries and results
        self._query_cache = {}
        self._max_cache_size = 1000
        self._cache_hit_count = 0
        self._cache_miss_count = 0
        
        # Advanced caching for optimized results
        self._optimization_cache = {}
        self._duplicate_detection_cache = {}
        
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
        Search for similar embeddings (backward compatibility)
        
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
    
    async def search_with_hybrid_scoring(self, query_text: str, query_embedding: List[float],
                                       top_k: Optional[int] = None, threshold: Optional[float] = None,
                                       method: SimilarityMethod = SimilarityMethod.HYBRID,
                                       metadata_filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """
        Search with hybrid similarity scoring combining multiple factors
        
        Args:
            query_text: Original query text for keyword matching
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            threshold: Similarity threshold
            method: Similarity scoring method
            metadata_filters: Optional metadata filters
            
        Returns:
            List of enhanced search results with detailed scoring
        """
        top_k = top_k or self.top_k
        threshold = threshold or self.threshold
        
        # Check cache first
        cache_key = self._generate_cache_key(query_text, method, metadata_filters, top_k)
        cached_results = self._get_cached_results(cache_key)
        if cached_results is not None:
            logger.debug(f"Returning cached results for query: {query_text[:50]}...")
            return cached_results
        
        try:
            # Get initial semantic search results (expanded to allow for re-ranking)
            expanded_top_k = min(top_k * 3, 100)  # Get more candidates for re-ranking
            initial_results = await self._get_initial_candidates(
                query_embedding, expanded_top_k, threshold * 0.5  # Lower threshold for candidates
            )
            
            if not initial_results:
                return []
            
            # Apply metadata filtering if specified
            if metadata_filters:
                initial_results = self._apply_metadata_filters(initial_results, metadata_filters)
            
            # Calculate hybrid scores
            scored_results = await self._calculate_hybrid_scores(
                initial_results, query_text, query_embedding, method
            )
            
            # Rank and select top results
            final_results = self._rank_and_select_results(scored_results, top_k, threshold)
            
            # Cache results
            self._cache_results(cache_key, final_results)
            
            logger.info(f"Hybrid search returned {len(final_results)} results using {method.value} method")
            return final_results
            
        except Exception as e:
            logger.error(f"Failed to perform hybrid search: {str(e)}")
            return []
    
    async def _get_initial_candidates(self, query_embedding: List[float], 
                                    top_k: int, threshold: float) -> List[Dict[str, Any]]:
        """Get initial candidates from vector database"""
        if self.pinecone_index:
            return await self._search_pinecone(query_embedding, top_k, threshold)
        elif self.faiss_index is not None:
            return await self._search_faiss(query_embedding, top_k, threshold)
        else:
            return await self._search_memory(query_embedding, top_k, threshold)
    
    def _apply_metadata_filters(self, results: List[Dict[str, Any]], 
                               filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Apply metadata-based filtering"""
        filtered_results = []
        
        for result in results:
            metadata = result.get('metadata', {})
            include_result = True
            
            for filter_key, filter_value in filters.items():
                if filter_key not in metadata:
                    include_result = False
                    break
                
                metadata_value = metadata[filter_key]
                
                # Handle different filter types
                if isinstance(filter_value, list):
                    # Include if metadata value is in the list
                    if metadata_value not in filter_value:
                        include_result = False
                        break
                elif isinstance(filter_value, dict):
                    # Range or comparison filters
                    if 'min' in filter_value and metadata_value < filter_value['min']:
                        include_result = False
                        break
                    if 'max' in filter_value and metadata_value > filter_value['max']:
                        include_result = False
                        break
                else:
                    # Exact match
                    if metadata_value != filter_value:
                        include_result = False
                        break
            
            if include_result:
                filtered_results.append(result)
        
        logger.debug(f"Filtered {len(results)} results to {len(filtered_results)} using metadata filters")
        return filtered_results
    
    async def _calculate_hybrid_scores(self, results: List[Dict[str, Any]], query_text: str,
                                     query_embedding: List[float], method: SimilarityMethod) -> List[SimilarityScore]:
        """Calculate hybrid similarity scores"""
        scored_results = []
        query_words = self._extract_keywords(query_text)
        
        for i, result in enumerate(results):
            chunk_id = result.get('chunk_id', f'chunk_{i}')
            content = result.get('content', '')
            metadata = result.get('metadata', {})
            semantic_score = result.get('similarity_score', 0.0)
            
            # Calculate different scoring components
            keyword_score = self._calculate_keyword_score(content, query_words)
            structure_score = self._calculate_structure_score(content, metadata)
            position_score = self._calculate_position_score_from_metadata(metadata)
            metadata_score = self._calculate_metadata_relevance(metadata, query_text)
            
            # Calculate final score based on method
            final_score = self._combine_scores(
                semantic_score, keyword_score, structure_score, 
                position_score, metadata_score, method
            )
            
            scoring_details = SimilarityScore(
                chunk_id=chunk_id,
                semantic_score=semantic_score,
                keyword_score=keyword_score,
                structure_score=structure_score,
                position_score=position_score,
                metadata_score=metadata_score,
                final_score=final_score,
                ranking_factors={
                    'semantic_weight': self.semantic_weight,
                    'keyword_weight': self.keyword_weight,
                    'structure_weight': self.structure_weight,
                    'position_weight': self.position_weight,
                    'metadata_weight': self.metadata_weight,
                    'method': method.value
                }
            )
            
            scored_results.append(scoring_details)
        
        return scored_results
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract meaningful keywords from query text"""
        # Remove common stop words and extract meaningful terms
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
            'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'what', 'when', 'where', 'why', 'how', 'who', 'which', 'that', 'this', 'these', 'those'
        }
        
        # Clean and tokenize text
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        keywords = {word for word in words if word not in stop_words}
        
        return keywords
    
    def _calculate_keyword_score(self, content: str, query_keywords: Set[str]) -> float:
        """Calculate keyword-based similarity score"""
        if not query_keywords:
            return 0.0
        
        content_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', content.lower()))
        
        if not content_words:
            return 0.0
        
        # Calculate keyword overlap
        intersection = query_keywords.intersection(content_words)
        union = query_keywords.union(content_words)
        
        # Jaccard similarity with boost for exact matches
        jaccard_score = len(intersection) / len(union) if union else 0.0
        
        # Boost for exact phrase matches
        phrase_boost = 0.0
        content_lower = content.lower()
        for keyword in query_keywords:
            if keyword in content_lower:
                phrase_boost += 0.1
        
        # TF-IDF-like scoring for important terms
        tf_score = 0.0
        content_word_counts = Counter(content_words)
        for keyword in intersection:
            tf = content_word_counts[keyword] / len(content_words)
            tf_score += tf
        
        # Combine scores
        final_score = (jaccard_score * 0.5) + (phrase_boost * 0.3) + (tf_score * 0.2)
        return min(1.0, final_score)
    
    def _calculate_structure_score(self, content: str, metadata: Dict[str, Any]) -> float:
        """Calculate structure-based relevance score"""
        score = 0.0
        
        # Boost for structured content indicators
        structure_indicators = {
            'headers': r'^#+\s',  # Markdown headers
            'lists': r'^\s*[-*+]\s',  # List items
            'numbers': r'^\s*\d+\.',  # Numbered lists
            'tables': r'\|.*\|',  # Table rows
            'code': r'```|`[^`]+`',  # Code blocks
            'emphasis': r'\*\*.*\*\*|__.*__'  # Bold text
        }
        
        for indicator_type, pattern in structure_indicators.items():
            if re.search(pattern, content, re.MULTILINE):
                score += 0.1
        
        # Boost based on metadata structure information
        if metadata.get('is_header', False):
            score += 0.3
        if metadata.get('is_table', False):
            score += 0.2
        if metadata.get('has_formatting', False):
            score += 0.1
        
        # Consider chunk length (moderate length preferred)
        content_length = len(content)
        if 100 <= content_length <= 500:
            score += 0.1
        elif 50 <= content_length <= 1000:
            score += 0.05
        
        return min(1.0, score)
    
    def _calculate_position_score_from_metadata(self, metadata: Dict[str, Any]) -> float:
        """Calculate position-based score from metadata"""
        score = 0.5  # Default neutral score
        
        # Page-based scoring
        if 'page_number' in metadata and 'total_pages' in metadata:
            page_num = metadata['page_number']
            total_pages = metadata['total_pages']
            
            if total_pages > 1:
                # Slight preference for earlier pages
                page_ratio = page_num / total_pages
                score += (1.0 - page_ratio) * 0.2
        
        # Section-based scoring
        if 'section_type' in metadata:
            section_type = metadata['section_type'].lower()
            section_boosts = {
                'introduction': 0.2,
                'summary': 0.3,
                'conclusion': 0.2,
                'abstract': 0.3,
                'executive_summary': 0.3,
                'key_points': 0.2,
                'important': 0.2
            }
            score += section_boosts.get(section_type, 0.0)
        
        # Document structure position
        if 'chunk_index' in metadata and 'total_chunks' in metadata:
            chunk_index = metadata['chunk_index']
            total_chunks = metadata['total_chunks']
            
            if total_chunks > 1:
                # U-shaped preference (beginning and end chunks)
                normalized_pos = chunk_index / (total_chunks - 1)
                u_score = 1.0 - (4 * (normalized_pos - 0.5) ** 2)
                score += u_score * 0.1
        
        return min(1.0, max(0.0, score))
    
    def _calculate_metadata_relevance(self, metadata: Dict[str, Any], query_text: str) -> float:
        """Calculate metadata-based relevance score"""
        score = 0.0
        query_lower = query_text.lower()
        
        # Check for query terms in metadata fields
        searchable_fields = ['title', 'section_title', 'category', 'tags', 'keywords']
        
        for field in searchable_fields:
            if field in metadata:
                field_value = str(metadata[field]).lower()
                
                # Exact matches in metadata are highly relevant
                if query_lower in field_value or field_value in query_lower:
                    score += 0.3
                
                # Partial word matches
                query_words = set(query_lower.split())
                field_words = set(field_value.split())
                overlap = query_words.intersection(field_words)
                
                if overlap:
                    score += len(overlap) / len(query_words) * 0.2
        
        # Boost for high-confidence metadata
        if metadata.get('confidence_score', 0) > 0.8:
            score += 0.1
        
        # Boost for recent or important documents
        if metadata.get('is_recent', False):
            score += 0.05
        if metadata.get('importance_score', 0) > 0.7:
            score += 0.1
        
        return min(1.0, score)
    
    def _combine_scores(self, semantic: float, keyword: float, structure: float,
                       position: float, metadata: float, method: SimilarityMethod) -> float:
        """Combine different scores based on the selected method"""
        if method == SimilarityMethod.SEMANTIC_ONLY:
            return semantic
        
        elif method == SimilarityMethod.KEYWORD_ONLY:
            return keyword
        
        elif method == SimilarityMethod.HYBRID:
            # Simple hybrid of semantic and keyword
            return (semantic * 0.7) + (keyword * 0.3)
        
        elif method == SimilarityMethod.MULTI_FACTOR:
            # Full multi-factor scoring
            return (
                semantic * self.semantic_weight +
                keyword * self.keyword_weight +
                structure * self.structure_weight +
                position * self.position_weight +
                metadata * self.metadata_weight
            )
        
        else:
            return semantic
    
    def _rank_and_select_results(self, scored_results: List[SimilarityScore], 
                               top_k: int, threshold: float) -> List[SearchResult]:
        """Rank results by final score and select top results"""
        # Filter by threshold and sort by final score
        filtered_results = [
            result for result in scored_results 
            if result.final_score >= threshold
        ]
        
        filtered_results.sort(key=lambda x: x.final_score, reverse=True)
        
        # Select top k results
        top_results = filtered_results[:top_k]
        
        # Convert to SearchResult objects
        search_results = []
        for rank, scored_result in enumerate(top_results, 1):
            # Find original result data
            original_result = None
            if self.pinecone_index:
                # For Pinecone, we'd need to fetch the original data
                # This is a simplified version
                original_result = {
                    'chunk_id': scored_result.chunk_id,
                    'content': '',  # Would be fetched from storage
                    'metadata': {}
                }
            elif hasattr(self, 'vectors') and hasattr(self, 'metadata'):
                # For in-memory storage
                original_result = {
                    'chunk_id': scored_result.chunk_id,
                    'content': '',  # Would need to be stored separately
                    'metadata': self.metadata.get(scored_result.chunk_id, {})
                }
            
            if original_result:
                search_result = SearchResult(
                    chunk_id=scored_result.chunk_id,
                    content=original_result.get('content', ''),
                    similarity_score=scored_result.final_score,
                    metadata=original_result.get('metadata', {}),
                    scoring_details=scored_result,
                    rank=rank
                )
                search_results.append(search_result)
        
        return search_results
    
    def _generate_cache_key(self, query_text: str, method: SimilarityMethod,
                          metadata_filters: Optional[Dict[str, Any]], top_k: int) -> str:
        """Generate cache key for query results"""
        import hashlib
        
        key_components = [
            query_text,
            method.value,
            str(sorted(metadata_filters.items()) if metadata_filters else ''),
            str(top_k)
        ]
        
        key_string = '|'.join(key_components)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _cache_results(self, cache_key: str, results: List[SearchResult]):
        """Cache search results with metadata"""
        if len(self._query_cache) >= self._max_cache_size:
            # Remove oldest entries (simple FIFO)
            oldest_key = next(iter(self._query_cache))
            del self._query_cache[oldest_key]
        
        # Store results with timestamp and metadata
        import time
        self._query_cache[cache_key] = {
            'results': results,
            'timestamp': time.time(),
            'hit_count': 0
        }
    
    def _get_cached_results(self, cache_key: str, max_age_seconds: int = 3600) -> Optional[List[SearchResult]]:
        """Get cached results if they exist and are not expired"""
        if cache_key not in self._query_cache:
            self._cache_miss_count += 1
            return None
        
        import time
        cached_data = self._query_cache[cache_key]
        
        # Check if cache entry is expired
        if time.time() - cached_data['timestamp'] > max_age_seconds:
            del self._query_cache[cache_key]
            self._cache_miss_count += 1
            return None
        
        # Update hit count and return results
        cached_data['hit_count'] += 1
        self._cache_hit_count += 1
        return cached_data['results']
    
    def cache_optimized_results(self, results_key: str, optimized_results: List[Dict[str, Any]]):
        """Cache optimized search results"""
        if len(self._optimization_cache) >= self._max_cache_size // 2:
            # Remove oldest entries
            oldest_key = next(iter(self._optimization_cache))
            del self._optimization_cache[oldest_key]
        
        import time
        self._optimization_cache[results_key] = {
            'results': optimized_results,
            'timestamp': time.time()
        }
    
    def get_cached_optimized_results(self, results_key: str, max_age_seconds: int = 1800) -> Optional[List[Dict[str, Any]]]:
        """Get cached optimized results"""
        if results_key not in self._optimization_cache:
            return None
        
        import time
        cached_data = self._optimization_cache[results_key]
        
        if time.time() - cached_data['timestamp'] > max_age_seconds:
            del self._optimization_cache[results_key]
            return None
        
        return cached_data['results']
    
    def cache_duplicate_detection(self, content_hash: str, duplicates: Dict[str, List[str]]):
        """Cache duplicate detection results"""
        if len(self._duplicate_detection_cache) >= self._max_cache_size // 4:
            oldest_key = next(iter(self._duplicate_detection_cache))
            del self._duplicate_detection_cache[oldest_key]
        
        import time
        self._duplicate_detection_cache[content_hash] = {
            'duplicates': duplicates,
            'timestamp': time.time()
        }
    
    def get_cached_duplicate_detection(self, content_hash: str, max_age_seconds: int = 7200) -> Optional[Dict[str, List[str]]]:
        """Get cached duplicate detection results"""
        if content_hash not in self._duplicate_detection_cache:
            return None
        
        import time
        cached_data = self._duplicate_detection_cache[content_hash]
        
        if time.time() - cached_data['timestamp'] > max_age_seconds:
            del self._duplicate_detection_cache[content_hash]
            return None
        
        return cached_data['duplicates']
    
    def clear_cache(self):
        """Clear all caches"""
        self._query_cache.clear()
        self._optimization_cache.clear()
        self._duplicate_detection_cache.clear()
        self._cache_hit_count = 0
        self._cache_miss_count = 0
        logger.info("All caches cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics"""
        total_requests = self._cache_hit_count + self._cache_miss_count
        hit_rate = (self._cache_hit_count / total_requests * 100) if total_requests > 0 else 0
        
        return {
            'query_cache_size': len(self._query_cache),
            'optimization_cache_size': len(self._optimization_cache),
            'duplicate_cache_size': len(self._duplicate_detection_cache),
            'cache_hits': self._cache_hit_count,
            'cache_misses': self._cache_miss_count,
            'hit_rate_percent': round(hit_rate, 2),
            'total_requests': total_requests
        }
    
    async def rank_chunks_by_relevance(self, chunks: List[Dict[str, Any]], query_text: str,
                                     query_embedding: List[float], 
                                     ranking_strategy: str = "comprehensive") -> List[Dict[str, Any]]:
        """
        Rank chunks based on relevance and document position
        
        Args:
            chunks: List of document chunks to rank
            query_text: Original query text
            query_embedding: Query embedding vector
            ranking_strategy: Strategy for ranking ("relevance", "position", "comprehensive")
            
        Returns:
            Ranked list of chunks with enhanced metadata
        """
        if not chunks:
            return []
        
        try:
            ranked_chunks = []
            query_keywords = self._extract_keywords(query_text)
            
            for i, chunk in enumerate(chunks):
                # Calculate various scoring components
                semantic_score = chunk.get('similarity_score', 0.0)
                keyword_score = self._calculate_keyword_score(
                    chunk.get('content', ''), query_keywords
                )
                structure_score = self._calculate_structure_score(
                    chunk.get('content', ''), chunk.get('metadata', {})
                )
                position_score = self._calculate_position_score_from_metadata(
                    chunk.get('metadata', {})
                )
                metadata_score = self._calculate_metadata_relevance(
                    chunk.get('metadata', {}), query_text
                )
                
                # Calculate document-level position score
                doc_position_score = self._calculate_document_position_score(chunk, i, len(chunks))
                
                # Combine scores based on strategy
                if ranking_strategy == "relevance":
                    final_score = semantic_score
                elif ranking_strategy == "position":
                    final_score = (position_score * 0.7) + (doc_position_score * 0.3)
                else:  # comprehensive
                    final_score = (
                        semantic_score * 0.4 +
                        keyword_score * 0.2 +
                        structure_score * 0.15 +
                        position_score * 0.1 +
                        doc_position_score * 0.1 +
                        metadata_score * 0.05
                    )
                
                # Enhance chunk with ranking information
                enhanced_chunk = chunk.copy()
                enhanced_chunk.update({
                    'ranking_score': final_score,
                    'semantic_score': semantic_score,
                    'keyword_score': keyword_score,
                    'structure_score': structure_score,
                    'position_score': position_score,
                    'doc_position_score': doc_position_score,
                    'metadata_score': metadata_score,
                    'ranking_strategy': ranking_strategy,
                    'original_rank': i
                })
                
                ranked_chunks.append(enhanced_chunk)
            
            # Sort by final ranking score
            ranked_chunks.sort(key=lambda x: x['ranking_score'], reverse=True)
            
            # Add final rank information
            for rank, chunk in enumerate(ranked_chunks, 1):
                chunk['final_rank'] = rank
                chunk['rank_improvement'] = chunk['original_rank'] - (rank - 1)
            
            logger.info(f"Ranked {len(ranked_chunks)} chunks using {ranking_strategy} strategy")
            return ranked_chunks
            
        except Exception as e:
            logger.error(f"Failed to rank chunks: {str(e)}")
            return chunks  # Return original chunks if ranking fails
    
    def _calculate_document_position_score(self, chunk: Dict[str, Any], 
                                         index: int, total_chunks: int) -> float:
        """Calculate position score based on chunk's position in the document list"""
        if total_chunks <= 1:
            return 1.0
        
        # Normalize position (0 to 1)
        normalized_position = index / (total_chunks - 1)
        
        # Different position preferences based on document type
        metadata = chunk.get('metadata', {})
        doc_type = metadata.get('document_type', '').lower()
        
        if doc_type in ['summary', 'abstract', 'executive_summary']:
            # For summaries, prefer earlier chunks
            return 1.0 - (normalized_position * 0.5)
        elif doc_type in ['conclusion', 'results']:
            # For conclusions, prefer later chunks
            return 0.5 + (normalized_position * 0.5)
        else:
            # For general documents, use U-shaped curve (prefer beginning and end)
            u_score = 1.0 - (4 * (normalized_position - 0.5) ** 2)
            return max(0.1, u_score)
    
    async def filter_by_document_structure(self, chunks: List[Dict[str, Any]], 
                                         structure_filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Filter chunks based on document structure criteria
        
        Args:
            chunks: List of chunks to filter
            structure_filters: Structure-based filtering criteria
            
        Returns:
            Filtered list of chunks
        """
        if not structure_filters or not chunks:
            return chunks
        
        filtered_chunks = []
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            content = chunk.get('content', '')
            include_chunk = True
            
            # Filter by section type
            if 'section_types' in structure_filters:
                allowed_sections = structure_filters['section_types']
                chunk_section = metadata.get('section_type', '').lower()
                if chunk_section and chunk_section not in [s.lower() for s in allowed_sections]:
                    include_chunk = False
            
            # Filter by content structure
            if 'has_structure' in structure_filters and structure_filters['has_structure']:
                structure_score = self._calculate_structure_score(content, metadata)
                if structure_score < 0.3:  # Minimum structure threshold
                    include_chunk = False
            
            # Filter by position in document
            if 'position_range' in structure_filters:
                pos_range = structure_filters['position_range']
                chunk_index = metadata.get('chunk_index', 0)
                total_chunks = metadata.get('total_chunks', 1)
                
                if total_chunks > 1:
                    normalized_pos = chunk_index / (total_chunks - 1)
                    if not (pos_range.get('min', 0) <= normalized_pos <= pos_range.get('max', 1)):
                        include_chunk = False
            
            # Filter by page range
            if 'page_range' in structure_filters:
                page_range = structure_filters['page_range']
                page_num = metadata.get('page_number', 1)
                if not (page_range.get('min', 1) <= page_num <= page_range.get('max', float('inf'))):
                    include_chunk = False
            
            # Filter by content length
            if 'content_length' in structure_filters:
                length_filter = structure_filters['content_length']
                content_length = len(content)
                if not (length_filter.get('min', 0) <= content_length <= length_filter.get('max', float('inf'))):
                    include_chunk = False
            
            if include_chunk:
                filtered_chunks.append(chunk)
        
        logger.info(f"Filtered {len(chunks)} chunks to {len(filtered_chunks)} using structure filters")
        return filtered_chunks
    
    async def optimize_search_results(self, search_results: List[Dict[str, Any]], 
                                    optimization_strategy: str = "comprehensive") -> List[Dict[str, Any]]:
        """
        Optimize search results by removing duplicates and improving diversity
        
        Args:
            search_results: List of search results to optimize
            optimization_strategy: Strategy for optimization ("dedup", "diversity", "comprehensive")
            
        Returns:
            Optimized list of search results
        """
        if not search_results:
            return []
        
        try:
            optimized_results = search_results.copy()
            
            # Step 1: Remove duplicate chunks
            if optimization_strategy in ["dedup", "comprehensive"]:
                optimized_results = self._remove_duplicate_chunks(optimized_results)
            
            # Step 2: Optimize for diversity
            if optimization_strategy in ["diversity", "comprehensive"]:
                optimized_results = self._optimize_context_diversity(optimized_results)
            
            # Step 3: Re-rank optimized results
            if optimization_strategy == "comprehensive":
                optimized_results = self._rerank_optimized_results(optimized_results)
            
            logger.info(f"Optimized {len(search_results)} results to {len(optimized_results)} using {optimization_strategy} strategy")
            return optimized_results
            
        except Exception as e:
            logger.error(f"Failed to optimize search results: {str(e)}")
            return search_results  # Return original results if optimization fails
    
    def _remove_duplicate_chunks(self, results: List[Dict[str, Any]], 
                                similarity_threshold: float = 0.85) -> List[Dict[str, Any]]:
        """
        Remove duplicate or highly similar chunks from results
        
        Args:
            results: List of search results
            similarity_threshold: Threshold for considering chunks as duplicates
            
        Returns:
            Deduplicated results
        """
        if len(results) <= 1:
            return results
        
        deduplicated = []
        seen_content_hashes = set()
        
        for result in results:
            content = result.get('content', '').strip()
            
            # Skip empty content
            if not content:
                continue
            
            # Check for exact duplicates using content hash
            content_hash = hash(content.lower())
            if content_hash in seen_content_hashes:
                continue
            
            # Check for semantic duplicates
            is_duplicate = False
            for existing_result in deduplicated:
                existing_content = existing_result.get('content', '').strip()
                
                if self._calculate_content_similarity(content, existing_content) >= similarity_threshold:
                    # Keep the result with higher similarity score
                    if result.get('similarity_score', 0) > existing_result.get('similarity_score', 0):
                        # Replace existing with current (higher scoring) result
                        deduplicated.remove(existing_result)
                        break
                    else:
                        # Skip current result (existing is better)
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                deduplicated.append(result)
                seen_content_hashes.add(content_hash)
        
        logger.debug(f"Removed {len(results) - len(deduplicated)} duplicate chunks")
        return deduplicated
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """
        Calculate similarity between two content strings
        
        Args:
            content1: First content string
            content2: Second content string
            
        Returns:
            Similarity score (0-1)
        """
        if not content1 or not content2:
            return 0.0
        
        # Normalize content
        words1 = set(re.findall(r'\b\w+\b', content1.lower()))
        words2 = set(re.findall(r'\b\w+\b', content2.lower()))
        
        if not words1 or not words2:
            return 0.0
        
        # Calculate Jaccard similarity
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        jaccard_similarity = intersection / union if union > 0 else 0.0
        
        # Calculate character-level similarity for short texts
        if len(content1) < 200 and len(content2) < 200:
            char_similarity = self._calculate_character_similarity(content1, content2)
            # Combine Jaccard and character similarity
            return (jaccard_similarity * 0.7) + (char_similarity * 0.3)
        
        return jaccard_similarity
    
    def _calculate_character_similarity(self, text1: str, text2: str) -> float:
        """Calculate character-level similarity using simple edit distance"""
        if not text1 or not text2:
            return 0.0
        
        # Simple character-based similarity (normalized edit distance approximation)
        len1, len2 = len(text1), len(text2)
        max_len = max(len1, len2)
        
        if max_len == 0:
            return 1.0
        
        # Count common characters (simple approximation)
        common_chars = sum(1 for c1, c2 in zip(text1.lower(), text2.lower()) if c1 == c2)
        return common_chars / max_len
    
    def _optimize_context_diversity(self, results: List[Dict[str, Any]], 
                                  diversity_threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Optimize results for context diversity to avoid redundant information
        
        Args:
            results: List of search results
            diversity_threshold: Minimum diversity score to maintain
            
        Returns:
            Diversity-optimized results
        """
        if len(results) <= 2:
            return results
        
        optimized = [results[0]]  # Always keep the top result
        
        for candidate in results[1:]:
            candidate_content = candidate.get('content', '')
            
            # Calculate diversity score against already selected results
            min_diversity = 1.0
            for selected in optimized:
                selected_content = selected.get('content', '')
                similarity = self._calculate_content_similarity(candidate_content, selected_content)
                diversity = 1.0 - similarity
                min_diversity = min(min_diversity, diversity)
            
            # Add candidate if it's diverse enough or if we have few results
            if min_diversity >= diversity_threshold or len(optimized) < 3:
                optimized.append(candidate)
            
            # Stop if we have enough diverse results
            if len(optimized) >= 10:  # Reasonable limit for diverse results
                break
        
        logger.debug(f"Optimized for diversity: {len(results)} -> {len(optimized)} results")
        return optimized
    
    def _rerank_optimized_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Re-rank optimized results considering both relevance and diversity
        
        Args:
            results: Optimized search results
            
        Returns:
            Re-ranked results
        """
        if len(results) <= 1:
            return results
        
        # Calculate combined scores considering diversity bonus
        for i, result in enumerate(results):
            base_score = result.get('similarity_score', 0.0)
            
            # Diversity bonus (earlier results in optimized list get slight bonus)
            diversity_bonus = (len(results) - i) / len(results) * 0.1
            
            # Position bonus for top results
            position_bonus = max(0, (5 - i) / 5 * 0.05) if i < 5 else 0
            
            # Metadata quality bonus
            metadata = result.get('metadata', {})
            quality_bonus = 0
            if metadata.get('is_header', False):
                quality_bonus += 0.05
            if metadata.get('confidence_score', 0) > 0.8:
                quality_bonus += 0.03
            
            # Calculate final score
            final_score = base_score + diversity_bonus + position_bonus + quality_bonus
            result['optimized_score'] = min(1.0, final_score)
        
        # Sort by optimized score
        results.sort(key=lambda x: x.get('optimized_score', 0), reverse=True)
        
        return results
    
    def detect_duplicate_chunks(self, chunks: List[Dict[str, Any]], 
                              threshold: float = 0.9) -> Dict[str, List[str]]:
        """
        Detect duplicate chunks and return groupings
        
        Args:
            chunks: List of chunks to analyze
            threshold: Similarity threshold for duplicate detection
            
        Returns:
            Dictionary mapping representative chunk IDs to lists of duplicate IDs
        """
        if len(chunks) <= 1:
            return {}
        
        duplicates = {}
        processed = set()
        
        for i, chunk1 in enumerate(chunks):
            chunk1_id = chunk1.get('chunk_id', f'chunk_{i}')
            
            if chunk1_id in processed:
                continue
            
            chunk1_content = chunk1.get('content', '')
            duplicate_group = []
            
            for j, chunk2 in enumerate(chunks[i+1:], i+1):
                chunk2_id = chunk2.get('chunk_id', f'chunk_{j}')
                
                if chunk2_id in processed:
                    continue
                
                chunk2_content = chunk2.get('content', '')
                similarity = self._calculate_content_similarity(chunk1_content, chunk2_content)
                
                if similarity >= threshold:
                    duplicate_group.append(chunk2_id)
                    processed.add(chunk2_id)
            
            if duplicate_group:
                duplicates[chunk1_id] = duplicate_group
                processed.add(chunk1_id)
        
        logger.info(f"Detected {len(duplicates)} duplicate groups from {len(chunks)} chunks")
        return duplicates
    
    def create_diversity_optimized_context(self, chunks: List[Dict[str, Any]], 
                                         max_chunks: int = 10, 
                                         diversity_weight: float = 0.3) -> List[Dict[str, Any]]:
        """
        Create diversity-optimized context selection
        
        Args:
            chunks: List of chunks to select from
            max_chunks: Maximum number of chunks to select
            diversity_weight: Weight for diversity in selection
            
        Returns:
            Diversity-optimized chunk selection
        """
        if len(chunks) <= max_chunks:
            return chunks
        
        # Start with the highest scoring chunk
        selected = [chunks[0]]
        remaining = chunks[1:]
        
        while len(selected) < max_chunks and remaining:
            best_candidate = None
            best_score = -1
            
            for candidate in remaining:
                # Base relevance score
                relevance_score = candidate.get('similarity_score', 0.0)
                
                # Calculate diversity score
                diversity_scores = []
                candidate_content = candidate.get('content', '')
                
                for selected_chunk in selected:
                    selected_content = selected_chunk.get('content', '')
                    similarity = self._calculate_content_similarity(candidate_content, selected_content)
                    diversity = 1.0 - similarity
                    diversity_scores.append(diversity)
                
                avg_diversity = sum(diversity_scores) / len(diversity_scores) if diversity_scores else 1.0
                
                # Combined score
                combined_score = (relevance_score * (1 - diversity_weight)) + (avg_diversity * diversity_weight)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_candidate = candidate
            
            if best_candidate:
                selected.append(best_candidate)
                remaining.remove(best_candidate)
            else:
                break
        
        logger.info(f"Created diversity-optimized context: {len(chunks)} -> {len(selected)} chunks")
        return selected
    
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
