"""
Caching service for document embeddings, processed documents, and LLM responses
"""

import asyncio
import hashlib
import json
import time
from typing import Dict, Any, Optional, List, Union, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import pickle
from pathlib import Path
import threading
from collections import OrderedDict

from ..core.config import settings
from ..core.logging import logger

class CacheType(Enum):
    """Types of cache storage"""
    MEMORY = "memory"
    DISK = "disk"
    HYBRID = "hybrid"

@dataclass
class CacheEntry:
    """Cache entry with metadata"""
    key: str
    value: Any
    created_at: float
    last_accessed: float
    access_count: int
    ttl: Optional[float]
    size_bytes: int
    metadata: Dict[str, Any]
    
    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        if self.ttl is None:
            return False
        return time.time() - self.created_at > self.ttl
    
    def update_access(self):
        """Update access statistics"""
        self.last_accessed = time.time()
        self.access_count += 1

class LRUCache:
    """Thread-safe LRU cache implementation"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self.lock:
            if key in self.cache:
                entry = self.cache[key]
                
                # Check if expired
                if entry.is_expired():
                    del self.cache[key]
                    self.misses += 1
                    return None
                
                # Move to end (most recently used)
                self.cache.move_to_end(key)
                entry.update_access()
                self.hits += 1
                return entry.value
            
            self.misses += 1
            return None
    
    def put(self, key: str, value: Any, ttl: Optional[float] = None, metadata: Dict[str, Any] = None) -> None:
        """Put value in cache"""
        with self.lock:
            # Calculate size (approximate)
            try:
                size_bytes = len(pickle.dumps(value))
            except:
                size_bytes = len(str(value))
            
            entry = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                last_accessed=time.time(),
                access_count=1,
                ttl=ttl,
                size_bytes=size_bytes,
                metadata=metadata or {}
            )
            
            # Remove existing entry if present
            if key in self.cache:
                del self.cache[key]
            
            # Add new entry
            self.cache[key] = entry
            
            # Evict oldest entries if over capacity
            while len(self.cache) > self.max_size:
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
    
    def delete(self, key: str) -> bool:
        """Delete entry from cache"""
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cache entries"""
        with self.lock:
            self.cache.clear()
            self.hits = 0
            self.misses = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            total_requests = self.hits + self.misses
            hit_rate = self.hits / total_requests if total_requests > 0 else 0
            
            total_size = sum(entry.size_bytes for entry in self.cache.values())
            
            return {
                "size": len(self.cache),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "total_size_bytes": total_size,
                "utilization": len(self.cache) / self.max_size
            }
    
    def cleanup_expired(self) -> int:
        """Remove expired entries and return count removed"""
        with self.lock:
            expired_keys = [
                key for key, entry in self.cache.items()
                if entry.is_expired()
            ]
            
            for key in expired_keys:
                del self.cache[key]
            
            return len(expired_keys)

class DiskCache:
    """Disk-based cache with TTL support"""
    
    def __init__(self, cache_dir: str = ".cache", max_size_mb: int = 1000):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.lock = threading.RLock()
        self.index_file = self.cache_dir / "index.json"
        self.index = self._load_index()
    
    def _load_index(self) -> Dict[str, Dict[str, Any]]:
        """Load cache index from disk"""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r') as f:
                    return json.load(f)
            except:
                logger.warning("Failed to load cache index, starting fresh")
        return {}
    
    def _save_index(self):
        """Save cache index to disk"""
        try:
            with open(self.index_file, 'w') as f:
                json.dump(self.index, f)
        except Exception as e:
            logger.error(f"Failed to save cache index: {e}")
    
    def _get_file_path(self, key: str) -> Path:
        """Get file path for cache key"""
        # Use hash to avoid filesystem issues with special characters
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.cache"
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from disk cache"""
        with self.lock:
            if key not in self.index:
                return None
            
            entry_info = self.index[key]
            
            # Check if expired
            if entry_info.get('ttl') and time.time() - entry_info['created_at'] > entry_info['ttl']:
                self.delete(key)
                return None
            
            # Load from disk
            file_path = self._get_file_path(key)
            if not file_path.exists():
                # File missing, remove from index
                del self.index[key]
                self._save_index()
                return None
            
            try:
                with open(file_path, 'rb') as f:
                    value = pickle.load(f)
                
                # Update access info
                entry_info['last_accessed'] = time.time()
                entry_info['access_count'] = entry_info.get('access_count', 0) + 1
                self._save_index()
                
                return value
            except Exception as e:
                logger.error(f"Failed to load cache entry {key}: {e}")
                self.delete(key)
                return None
    
    def put(self, key: str, value: Any, ttl: Optional[float] = None, metadata: Dict[str, Any] = None) -> None:
        """Put value in disk cache"""
        with self.lock:
            file_path = self._get_file_path(key)
            
            try:
                # Save to disk
                with open(file_path, 'wb') as f:
                    pickle.dump(value, f)
                
                # Update index
                file_size = file_path.stat().st_size
                self.index[key] = {
                    'created_at': time.time(),
                    'last_accessed': time.time(),
                    'access_count': 1,
                    'ttl': ttl,
                    'size_bytes': file_size,
                    'metadata': metadata or {}
                }
                
                self._save_index()
                
                # Cleanup if over size limit
                self._cleanup_if_needed()
                
            except Exception as e:
                logger.error(f"Failed to save cache entry {key}: {e}")
    
    def delete(self, key: str) -> bool:
        """Delete entry from disk cache"""
        with self.lock:
            if key not in self.index:
                return False
            
            file_path = self._get_file_path(key)
            
            # Remove file
            if file_path.exists():
                try:
                    file_path.unlink()
                except Exception as e:
                    logger.error(f"Failed to delete cache file {file_path}: {e}")
            
            # Remove from index
            del self.index[key]
            self._save_index()
            return True
    
    def clear(self) -> None:
        """Clear all cache entries"""
        with self.lock:
            # Remove all cache files
            for key in list(self.index.keys()):
                self.delete(key)
    
    def _cleanup_if_needed(self):
        """Cleanup cache if over size limit"""
        total_size = sum(entry['size_bytes'] for entry in self.index.values())
        
        if total_size > self.max_size_bytes:
            # Sort by last accessed time (oldest first)
            sorted_entries = sorted(
                self.index.items(),
                key=lambda x: x[1]['last_accessed']
            )
            
            # Remove oldest entries until under limit
            for key, entry_info in sorted_entries:
                if total_size <= self.max_size_bytes * 0.8:  # Leave some headroom
                    break
                
                self.delete(key)
                total_size -= entry_info['size_bytes']
    
    def cleanup_expired(self) -> int:
        """Remove expired entries and return count removed"""
        with self.lock:
            expired_keys = []
            current_time = time.time()
            
            for key, entry_info in self.index.items():
                if entry_info.get('ttl') and current_time - entry_info['created_at'] > entry_info['ttl']:
                    expired_keys.append(key)
            
            for key in expired_keys:
                self.delete(key)
            
            return len(expired_keys)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            total_size = sum(entry['size_bytes'] for entry in self.index.values())
            total_access = sum(entry.get('access_count', 0) for entry in self.index.values())
            
            return {
                "size": len(self.index),
                "total_size_bytes": total_size,
                "total_size_mb": total_size / (1024 * 1024),
                "max_size_mb": self.max_size_bytes / (1024 * 1024),
                "utilization": total_size / self.max_size_bytes,
                "total_accesses": total_access,
                "average_accesses_per_entry": total_access / len(self.index) if self.index else 0
            }

class CacheService:
    """Comprehensive caching service with multiple cache types"""
    
    def __init__(self):
        # Initialize different cache types
        self.embedding_cache = LRUCache(max_size=1000)  # For document embeddings
        self.document_cache = LRUCache(max_size=100)    # For processed documents
        self.llm_response_cache = LRUCache(max_size=500) # For LLM responses
        
        # Disk cache for persistent storage
        self.disk_cache = DiskCache(cache_dir=".cache/documents", max_size_mb=500)
        
        # Cache TTL settings (in seconds)
        self.default_ttls = {
            "embedding": 24 * 60 * 60,      # 24 hours
            "document": 12 * 60 * 60,       # 12 hours
            "llm_response": 6 * 60 * 60,    # 6 hours
            "processed_document": 24 * 60 * 60  # 24 hours
        }
        
        # Cleanup task will be started when needed
        self._cleanup_task = None
        
        logger.info("CacheService initialized with multiple cache types")
    
    def _ensure_cleanup_task(self):
        """Ensure cleanup task is running"""
        if self._cleanup_task is None or self._cleanup_task.done():
            try:
                async def cleanup_task():
                    while True:
                        try:
                            await asyncio.sleep(3600)  # Run every hour
                            self.cleanup_expired_entries()
                        except Exception as e:
                            logger.error(f"Cache cleanup task error: {e}")
                
                # Start the cleanup task
                self._cleanup_task = asyncio.create_task(cleanup_task())
            except RuntimeError:
                # No event loop running, cleanup task will be started later
                pass
    
    def _generate_cache_key(self, prefix: str, *args, **kwargs) -> str:
        """Generate a cache key from arguments"""
        # Create a deterministic key from arguments
        key_data = {
            'args': args,
            'kwargs': sorted(kwargs.items()) if kwargs else {}
        }
        key_string = json.dumps(key_data, sort_keys=True, default=str)
        key_hash = hashlib.sha256(key_string.encode()).hexdigest()
        return f"{prefix}:{key_hash}"
    
    # Document Embedding Cache
    async def get_document_embeddings(self, document_id: str, content_hash: str) -> Optional[List[List[float]]]:
        """Get cached document embeddings"""
        self._ensure_cleanup_task()
        
        cache_key = self._generate_cache_key("embedding", document_id, content_hash)
        
        # Try memory cache first
        embeddings = self.embedding_cache.get(cache_key)
        if embeddings is not None:
            logger.debug(f"Cache hit for document embeddings: {document_id}")
            return embeddings
        
        # Try disk cache
        embeddings = self.disk_cache.get(cache_key)
        if embeddings is not None:
            # Promote to memory cache
            self.embedding_cache.put(
                cache_key, 
                embeddings, 
                ttl=self.default_ttls["embedding"],
                metadata={"document_id": document_id, "content_hash": content_hash}
            )
            logger.debug(f"Disk cache hit for document embeddings: {document_id}")
            return embeddings
        
        logger.debug(f"Cache miss for document embeddings: {document_id}")
        return None
    
    async def cache_document_embeddings(
        self, 
        document_id: str, 
        content_hash: str, 
        embeddings: List[List[float]]
    ) -> None:
        """Cache document embeddings"""
        cache_key = self._generate_cache_key("embedding", document_id, content_hash)
        metadata = {
            "document_id": document_id,
            "content_hash": content_hash,
            "embedding_count": len(embeddings)
        }
        
        # Cache in memory
        self.embedding_cache.put(
            cache_key, 
            embeddings, 
            ttl=self.default_ttls["embedding"],
            metadata=metadata
        )
        
        # Cache on disk for persistence
        self.disk_cache.put(
            cache_key, 
            embeddings, 
            ttl=self.default_ttls["embedding"],
            metadata=metadata
        )
        
        logger.info(f"Cached embeddings for document {document_id}: {len(embeddings)} embeddings")
    
    # Processed Document Cache
    async def get_processed_document(self, url: str, file_hash: str) -> Optional[Dict[str, Any]]:
        """Get cached processed document"""
        cache_key = self._generate_cache_key("document", url, file_hash)
        
        document_data = self.document_cache.get(cache_key)
        if document_data is not None:
            logger.debug(f"Cache hit for processed document: {url}")
            return document_data
        
        # Try disk cache
        document_data = self.disk_cache.get(cache_key)
        if document_data is not None:
            # Promote to memory cache
            self.document_cache.put(
                cache_key,
                document_data,
                ttl=self.default_ttls["document"],
                metadata={"url": url, "file_hash": file_hash}
            )
            logger.debug(f"Disk cache hit for processed document: {url}")
            return document_data
        
        logger.debug(f"Cache miss for processed document: {url}")
        return None
    
    async def cache_processed_document(
        self, 
        url: str, 
        file_hash: str, 
        document_data: Dict[str, Any]
    ) -> None:
        """Cache processed document"""
        cache_key = self._generate_cache_key("document", url, file_hash)
        metadata = {
            "url": url,
            "file_hash": file_hash,
            "chunk_count": len(document_data.get("chunks", []))
        }
        
        # Cache in memory
        self.document_cache.put(
            cache_key,
            document_data,
            ttl=self.default_ttls["document"],
            metadata=metadata
        )
        
        # Cache on disk for persistence
        self.disk_cache.put(
            cache_key,
            document_data,
            ttl=self.default_ttls["processed_document"],
            metadata=metadata
        )
        
        logger.info(f"Cached processed document: {url}")
    
    # LLM Response Cache
    async def get_llm_response(
        self, 
        question: str, 
        context_hash: str, 
        model: str = None
    ) -> Optional[Dict[str, Any]]:
        """Get cached LLM response"""
        cache_key = self._generate_cache_key("llm", question, context_hash, model or "default")
        
        response = self.llm_response_cache.get(cache_key)
        if response is not None:
            logger.debug(f"Cache hit for LLM response: {question[:50]}...")
            return response
        
        logger.debug(f"Cache miss for LLM response: {question[:50]}...")
        return None
    
    async def cache_llm_response(
        self, 
        question: str, 
        context_hash: str, 
        response: Dict[str, Any],
        model: str = None
    ) -> None:
        """Cache LLM response"""
        cache_key = self._generate_cache_key("llm", question, context_hash, model or "default")
        metadata = {
            "question": question[:100],  # Truncated for metadata
            "context_hash": context_hash,
            "model": model,
            "confidence_score": response.get("confidence_score", 0)
        }
        
        self.llm_response_cache.put(
            cache_key,
            response,
            ttl=self.default_ttls["llm_response"],
            metadata=metadata
        )
        
        logger.debug(f"Cached LLM response for question: {question[:50]}...")
    
    def generate_context_hash(self, context_chunks: List[Dict[str, Any]]) -> str:
        """Generate hash for context chunks"""
        # Create deterministic hash from context content
        context_content = []
        for chunk in context_chunks:
            content = chunk.get("content", "")
            similarity = chunk.get("similarity_score", 0)
            context_content.append(f"{content}:{similarity}")
        
        context_string = "|".join(sorted(context_content))
        return hashlib.sha256(context_string.encode()).hexdigest()
    
    def generate_file_hash(self, file_content: bytes) -> str:
        """Generate hash for file content"""
        return hashlib.sha256(file_content).hexdigest()
    
    def cleanup_expired_entries(self) -> Dict[str, int]:
        """Cleanup expired entries from all caches"""
        cleanup_counts = {
            "embedding_cache": self.embedding_cache.cleanup_expired(),
            "document_cache": self.document_cache.cleanup_expired(),
            "llm_response_cache": self.llm_response_cache.cleanup_expired(),
            "disk_cache": self.disk_cache.cleanup_expired()
        }
        
        total_cleaned = sum(cleanup_counts.values())
        if total_cleaned > 0:
            logger.info(f"Cleaned up {total_cleaned} expired cache entries: {cleanup_counts}")
        
        return cleanup_counts
    
    def clear_all_caches(self) -> None:
        """Clear all caches"""
        self.embedding_cache.clear()
        self.document_cache.clear()
        self.llm_response_cache.clear()
        self.disk_cache.clear()
        logger.info("All caches cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics"""
        return {
            "embedding_cache": self.embedding_cache.get_stats(),
            "document_cache": self.document_cache.get_stats(),
            "llm_response_cache": self.llm_response_cache.get_stats(),
            "disk_cache": self.disk_cache.get_stats(),
            "cache_effectiveness": self._calculate_cache_effectiveness()
        }
    
    def _calculate_cache_effectiveness(self) -> Dict[str, float]:
        """Calculate overall cache effectiveness metrics"""
        embedding_stats = self.embedding_cache.get_stats()
        document_stats = self.document_cache.get_stats()
        llm_stats = self.llm_response_cache.get_stats()
        
        total_hits = embedding_stats["hits"] + document_stats["hits"] + llm_stats["hits"]
        total_requests = (
            embedding_stats["hits"] + embedding_stats["misses"] +
            document_stats["hits"] + document_stats["misses"] +
            llm_stats["hits"] + llm_stats["misses"]
        )
        
        overall_hit_rate = total_hits / total_requests if total_requests > 0 else 0
        
        return {
            "overall_hit_rate": overall_hit_rate,
            "total_hits": total_hits,
            "total_requests": total_requests,
            "memory_utilization": (
                embedding_stats["utilization"] + 
                document_stats["utilization"] + 
                llm_stats["utilization"]
            ) / 3
        }

# Global instance
cache_service = CacheService()