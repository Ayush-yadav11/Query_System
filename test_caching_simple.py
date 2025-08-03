"""
Simple tests for caching mechanisms
"""

import pytest
import asyncio
import time
import tempfile
import shutil
from unittest.mock import Mock, AsyncMock, patch
from typing import List, Dict, Any

from app.services.cache_service import LRUCache, DiskCache

class TestLRUCache:
    """Test cases for LRU Cache"""
    
    @pytest.fixture
    def cache(self):
        """Create an LRU cache for testing"""
        return LRUCache(max_size=3)
    
    def test_basic_operations(self, cache):
        """Test basic cache operations"""
        # Test put and get
        cache.put("key1", "value1")
        assert cache.get("key1") == "value1"
        
        # Test miss
        assert cache.get("nonexistent") is None
        
        # Test stats
        stats = cache.get_stats()
        assert stats["size"] == 1
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.5
    
    def test_lru_eviction(self, cache):
        """Test LRU eviction policy"""
        # Fill cache to capacity
        cache.put("key1", "value1")
        cache.put("key2", "value2")
        cache.put("key3", "value3")
        
        # Access key1 to make it recently used
        cache.get("key1")
        
        # Add new item, should evict key2 (least recently used)
        cache.put("key4", "value4")
        
        assert cache.get("key1") == "value1"  # Still there
        assert cache.get("key2") is None      # Evicted
        assert cache.get("key3") == "value3"  # Still there
        assert cache.get("key4") == "value4"  # New item
    
    def test_ttl_expiration(self, cache):
        """Test TTL expiration"""
        # Put item with short TTL
        cache.put("key1", "value1", ttl=0.1)
        
        # Should be available immediately
        assert cache.get("key1") == "value1"
        
        # Wait for expiration
        time.sleep(0.2)
        
        # Should be expired
        assert cache.get("key1") is None
    
    def test_cleanup_expired(self, cache):
        """Test cleanup of expired entries"""
        # Add items with different TTLs
        cache.put("key1", "value1", ttl=0.1)
        cache.put("key2", "value2", ttl=1.0)
        cache.put("key3", "value3")  # No TTL
        
        # Wait for first item to expire
        time.sleep(0.2)
        
        # Cleanup expired entries
        removed_count = cache.cleanup_expired()
        
        assert removed_count == 1
        assert cache.get("key1") is None
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == "value3"

class TestDiskCache:
    """Test cases for Disk Cache"""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for disk cache"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def disk_cache(self, temp_dir):
        """Create disk cache for testing"""
        return DiskCache(cache_dir=temp_dir, max_size_mb=1)
    
    def test_basic_operations(self, disk_cache):
        """Test basic disk cache operations"""
        # Test put and get
        disk_cache.put("key1", {"data": "value1"})
        result = disk_cache.get("key1")
        assert result == {"data": "value1"}
        
        # Test miss
        assert disk_cache.get("nonexistent") is None
        
        # Test stats
        stats = disk_cache.get_stats()
        assert stats["size"] == 1
        assert stats["total_size_bytes"] > 0
    
    def test_persistence(self, temp_dir):
        """Test that data persists across cache instances"""
        # Create first cache instance
        cache1 = DiskCache(cache_dir=temp_dir)
        cache1.put("key1", "persistent_value")
        
        # Create second cache instance
        cache2 = DiskCache(cache_dir=temp_dir)
        result = cache2.get("key1")
        
        assert result == "persistent_value"
    
    def test_ttl_expiration(self, disk_cache):
        """Test TTL expiration in disk cache"""
        # Put item with short TTL
        disk_cache.put("key1", "value1", ttl=0.1)
        
        # Should be available immediately
        assert disk_cache.get("key1") == "value1"
        
        # Wait for expiration
        time.sleep(0.2)
        
        # Should be expired
        assert disk_cache.get("key1") is None
    
    def test_cleanup_expired(self, disk_cache):
        """Test cleanup of expired entries"""
        # Add items with different TTLs
        disk_cache.put("key1", "value1", ttl=0.1)
        disk_cache.put("key2", "value2", ttl=1.0)
        disk_cache.put("key3", "value3")  # No TTL
        
        # Wait for first item to expire
        time.sleep(0.2)
        
        # Cleanup expired entries
        removed_count = disk_cache.cleanup_expired()
        
        assert removed_count == 1
        assert disk_cache.get("key1") is None
        assert disk_cache.get("key2") == "value2"
        assert disk_cache.get("key3") == "value3"

class TestCacheIntegration:
    """Integration tests for caching functionality"""
    
    @pytest.mark.asyncio
    async def test_cache_service_basic_functionality(self):
        """Test basic cache service functionality"""
        from app.services.cache_service import CacheService
        
        # Create a new cache service instance for testing
        cache_service = CacheService()
        
        # Test context hash generation
        context_chunks = [
            {"content": "text1", "similarity_score": 0.9},
            {"content": "text2", "similarity_score": 0.8}
        ]
        
        hash1 = cache_service.generate_context_hash(context_chunks)
        hash2 = cache_service.generate_context_hash(context_chunks)
        
        # Same content should produce same hash
        assert hash1 == hash2
        
        # Test file hash generation
        content1 = b"file content 1"
        content2 = b"file content 2"
        
        file_hash1 = cache_service.generate_file_hash(content1)
        file_hash2 = cache_service.generate_file_hash(content2)
        
        # Different content should produce different hash
        assert file_hash1 != file_hash2
        
        # Test cache stats
        stats = cache_service.get_cache_stats()
        assert "embedding_cache" in stats
        assert "document_cache" in stats
        assert "llm_response_cache" in stats
        assert "disk_cache" in stats
    
    @pytest.mark.asyncio
    async def test_llm_response_caching(self):
        """Test LLM response caching functionality"""
        from app.services.cache_service import CacheService
        
        cache_service = CacheService()
        
        question = "What is the policy on vacation days?"
        context_chunks = [
            {"content": "Vacation policy text", "similarity_score": 0.9}
        ]
        context_hash = cache_service.generate_context_hash(context_chunks)
        
        response = {
            "answer": "Employees get 15 vacation days per year",
            "confidence_score": 0.8,
            "reasoning": "Based on HR policy document"
        }
        
        # Cache response
        await cache_service.cache_llm_response(
            question, context_hash, response
        )
        
        # Retrieve cached response
        cached_response = await cache_service.get_llm_response(
            question, context_hash
        )
        
        assert cached_response == response
        
        # Test cache miss
        missing_response = await cache_service.get_llm_response(
            "Different question", context_hash
        )
        assert missing_response is None
    
    @pytest.mark.asyncio
    async def test_document_embedding_caching(self):
        """Test document embedding caching functionality"""
        from app.services.cache_service import CacheService
        
        cache_service = CacheService()
        
        document_id = "doc123"
        content_hash = "hash123"
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        
        # Cache embeddings
        await cache_service.cache_document_embeddings(
            document_id, content_hash, embeddings
        )
        
        # Retrieve cached embeddings
        cached_embeddings = await cache_service.get_document_embeddings(
            document_id, content_hash
        )
        
        assert cached_embeddings == embeddings
        
        # Test cache miss
        missing_embeddings = await cache_service.get_document_embeddings(
            "nonexistent", "hash"
        )
        assert missing_embeddings is None

if __name__ == "__main__":
    pytest.main([__file__, "-v"])