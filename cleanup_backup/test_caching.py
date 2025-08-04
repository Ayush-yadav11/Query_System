"""
Tests for caching mechanisms
"""

import pytest
import asyncio
import time
import tempfile
import shutil
from unittest.mock import Mock, AsyncMock, patch
from typing import List, Dict, Any

from app.services.cache_service import (
    CacheService,
    LRUCache,
    DiskCache,
    CacheEntry,
    cache_service
)
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service
from app.services.document_processor import document_processor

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

class TestCacheService:
    """Test cases for Cache Service"""
    
    @pytest.fixture
    def cache_service_instance(self):
        """Create cache service for testing"""
        return CacheService()
    
    @pytest.mark.asyncio
    async def test_document_embedding_cache(self, cache_service_instance):
        """Test document embedding caching"""
        document_id = "doc123"
        content_hash = "hash123"
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        
        # Cache embeddings
        await cache_service_instance.cache_document_embeddings(
            document_id, content_hash, embeddings
        )
        
        # Retrieve cached embeddings
        cached_embeddings = await cache_service_instance.get_document_embeddings(
            document_id, content_hash
        )
        
        assert cached_embeddings == embeddings
        
        # Test cache miss
        missing_embeddings = await cache_service_instance.get_document_embeddings(
            "nonexistent", "hash"
        )
        assert missing_embeddings is None
    
    @pytest.mark.asyncio
    async def test_processed_document_cache(self, cache_service_instance):
        """Test processed document caching"""
        url = "http://example.com/doc.pdf"
        file_hash = "filehash123"
        document_data = {
            "text_content": "Sample document text",
            "metadata": {"title": "Test Document"},
            "chunks": [{"content": "chunk1"}, {"content": "chunk2"}]
        }
        
        # Cache document
        await cache_service_instance.cache_processed_document(
            url, file_hash, document_data
        )
        
        # Retrieve cached document
        cached_document = await cache_service_instance.get_processed_document(
            url, file_hash
        )
        
        assert cached_document == document_data
        
        # Test cache miss
        missing_document = await cache_service_instance.get_processed_document(
            "http://nonexistent.com", "hash"
        )
        assert missing_document is None
    
    @pytest.mark.asyncio
    async def test_llm_response_cache(self, cache_service_instance):
        """Test LLM response caching"""
        question = "What is the policy on vacation days?"
        context_chunks = [
            {"content": "Vacation policy text", "similarity_score": 0.9}
        ]
        context_hash = cache_service_instance.generate_context_hash(context_chunks)
        
        response = {
            "answer": "Employees get 15 vacation days per year",
            "confidence_score": 0.8,
            "reasoning": "Based on HR policy document"
        }
        
        # Cache response
        await cache_service_instance.cache_llm_response(
            question, context_hash, response
        )
        
        # Retrieve cached response
        cached_response = await cache_service_instance.get_llm_response(
            question, context_hash
        )
        
        assert cached_response == response
        
        # Test cache miss
        missing_response = await cache_service_instance.get_llm_response(
            "Different question", context_hash
        )
        assert missing_response is None
    
    def test_context_hash_generation(self, cache_service_instance):
        """Test context hash generation"""
        context_chunks1 = [
            {"content": "text1", "similarity_score": 0.9},
            {"content": "text2", "similarity_score": 0.8}
        ]
        
        context_chunks2 = [
            {"content": "text2", "similarity_score": 0.8},
            {"content": "text1", "similarity_score": 0.9}
        ]
        
        # Same content, different order should produce same hash
        hash1 = cache_service_instance.generate_context_hash(context_chunks1)
        hash2 = cache_service_instance.generate_context_hash(context_chunks2)
        
        assert hash1 == hash2
        
        # Different content should produce different hash
        context_chunks3 = [
            {"content": "different text", "similarity_score": 0.9}
        ]
        hash3 = cache_service_instance.generate_context_hash(context_chunks3)
        
        assert hash1 != hash3
    
    def test_file_hash_generation(self, cache_service_instance):
        """Test file hash generation"""
        content1 = b"file content 1"
        content2 = b"file content 2"
        content1_duplicate = b"file content 1"
        
        hash1 = cache_service_instance.generate_file_hash(content1)
        hash2 = cache_service_instance.generate_file_hash(content2)
        hash1_dup = cache_service_instance.generate_file_hash(content1_duplicate)
        
        # Same content should produce same hash
        assert hash1 == hash1_dup
        
        # Different content should produce different hash
        assert hash1 != hash2
    
    def test_cache_stats(self, cache_service_instance):
        """Test cache statistics"""
        stats = cache_service_instance.get_cache_stats()
        
        # Check that all cache types are included
        assert "embedding_cache" in stats
        assert "document_cache" in stats
        assert "llm_response_cache" in stats
        assert "disk_cache" in stats
        assert "cache_effectiveness" in stats
        
        # Check effectiveness metrics
        effectiveness = stats["cache_effectiveness"]
        assert "overall_hit_rate" in effectiveness
        assert "total_hits" in effectiveness
        assert "total_requests" in effectiveness
    
    def test_cleanup_expired_entries(self, cache_service_instance):
        """Test cleanup of expired entries across all caches"""
        cleanup_counts = cache_service_instance.cleanup_expired_entries()
        
        # Should return counts for all cache types
        assert "embedding_cache" in cleanup_counts
        assert "document_cache" in cleanup_counts
        assert "llm_response_cache" in cleanup_counts
        assert "disk_cache" in cleanup_counts
        
        # All counts should be non-negative integers
        for count in cleanup_counts.values():
            assert isinstance(count, int)
            assert count >= 0

class TestEmbeddingServiceCaching:
    """Test caching integration with embedding service"""
    
    @pytest.mark.asyncio
    async def test_cached_embedding_generation(self):
        """Test that embeddings are cached and reused"""
        
        with patch.object(embedding_service, 'generate_embeddings_batch') as mock_batch:
            # Mock embedding generation
            mock_batch.return_value = (
                [[0.1] * 1536, [0.2] * 1536],  # 2 embeddings
                [Mock(total_tokens=100, estimated_cost=0.01)] * 2
            )
            
            # First call - should generate embeddings
            chunks = [
                {
                    "content": "Test chunk 1",
                    "metadata": {"document_id": "doc123"}
                },
                {
                    "content": "Test chunk 2", 
                    "metadata": {"document_id": "doc123"}
                }
            ]
            
            result1, usage1 = await embedding_service.generate_embeddings_for_chunks(chunks)
            
            # Verify embeddings were generated
            assert len(result1) == 2
            assert len(usage1) == 2  # Token usage recorded
            assert mock_batch.call_count == 1
            
            # Second call with same chunks - should use cache
            result2, usage2 = await embedding_service.generate_embeddings_for_chunks(chunks)
            
            # Verify cached embeddings were used
            assert len(result2) == 2
            assert len(usage2) == 0  # No token usage for cached results
            assert mock_batch.call_count == 1  # No additional API calls
            
            # Results should be identical
            assert result1[0]["embedding"] == result2[0]["embedding"]
            assert result1[1]["embedding"] == result2[1]["embedding"]

class TestLLMServiceCaching:
    """Test caching integration with LLM service"""
    
    @pytest.mark.asyncio
    async def test_cached_llm_responses(self):
        """Test that LLM responses are cached and reused"""
        
        with patch('openai.ChatCompletion.acreate') as mock_openai:
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Test answer"
            mock_response.usage.prompt_tokens = 100
            mock_response.usage.completion_tokens = 50
            mock_openai.return_value = mock_response
            
            question = "What is the policy?"
            context_chunks = [
                {"content": "Policy text", "similarity_score": 0.9}
            ]
            
            # First call - should call OpenAI
            result1 = await llm_service.process_query(question, context_chunks)
            
            # Verify response was generated
            assert result1["answer"] == "Test answer"
            assert result1["cache_hit"] is False
            assert mock_openai.call_count == 1
            
            # Second call with same question and context - should use cache
            result2 = await llm_service.process_query(question, context_chunks)
            
            # Verify cached response was used
            assert result2["answer"] == "Test answer"
            assert result2["cache_hit"] is True
            assert mock_openai.call_count == 1  # No additional API calls
    
    @pytest.mark.asyncio
    async def test_cache_invalidation_on_different_context(self):
        """Test that cache is invalidated when context changes"""
        
        with patch('openai.ChatCompletion.acreate') as mock_openai:
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Test answer"
            mock_response.usage.prompt_tokens = 100
            mock_response.usage.completion_tokens = 50
            mock_openai.return_value = mock_response
            
            question = "What is the policy?"
            
            context_chunks1 = [
                {"content": "Policy text 1", "similarity_score": 0.9}
            ]
            
            context_chunks2 = [
                {"content": "Policy text 2", "similarity_score": 0.9}
            ]
            
            # First call
            result1 = await llm_service.process_query(question, context_chunks1)
            assert result1["cache_hit"] is False
            assert mock_openai.call_count == 1
            
            # Second call with different context - should not use cache
            result2 = await llm_service.process_query(question, context_chunks2)
            assert result2["cache_hit"] is False
            assert mock_openai.call_count == 2  # Additional API call

class TestDocumentProcessorCaching:
    """Test caching integration with document processor"""
    
    @pytest.mark.asyncio
    async def test_cached_document_processing(self):
        """Test that processed documents are cached and reused"""
        
        with patch.object(document_processor, 'process_document') as mock_process:
            # Mock document processing
            mock_process.return_value = (
                "Extracted text content",
                {"title": "Test Document", "extraction_method": "PyPDF2"}
            )
            
            file_content = b"PDF file content"
            filename = "test.pdf"
            url = "http://example.com/test.pdf"
            
            # First call - should process document
            text1, metadata1 = await document_processor.process_document_cached(
                file_content, filename, url
            )
            
            # Verify document was processed
            assert text1 == "Extracted text content"
            assert metadata1["title"] == "Test Document"
            assert mock_process.call_count == 1
            
            # Second call with same content - should use cache
            text2, metadata2 = await document_processor.process_document_cached(
                file_content, filename, url
            )
            
            # Verify cached document was used
            assert text2 == "Extracted text content"
            assert metadata2["title"] == "Test Document"
            assert mock_process.call_count == 1  # No additional processing
    
    @pytest.mark.asyncio
    async def test_cache_invalidation_on_different_content(self):
        """Test that cache is invalidated when file content changes"""
        
        with patch.object(document_processor, 'process_document') as mock_process:
            # Mock document processing
            mock_process.return_value = (
                "Extracted text content",
                {"title": "Test Document", "extraction_method": "PyPDF2"}
            )
            
            file_content1 = b"PDF file content 1"
            file_content2 = b"PDF file content 2"
            filename = "test.pdf"
            url = "http://example.com/test.pdf"
            
            # First call
            await document_processor.process_document_cached(
                file_content1, filename, url
            )
            assert mock_process.call_count == 1
            
            # Second call with different content - should not use cache
            await document_processor.process_document_cached(
                file_content2, filename, url
            )
            assert mock_process.call_count == 2  # Additional processing

class TestCacheIntegration:
    """Integration tests for caching across services"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_caching(self):
        """Test end-to-end caching workflow"""
        
        # This test would verify that caching works across the entire pipeline
        # from document processing to embedding generation to LLM responses
        
        with patch.object(document_processor, 'process_document') as mock_doc, \
             patch.object(embedding_service, 'generate_embeddings_batch') as mock_emb, \
             patch('openai.ChatCompletion.acreate') as mock_llm:
            
            # Mock responses
            mock_doc.return_value = ("Document text", {"title": "Test"})
            mock_emb.return_value = ([[0.1] * 1536], [Mock(total_tokens=100)])
            
            mock_llm_response = Mock()
            mock_llm_response.choices = [Mock()]
            mock_llm_response.choices[0].message.content = "Answer"
            mock_llm_response.usage.prompt_tokens = 100
            mock_llm_response.usage.completion_tokens = 50
            mock_llm.return_value = mock_llm_response
            
            # Simulate first request
            file_content = b"PDF content"
            filename = "test.pdf"
            url = "http://example.com/test.pdf"
            
            # Process document (should be cached)
            text1, metadata1 = await document_processor.process_document_cached(
                file_content, filename, url
            )
            
            # Generate embeddings (should be cached)
            chunks = [{"content": text1, "metadata": {"document_id": "doc1"}}]
            chunks_with_emb1, usage1 = await embedding_service.generate_embeddings_for_chunks(chunks)
            
            # Process LLM query (should be cached)
            question = "What does this document say?"
            context_chunks = [{"content": text1, "similarity_score": 0.9}]
            response1 = await llm_service.process_query(question, context_chunks)
            
            # Verify initial processing
            assert mock_doc.call_count == 1
            assert mock_emb.call_count == 1
            assert mock_llm.call_count == 1
            
            # Simulate second identical request - should use caches
            text2, metadata2 = await document_processor.process_document_cached(
                file_content, filename, url
            )
            chunks_with_emb2, usage2 = await embedding_service.generate_embeddings_for_chunks(chunks)
            response2 = await llm_service.process_query(question, context_chunks)
            
            # Verify caching worked
            assert mock_doc.call_count == 1  # No additional document processing
            assert mock_emb.call_count == 1  # No additional embedding generation
            assert mock_llm.call_count == 1  # No additional LLM calls
            
            # Results should be identical
            assert text1 == text2
            assert len(usage2) == 0  # No token usage for cached embeddings
            assert response2["cache_hit"] is True

if __name__ == "__main__":
    pytest.main([__file__, "-v"])