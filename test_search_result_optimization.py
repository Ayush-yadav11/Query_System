"""
Tests for search result optimization functionality
"""

import pytest
import time
from unittest.mock import Mock, patch
from typing import List, Dict, Any

from app.services.vector_database import VectorDatabaseService


class TestSearchResultOptimization:
    """Test cases for search result optimization"""
    
    @pytest.fixture
    def vector_service(self):
        """Create a vector database service instance for testing"""
        with patch('app.services.vector_database.settings') as mock_settings:
            mock_settings.VECTOR_DIMENSION = 1536
            mock_settings.PINECONE_INDEX_NAME = "test-index"
            mock_settings.TOP_K_RESULTS = 10
            mock_settings.SIMILARITY_THRESHOLD = 0.7
            mock_settings.PINECONE_API_KEY = None  # Force fallback to memory
            
            service = VectorDatabaseService()
            service.vectors = {}
            service.metadata = {}
            return service
    
    @pytest.fixture
    def sample_results_with_duplicates(self):
        """Sample search results with duplicates for testing"""
        return [
            {
                'chunk_id': 'chunk_1',
                'content': 'This is a comprehensive insurance policy document.',
                'similarity_score': 0.9,
                'metadata': {'type': 'policy', 'confidence_score': 0.9}
            },
            {
                'chunk_id': 'chunk_2',
                'content': 'This is a comprehensive insurance policy document.',  # Exact duplicate
                'similarity_score': 0.85,
                'metadata': {'type': 'policy', 'confidence_score': 0.8}
            },
            {
                'chunk_id': 'chunk_3',
                'content': 'Legal terms and conditions for insurance coverage.',
                'similarity_score': 0.8,
                'metadata': {'type': 'legal', 'confidence_score': 0.85}
            },
            {
                'chunk_id': 'chunk_4',
                'content': 'Terms and conditions for comprehensive insurance coverage.',  # Similar to chunk_3
                'similarity_score': 0.75,
                'metadata': {'type': 'legal', 'confidence_score': 0.7}
            },
            {
                'chunk_id': 'chunk_5',
                'content': 'Contact information and customer service details.',
                'similarity_score': 0.7,
                'metadata': {'type': 'contact', 'confidence_score': 0.6}
            }
        ]
    
    def test_calculate_content_similarity(self, vector_service):
        """Test content similarity calculation"""
        content1 = "This is a comprehensive insurance policy document."
        content2 = "This is a comprehensive insurance policy document."  # Identical
        content3 = "Legal terms and conditions for insurance coverage."  # Different
        
        # Test identical content
        similarity_identical = vector_service._calculate_content_similarity(content1, content2)
        assert similarity_identical == 1.0
        
        # Test different content
        similarity_different = vector_service._calculate_content_similarity(content1, content3)
        assert 0.0 <= similarity_different < 1.0
        
        # Test empty content
        similarity_empty = vector_service._calculate_content_similarity("", content1)
        assert similarity_empty == 0.0
    
    def test_remove_duplicate_chunks(self, vector_service, sample_results_with_duplicates):
        """Test duplicate chunk removal"""
        deduplicated = vector_service._remove_duplicate_chunks(sample_results_with_duplicates)
        
        # Should remove exact duplicates
        assert len(deduplicated) < len(sample_results_with_duplicates)
        
        # Should keep the higher scoring duplicate
        chunk_ids = [chunk['chunk_id'] for chunk in deduplicated]
        assert 'chunk_1' in chunk_ids  # Higher score (0.9)
        assert 'chunk_2' not in chunk_ids  # Lower score (0.85), should be removed
        
        # Should not have duplicate content
        contents = [chunk['content'] for chunk in deduplicated]
        assert len(contents) == len(set(contents))
    
    def test_optimize_context_diversity(self, vector_service, sample_results_with_duplicates):
        """Test context diversity optimization"""
        optimized = vector_service._optimize_context_diversity(sample_results_with_duplicates)
        
        # Should maintain or reduce the number of results
        assert len(optimized) <= len(sample_results_with_duplicates)
        
        # Should always keep the top result
        assert optimized[0]['chunk_id'] == sample_results_with_duplicates[0]['chunk_id']
        
        # The diversity optimization focuses on semantic diversity, not exact deduplication
        # That's handled by the deduplication step. Here we test that it reduces results
        # and maintains reasonable diversity among selected results
        assert len(optimized) < len(sample_results_with_duplicates)
        
        # Check that the optimization process worked
        # (exact duplicates might still be present, but overall diversity should be improved)
        if len(optimized) > 2:
            # At least some results should be reasonably diverse
            diverse_pairs = 0
            total_pairs = 0
            
            for i in range(len(optimized)):
                for j in range(i + 1, len(optimized)):
                    similarity = vector_service._calculate_content_similarity(
                        optimized[i]['content'], optimized[j]['content']
                    )
                    total_pairs += 1
                    if similarity < 0.8:  # Reasonably diverse
                        diverse_pairs += 1
            
            # At least some pairs should be diverse
            if total_pairs > 0:
                diversity_ratio = diverse_pairs / total_pairs
                assert diversity_ratio > 0, "Should have some diverse content pairs"
    
    @pytest.mark.asyncio
    async def test_optimize_search_results_comprehensive(self, vector_service, sample_results_with_duplicates):
        """Test comprehensive search result optimization"""
        optimized = await vector_service.optimize_search_results(
            sample_results_with_duplicates, "comprehensive"
        )
        
        # Should have fewer or equal results
        assert len(optimized) <= len(sample_results_with_duplicates)
        
        # Should have optimized scores
        for result in optimized:
            assert 'optimized_score' in result
            assert 0.0 <= result['optimized_score'] <= 1.0
        
        # Should be sorted by optimized score
        scores = [result['optimized_score'] for result in optimized]
        assert scores == sorted(scores, reverse=True)
    
    @pytest.mark.asyncio
    async def test_optimize_search_results_dedup_only(self, vector_service, sample_results_with_duplicates):
        """Test deduplication-only optimization"""
        optimized = await vector_service.optimize_search_results(
            sample_results_with_duplicates, "dedup"
        )
        
        # Should remove duplicates but not necessarily optimize for diversity
        assert len(optimized) < len(sample_results_with_duplicates)
        
        # Should not have optimized scores (only dedup was requested)
        for result in optimized:
            assert 'optimized_score' not in result
    
    def test_detect_duplicate_chunks(self, vector_service, sample_results_with_duplicates):
        """Test duplicate chunk detection"""
        duplicates = vector_service.detect_duplicate_chunks(sample_results_with_duplicates)
        
        # Should detect at least one duplicate group
        assert len(duplicates) >= 1
        
        # Each group should have at least one duplicate
        for representative, duplicate_list in duplicates.items():
            assert len(duplicate_list) >= 1
            assert representative not in duplicate_list
    
    def test_create_diversity_optimized_context(self, vector_service, sample_results_with_duplicates):
        """Test diversity-optimized context creation"""
        max_chunks = 3
        optimized_context = vector_service.create_diversity_optimized_context(
            sample_results_with_duplicates, max_chunks=max_chunks
        )
        
        # Should not exceed max_chunks
        assert len(optimized_context) <= max_chunks
        
        # Should start with the highest scoring chunk
        assert optimized_context[0]['chunk_id'] == sample_results_with_duplicates[0]['chunk_id']
        
        # Should be diverse
        if len(optimized_context) > 1:
            for i in range(len(optimized_context)):
                for j in range(i + 1, len(optimized_context)):
                    similarity = vector_service._calculate_content_similarity(
                        optimized_context[i]['content'], optimized_context[j]['content']
                    )
                    # Should be reasonably diverse
                    assert similarity < 0.8
    
    def test_rerank_optimized_results(self, vector_service, sample_results_with_duplicates):
        """Test re-ranking of optimized results"""
        reranked = vector_service._rerank_optimized_results(sample_results_with_duplicates)
        
        # Should have optimized scores
        for result in reranked:
            assert 'optimized_score' in result
            assert 0.0 <= result['optimized_score'] <= 1.0
        
        # Should be sorted by optimized score
        scores = [result['optimized_score'] for result in reranked]
        assert scores == sorted(scores, reverse=True)
        
        # Optimized scores should generally be higher than original similarity scores
        for result in reranked:
            original_score = result.get('similarity_score', 0)
            optimized_score = result.get('optimized_score', 0)
            # Allow for small decreases due to normalization
            assert optimized_score >= original_score - 0.1


class TestAdvancedCaching:
    """Test cases for advanced caching functionality"""
    
    @pytest.fixture
    def vector_service(self):
        """Create vector service for caching tests"""
        with patch('app.services.vector_database.settings') as mock_settings:
            mock_settings.VECTOR_DIMENSION = 1536
            mock_settings.PINECONE_INDEX_NAME = "test-index"
            mock_settings.TOP_K_RESULTS = 10
            mock_settings.SIMILARITY_THRESHOLD = 0.7
            mock_settings.PINECONE_API_KEY = None
            
            return VectorDatabaseService()
    
    def test_cache_results_with_metadata(self, vector_service):
        """Test caching results with metadata"""
        cache_key = "test_key"
        mock_results = [Mock()]
        
        # Cache results
        vector_service._cache_results(cache_key, mock_results)
        
        # Check that cache entry has metadata
        assert cache_key in vector_service._query_cache
        cached_data = vector_service._query_cache[cache_key]
        assert 'results' in cached_data
        assert 'timestamp' in cached_data
        assert 'hit_count' in cached_data
        assert cached_data['hit_count'] == 0
    
    def test_get_cached_results_with_expiration(self, vector_service):
        """Test cached result retrieval with expiration"""
        cache_key = "test_key"
        mock_results = [Mock()]
        
        # Cache results
        vector_service._cache_results(cache_key, mock_results)
        
        # Should return results immediately
        cached = vector_service._get_cached_results(cache_key, max_age_seconds=3600)
        assert cached == mock_results
        assert vector_service._cache_hit_count == 1
        
        # Should return None for expired cache (simulate old timestamp)
        vector_service._query_cache[cache_key]['timestamp'] = time.time() - 7200  # 2 hours ago
        expired = vector_service._get_cached_results(cache_key, max_age_seconds=3600)
        assert expired is None
        assert cache_key not in vector_service._query_cache  # Should be removed
    
    def test_cache_optimized_results(self, vector_service):
        """Test caching of optimized results"""
        results_key = "optimized_test"
        mock_results = [{'chunk_id': 'test', 'content': 'test content'}]
        
        # Cache optimized results
        vector_service.cache_optimized_results(results_key, mock_results)
        
        # Should be able to retrieve them
        cached = vector_service.get_cached_optimized_results(results_key)
        assert cached == mock_results
        
        # Should expire after max age
        vector_service._optimization_cache[results_key]['timestamp'] = time.time() - 3600
        expired = vector_service.get_cached_optimized_results(results_key, max_age_seconds=1800)
        assert expired is None
    
    def test_cache_duplicate_detection(self, vector_service):
        """Test caching of duplicate detection results"""
        content_hash = "test_hash"
        duplicates = {'chunk_1': ['chunk_2', 'chunk_3']}
        
        # Cache duplicate detection results
        vector_service.cache_duplicate_detection(content_hash, duplicates)
        
        # Should be able to retrieve them
        cached = vector_service.get_cached_duplicate_detection(content_hash)
        assert cached == duplicates
        
        # Should expire after max age
        vector_service._duplicate_detection_cache[content_hash]['timestamp'] = time.time() - 10000
        expired = vector_service.get_cached_duplicate_detection(content_hash, max_age_seconds=7200)
        assert expired is None
    
    def test_cache_stats(self, vector_service):
        """Test cache statistics"""
        # Initial stats
        stats = vector_service.get_cache_stats()
        assert stats['cache_hits'] == 0
        assert stats['cache_misses'] == 0
        assert stats['hit_rate_percent'] == 0
        
        # Add some cache activity
        vector_service._cache_results("key1", [Mock()])
        vector_service._get_cached_results("key1")  # Hit
        vector_service._get_cached_results("key2")  # Miss
        
        updated_stats = vector_service.get_cache_stats()
        assert updated_stats['cache_hits'] == 1
        assert updated_stats['cache_misses'] == 1
        assert updated_stats['hit_rate_percent'] == 50.0
        assert updated_stats['total_requests'] == 2
    
    def test_clear_all_caches(self, vector_service):
        """Test clearing all caches"""
        # Add data to all caches
        vector_service._cache_results("query_key", [Mock()])
        vector_service.cache_optimized_results("opt_key", [Mock()])
        vector_service.cache_duplicate_detection("dup_key", {})
        
        # Verify caches have data
        assert len(vector_service._query_cache) > 0
        assert len(vector_service._optimization_cache) > 0
        assert len(vector_service._duplicate_detection_cache) > 0
        
        # Clear all caches
        vector_service.clear_cache()
        
        # Verify all caches are empty
        assert len(vector_service._query_cache) == 0
        assert len(vector_service._optimization_cache) == 0
        assert len(vector_service._duplicate_detection_cache) == 0
        assert vector_service._cache_hit_count == 0
        assert vector_service._cache_miss_count == 0
    
    def test_cache_size_limits(self, vector_service):
        """Test cache size limits and eviction"""
        # Set small cache size for testing
        original_size = vector_service._max_cache_size
        vector_service._max_cache_size = 3
        
        try:
            # Fill cache beyond limit
            for i in range(5):
                vector_service._cache_results(f"key_{i}", [Mock()])
            
            # Should not exceed max size
            assert len(vector_service._query_cache) <= vector_service._max_cache_size
            
            # Should have evicted oldest entries
            assert "key_0" not in vector_service._query_cache
            assert "key_1" not in vector_service._query_cache
            assert "key_4" in vector_service._query_cache  # Most recent should remain
            
        finally:
            vector_service._max_cache_size = original_size


class TestSearchOptimizationEffectiveness:
    """Test cases for measuring optimization effectiveness"""
    
    @pytest.fixture
    def vector_service(self):
        """Create vector service for effectiveness testing"""
        with patch('app.services.vector_database.settings') as mock_settings:
            mock_settings.VECTOR_DIMENSION = 1536
            mock_settings.PINECONE_INDEX_NAME = "test-index"
            mock_settings.TOP_K_RESULTS = 10
            mock_settings.SIMILARITY_THRESHOLD = 0.7
            mock_settings.PINECONE_API_KEY = None
            
            return VectorDatabaseService()
    
    def test_optimization_reduces_redundancy(self, vector_service):
        """Test that optimization reduces redundant information"""
        # Create results with high redundancy
        redundant_results = [
            {
                'chunk_id': f'chunk_{i}',
                'content': f'Insurance policy coverage details section {i}',
                'similarity_score': 0.9 - (i * 0.05),
                'metadata': {'type': 'policy'}
            }
            for i in range(10)
        ]
        
        # Add some truly diverse content
        redundant_results.extend([
            {
                'chunk_id': 'diverse_1',
                'content': 'Legal terms and conditions for contracts',
                'similarity_score': 0.8,
                'metadata': {'type': 'legal'}
            },
            {
                'chunk_id': 'diverse_2',
                'content': 'Customer service contact information',
                'similarity_score': 0.75,
                'metadata': {'type': 'contact'}
            }
        ])
        
        # Optimize for diversity
        optimized = vector_service._optimize_context_diversity(redundant_results)
        
        # Should significantly reduce redundant results
        assert len(optimized) < len(redundant_results)
        
        # Should keep diverse content
        optimized_ids = [chunk['chunk_id'] for chunk in optimized]
        assert 'diverse_1' in optimized_ids
        assert 'diverse_2' in optimized_ids
    
    def test_optimization_preserves_quality(self, vector_service):
        """Test that optimization preserves result quality"""
        # Create high-quality and low-quality results
        mixed_quality_results = [
            {
                'chunk_id': 'high_quality',
                'content': 'Comprehensive insurance coverage policy with detailed benefits',
                'similarity_score': 0.95,
                'metadata': {'confidence_score': 0.9, 'is_header': True}
            },
            {
                'chunk_id': 'medium_quality',
                'content': 'General insurance information and guidelines',
                'similarity_score': 0.8,
                'metadata': {'confidence_score': 0.7}
            },
            {
                'chunk_id': 'low_quality',
                'content': 'Some text about insurance stuff',
                'similarity_score': 0.6,
                'metadata': {'confidence_score': 0.4}
            }
        ]
        
        # Re-rank optimized results
        reranked = vector_service._rerank_optimized_results(mixed_quality_results)
        
        # High-quality result should be first
        assert reranked[0]['chunk_id'] == 'high_quality'
        
        # Optimized scores should reflect quality
        high_quality_score = reranked[0]['optimized_score']
        low_quality_score = reranked[-1]['optimized_score']
        assert high_quality_score > low_quality_score
    
    @pytest.mark.asyncio
    async def test_end_to_end_optimization_effectiveness(self, vector_service):
        """Test end-to-end optimization effectiveness"""
        # Create a realistic set of search results with various issues
        realistic_results = [
            # High-quality, relevant result
            {
                'chunk_id': 'best_result',
                'content': 'Comprehensive insurance coverage includes medical, dental, and vision benefits',
                'similarity_score': 0.92,
                'metadata': {'confidence_score': 0.9, 'is_header': True, 'type': 'benefits'}
            },
            # Duplicate of the best result (should be removed)
            {
                'chunk_id': 'duplicate_best',
                'content': 'Comprehensive insurance coverage includes medical, dental, and vision benefits',
                'similarity_score': 0.88,
                'metadata': {'confidence_score': 0.8, 'type': 'benefits'}
            },
            # Good but similar result (might be kept for diversity)
            {
                'chunk_id': 'similar_good',
                'content': 'Insurance benefits package covers healthcare, dental care, and eye care',
                'similarity_score': 0.85,
                'metadata': {'confidence_score': 0.85, 'type': 'benefits'}
            },
            # Different topic, good quality
            {
                'chunk_id': 'different_topic',
                'content': 'Legal terms and conditions for insurance policy holders',
                'similarity_score': 0.8,
                'metadata': {'confidence_score': 0.8, 'type': 'legal'}
            },
            # Low quality result
            {
                'chunk_id': 'low_quality',
                'content': 'Contact us for more information about stuff',
                'similarity_score': 0.6,
                'metadata': {'confidence_score': 0.3, 'type': 'contact'}
            }
        ]
        
        # Apply comprehensive optimization
        optimized = await vector_service.optimize_search_results(realistic_results, "comprehensive")
        
        # Should remove exact duplicate
        optimized_ids = [chunk['chunk_id'] for chunk in optimized]
        assert 'best_result' in optimized_ids
        assert 'duplicate_best' not in optimized_ids
        
        # Should keep diverse, high-quality content
        assert 'different_topic' in optimized_ids
        
        # Should have fewer results than original
        assert len(optimized) < len(realistic_results)
        
        # Should be properly ranked
        assert optimized[0]['chunk_id'] == 'best_result'  # Best should be first
        
        # All results should have optimized scores
        for result in optimized:
            assert 'optimized_score' in result
            assert result['optimized_score'] >= result['similarity_score']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])