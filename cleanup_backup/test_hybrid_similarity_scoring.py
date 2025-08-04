"""
Tests for hybrid similarity scoring functionality in vector database service
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any

from app.services.vector_database import (
    VectorDatabaseService, SimilarityMethod, SimilarityScore, SearchResult
)


class TestHybridSimilarityScoring:
    """Test cases for hybrid similarity scoring"""
    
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
            # Initialize in-memory storage
            service.vectors = {}
            service.metadata = {}
            return service
    
    @pytest.fixture
    def sample_chunks(self):
        """Sample chunks for testing"""
        return [
            {
                'chunk_id': 'chunk_1',
                'content': 'This is a comprehensive insurance policy document with detailed coverage information.',
                'similarity_score': 0.85,
                'metadata': {
                    'document_type': 'insurance',
                    'section_type': 'coverage',
                    'page_number': 1,
                    'total_pages': 10,
                    'chunk_index': 0,
                    'total_chunks': 20,
                    'is_header': True,
                    'confidence_score': 0.9
                }
            },
            {
                'chunk_id': 'chunk_2',
                'content': 'Legal clauses and terms of service for the insurance contract.',
                'similarity_score': 0.75,
                'metadata': {
                    'document_type': 'legal',
                    'section_type': 'terms',
                    'page_number': 5,
                    'total_pages': 10,
                    'chunk_index': 10,
                    'total_chunks': 20,
                    'is_table': True,
                    'confidence_score': 0.8
                }
            },
            {
                'chunk_id': 'chunk_3',
                'content': 'Summary of key benefits and coverage limits for policyholders.',
                'similarity_score': 0.70,
                'metadata': {
                    'document_type': 'summary',
                    'section_type': 'benefits',
                    'page_number': 2,
                    'total_pages': 10,
                    'chunk_index': 5,
                    'total_chunks': 20,
                    'has_formatting': True,
                    'is_recent': True
                }
            }
        ]
    
    def test_extract_keywords(self, vector_service):
        """Test keyword extraction from query text"""
        query = "What are the insurance coverage benefits and policy terms?"
        keywords = vector_service._extract_keywords(query)
        
        expected_keywords = {'insurance', 'coverage', 'benefits', 'policy', 'terms'}
        assert keywords == expected_keywords
    
    def test_calculate_keyword_score(self, vector_service):
        """Test keyword-based similarity scoring"""
        content = "This insurance policy provides comprehensive coverage for all benefits."
        query_keywords = {'insurance', 'coverage', 'benefits'}
        
        score = vector_service._calculate_keyword_score(content, query_keywords)
        
        assert 0.0 <= score <= 1.0
        assert score > 0.2  # Should have reasonable keyword overlap
    
    def test_calculate_structure_score(self, vector_service):
        """Test structure-based scoring"""
        # Test content with structure indicators
        structured_content = """
        # Header
        - List item 1
        - List item 2
        **Bold text**
        """
        
        metadata = {'is_header': True, 'has_formatting': True}
        score = vector_service._calculate_structure_score(structured_content, metadata)
        
        assert 0.0 <= score <= 1.0
        assert score > 0.3  # Should have good structure score
        
        # Test plain content
        plain_content = "Just plain text without any structure."
        plain_score = vector_service._calculate_structure_score(plain_content, {})
        
        assert plain_score < score  # Structured content should score higher
    
    def test_calculate_position_score_from_metadata(self, vector_service):
        """Test position-based scoring from metadata"""
        # Test early page
        early_metadata = {
            'page_number': 1,
            'total_pages': 10,
            'section_type': 'introduction',
            'chunk_index': 0,
            'total_chunks': 20
        }
        early_score = vector_service._calculate_position_score_from_metadata(early_metadata)
        
        # Test middle page
        middle_metadata = {
            'page_number': 5,
            'total_pages': 10,
            'chunk_index': 10,
            'total_chunks': 20
        }
        middle_score = vector_service._calculate_position_score_from_metadata(middle_metadata)
        
        assert 0.0 <= early_score <= 1.0
        assert 0.0 <= middle_score <= 1.0
        assert early_score > middle_score  # Early pages should score higher
    
    def test_calculate_metadata_relevance(self, vector_service):
        """Test metadata-based relevance scoring"""
        query = "insurance coverage benefits"
        
        # Relevant metadata
        relevant_metadata = {
            'title': 'Insurance Coverage Guide',
            'category': 'insurance',
            'tags': ['coverage', 'benefits'],
            'confidence_score': 0.9
        }
        relevant_score = vector_service._calculate_metadata_relevance(relevant_metadata, query)
        
        # Irrelevant metadata
        irrelevant_metadata = {
            'title': 'Cooking Recipes',
            'category': 'food',
            'confidence_score': 0.5
        }
        irrelevant_score = vector_service._calculate_metadata_relevance(irrelevant_metadata, query)
        
        assert relevant_score > irrelevant_score
        assert 0.0 <= relevant_score <= 1.0
        assert 0.0 <= irrelevant_score <= 1.0
    
    def test_combine_scores_different_methods(self, vector_service):
        """Test score combination for different similarity methods"""
        semantic_score = 0.8
        keyword_score = 0.6
        structure_score = 0.7
        position_score = 0.5
        metadata_score = 0.4
        
        # Test semantic only
        semantic_only = vector_service._combine_scores(
            semantic_score, keyword_score, structure_score, 
            position_score, metadata_score, SimilarityMethod.SEMANTIC_ONLY
        )
        assert semantic_only == semantic_score
        
        # Test keyword only
        keyword_only = vector_service._combine_scores(
            semantic_score, keyword_score, structure_score,
            position_score, metadata_score, SimilarityMethod.KEYWORD_ONLY
        )
        assert keyword_only == keyword_score
        
        # Test hybrid
        hybrid_score = vector_service._combine_scores(
            semantic_score, keyword_score, structure_score,
            position_score, metadata_score, SimilarityMethod.HYBRID
        )
        expected_hybrid = (semantic_score * 0.7) + (keyword_score * 0.3)
        assert abs(hybrid_score - expected_hybrid) < 0.001
        
        # Test multi-factor
        multi_factor = vector_service._combine_scores(
            semantic_score, keyword_score, structure_score,
            position_score, metadata_score, SimilarityMethod.MULTI_FACTOR
        )
        assert 0.0 <= multi_factor <= 1.0
        assert multi_factor != semantic_score  # Should be different from semantic only
    
    @pytest.mark.asyncio
    async def test_calculate_hybrid_scores(self, vector_service, sample_chunks):
        """Test hybrid score calculation for chunks"""
        query_text = "insurance coverage benefits"
        query_embedding = [0.1] * 1536  # Mock embedding
        
        scored_results = await vector_service._calculate_hybrid_scores(
            sample_chunks, query_text, query_embedding, SimilarityMethod.MULTI_FACTOR
        )
        
        assert len(scored_results) == len(sample_chunks)
        
        for scored_result in scored_results:
            assert isinstance(scored_result, SimilarityScore)
            assert 0.0 <= scored_result.semantic_score <= 1.0
            assert 0.0 <= scored_result.keyword_score <= 1.0
            assert 0.0 <= scored_result.structure_score <= 1.0
            assert 0.0 <= scored_result.position_score <= 1.0
            assert 0.0 <= scored_result.metadata_score <= 1.0
            assert 0.0 <= scored_result.final_score <= 1.0
    
    def test_apply_metadata_filters(self, vector_service, sample_chunks):
        """Test metadata-based filtering"""
        # Filter by document type
        filters = {'document_type': ['insurance', 'legal']}
        filtered = vector_service._apply_metadata_filters(sample_chunks, filters)
        
        assert len(filtered) == 2  # Should exclude summary type
        assert all(chunk['metadata']['document_type'] in ['insurance', 'legal'] for chunk in filtered)
        
        # Filter by page range
        page_filters = {'page_number': {'min': 1, 'max': 3}}
        page_filtered = vector_service._apply_metadata_filters(sample_chunks, page_filters)
        
        assert len(page_filtered) == 2  # Should exclude page 5
        assert all(1 <= chunk['metadata']['page_number'] <= 3 for chunk in page_filtered)
    
    @pytest.mark.asyncio
    async def test_rank_chunks_by_relevance(self, vector_service, sample_chunks):
        """Test chunk ranking functionality"""
        query_text = "insurance coverage benefits"
        query_embedding = [0.1] * 1536
        
        ranked_chunks = await vector_service.rank_chunks_by_relevance(
            sample_chunks, query_text, query_embedding, "comprehensive"
        )
        
        assert len(ranked_chunks) == len(sample_chunks)
        
        # Check that chunks are ranked (first should have highest score)
        for i in range(len(ranked_chunks) - 1):
            assert ranked_chunks[i]['ranking_score'] >= ranked_chunks[i + 1]['ranking_score']
        
        # Check that ranking metadata is added
        for chunk in ranked_chunks:
            assert 'ranking_score' in chunk
            assert 'final_rank' in chunk
            assert 'original_rank' in chunk
            assert 'rank_improvement' in chunk
    
    def test_calculate_document_position_score(self, vector_service):
        """Test document position scoring"""
        # Test first chunk
        first_chunk = {'metadata': {'document_type': 'general'}}
        first_score = vector_service._calculate_document_position_score(first_chunk, 0, 10)
        
        # Test middle chunk
        middle_chunk = {'metadata': {'document_type': 'general'}}
        middle_score = vector_service._calculate_document_position_score(middle_chunk, 5, 10)
        
        # Test last chunk
        last_chunk = {'metadata': {'document_type': 'general'}}
        last_score = vector_service._calculate_document_position_score(last_chunk, 9, 10)
        
        assert 0.0 <= first_score <= 1.0
        assert 0.0 <= middle_score <= 1.0
        assert 0.0 <= last_score <= 1.0
        
        # All scores should be reasonable (the U-shaped curve means middle might be higher)
        assert first_score >= 0.1
        assert middle_score >= 0.1
        assert last_score >= 0.1
    
    @pytest.mark.asyncio
    async def test_filter_by_document_structure(self, vector_service, sample_chunks):
        """Test document structure filtering"""
        # Filter by section types
        structure_filters = {
            'section_types': ['coverage', 'benefits'],
            'has_structure': True
        }
        
        filtered = await vector_service.filter_by_document_structure(sample_chunks, structure_filters)
        
        # Should include chunks with coverage or benefits sections
        assert len(filtered) >= 1
        for chunk in filtered:
            section_type = chunk['metadata'].get('section_type', '').lower()
            assert section_type in ['coverage', 'benefits']
    
    def test_cache_functionality(self, vector_service):
        """Test query result caching"""
        # Test cache key generation
        cache_key = vector_service._generate_cache_key(
            "test query", SimilarityMethod.HYBRID, {'type': 'test'}, 10
        )
        assert isinstance(cache_key, str)
        assert len(cache_key) == 32  # MD5 hash length
        
        # Test cache storage and retrieval
        mock_results = [Mock(spec=SearchResult)]
        vector_service._cache_results(cache_key, mock_results)
        
        assert cache_key in vector_service._query_cache
        cached_data = vector_service._query_cache[cache_key]
        assert cached_data['results'] == mock_results
        assert 'timestamp' in cached_data
        assert 'hit_count' in cached_data
        
        # Test cache clearing
        vector_service.clear_cache()
        assert len(vector_service._query_cache) == 0
    
    @pytest.mark.asyncio
    async def test_search_with_hybrid_scoring_integration(self, vector_service, sample_chunks):
        """Test the main hybrid search functionality"""
        # Mock the initial candidates method
        async def mock_get_initial_candidates(query_embedding, top_k, threshold):
            return sample_chunks
        
        vector_service._get_initial_candidates = mock_get_initial_candidates
        
        query_text = "insurance coverage benefits"
        query_embedding = [0.1] * 1536
        
        # Test with different similarity methods
        for method in SimilarityMethod:
            results = await vector_service.search_with_hybrid_scoring(
                query_text, query_embedding, top_k=5, method=method
            )
            
            # Results should be SearchResult objects
            for result in results:
                assert hasattr(result, 'chunk_id')
                assert hasattr(result, 'similarity_score')
                assert hasattr(result, 'scoring_details')
                assert hasattr(result, 'rank')
    
    def test_similarity_score_dataclass(self):
        """Test SimilarityScore dataclass"""
        score = SimilarityScore(
            chunk_id="test_chunk",
            semantic_score=0.8,
            keyword_score=0.6,
            structure_score=0.7,
            position_score=0.5,
            metadata_score=0.4,
            final_score=0.65,
            ranking_factors={'method': 'hybrid'}
        )
        
        assert score.chunk_id == "test_chunk"
        assert score.semantic_score == 0.8
        assert score.final_score == 0.65
        assert score.ranking_factors['method'] == 'hybrid'
    
    def test_search_result_dataclass(self):
        """Test SearchResult dataclass"""
        mock_scoring = Mock(spec=SimilarityScore)
        
        result = SearchResult(
            chunk_id="test_chunk",
            content="test content",
            similarity_score=0.8,
            metadata={'type': 'test'},
            scoring_details=mock_scoring,
            rank=1
        )
        
        assert result.chunk_id == "test_chunk"
        assert result.content == "test content"
        assert result.similarity_score == 0.8
        assert result.rank == 1


class TestSearchRankingAccuracy:
    """Test cases for search ranking accuracy"""
    
    @pytest.fixture
    def vector_service(self):
        """Create vector service for accuracy testing"""
        with patch('app.services.vector_database.settings') as mock_settings:
            mock_settings.VECTOR_DIMENSION = 1536
            mock_settings.PINECONE_INDEX_NAME = "test-index"
            mock_settings.TOP_K_RESULTS = 10
            mock_settings.SIMILARITY_THRESHOLD = 0.7
            mock_settings.PINECONE_API_KEY = None
            
            return VectorDatabaseService()
    
    @pytest.mark.asyncio
    async def test_ranking_consistency(self, vector_service):
        """Test that ranking is consistent across multiple runs"""
        chunks = [
            {
                'chunk_id': f'chunk_{i}',
                'content': f'Content {i} with varying relevance to insurance',
                'similarity_score': 0.8 - (i * 0.1),
                'metadata': {'chunk_index': i, 'total_chunks': 5}
            }
            for i in range(5)
        ]
        
        query_text = "insurance information"
        query_embedding = [0.1] * 1536
        
        # Run ranking multiple times
        results = []
        for _ in range(3):
            ranked = await vector_service.rank_chunks_by_relevance(
                chunks.copy(), query_text, query_embedding, "comprehensive"
            )
            results.append([chunk['chunk_id'] for chunk in ranked])
        
        # All results should be identical
        for result in results[1:]:
            assert result == results[0]
    
    @pytest.mark.asyncio
    async def test_ranking_quality_metrics(self, vector_service):
        """Test ranking quality with known good/bad examples"""
        # Create chunks with known relevance order
        chunks = [
            {
                'chunk_id': 'highly_relevant',
                'content': 'Comprehensive insurance coverage policy with detailed benefits information',
                'similarity_score': 0.9,
                'metadata': {
                    'section_type': 'coverage',
                    'is_header': True,
                    'page_number': 1,
                    'total_pages': 10
                }
            },
            {
                'chunk_id': 'moderately_relevant',
                'content': 'General terms and conditions for insurance contracts',
                'similarity_score': 0.7,
                'metadata': {
                    'section_type': 'terms',
                    'page_number': 5,
                    'total_pages': 10
                }
            },
            {
                'chunk_id': 'low_relevant',
                'content': 'Contact information and office hours',
                'similarity_score': 0.4,
                'metadata': {
                    'section_type': 'contact',
                    'page_number': 10,
                    'total_pages': 10
                }
            }
        ]
        
        query_text = "insurance coverage benefits"
        query_embedding = [0.1] * 1536
        
        ranked = await vector_service.rank_chunks_by_relevance(
            chunks, query_text, query_embedding, "comprehensive"
        )
        
        # Highly relevant should be first
        assert ranked[0]['chunk_id'] == 'highly_relevant'
        
        # Low relevant should be last
        assert ranked[-1]['chunk_id'] == 'low_relevant'
        
        # Ranking scores should be in descending order
        scores = [chunk['ranking_score'] for chunk in ranked]
        assert scores == sorted(scores, reverse=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])