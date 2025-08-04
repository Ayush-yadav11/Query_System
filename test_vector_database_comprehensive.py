"""
Comprehensive unit tests for vector database service
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from typing import List, Dict, Any

from app.services.vector_database import (
    VectorDatabaseService, SimilarityMethod, SimilarityScore
)


class TestVectorDatabaseService:
    """Comprehensive tests for VectorDatabaseService class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = VectorDatabaseService()
    
    def test_initialization(self):
        """Test VectorDatabaseService initialization"""
        assert self.service is not None
        assert hasattr(self.service, 'similarity_weights')
        assert hasattr(self.service, 'keyword_analyzer')
        assert self.service.similarity_weights['semantic'] > 0
        assert self.service.similarity_weights['keyword'] > 0
        assert self.service.similarity_weights['structure'] > 0
    
    @patch('app.services.vector_database.pinecone')
    def test_pinecone_initialization(self, mock_pinecone):
        """Test Pinecone initialization"""
        mock_pinecone.init.return_value = None
        mock_index = Mock()
        mock_pinecone.Index.return_value = mock_index
        
        service = VectorDatabaseService()
        service._initialize_pinecone()
        
        # Verify Pinecone was initialized
        mock_pinecone.init.assert_called_once()
        mock_pinecone.Index.assert_called_once()
    
    def test_faiss_initialization(self):
        """Test FAISS initialization"""
        with patch('app.services.vector_database.faiss') as mock_faiss:
            mock_index = Mock()
            mock_faiss.IndexFlatIP.return_value = mock_index
            
            service = VectorDatabaseService()
            service._initialize_faiss(dimension=1536)
            
            # Verify FAISS index was created
            mock_faiss.IndexFlatIP.assert_called_once_with(1536)
    
    def test_semantic_similarity_calculation(self):
        """Test semantic similarity calculation"""
        query_embedding = [0.1, 0.2, 0.3, 0.4]
        chunk_embedding = [0.2, 0.3, 0.4, 0.5]
        
        similarity = self.service._calculate_semantic_similarity(
            query_embedding, chunk_embedding
        )
        
        # Should return cosine similarity
        assert 0.0 <= similarity <= 1.0
        assert isinstance(similarity, float)
    
    def test_keyword_similarity_calculation(self):
        """Test keyword similarity calculation"""
        query = "insurance policy coverage deductible"
        chunk_content = "This insurance policy provides comprehensive coverage with a $500 deductible."
        
        similarity = self.service._calculate_keyword_similarity(query, chunk_content)
        
        # Should return high similarity due to matching keywords
        assert 0.0 <= similarity <= 1.0
        assert similarity > 0.5  # Should be high due to keyword matches
    
    def test_keyword_similarity_no_match(self):
        """Test keyword similarity with no matches"""
        query = "vacation policy benefits"
        chunk_content = "This document discusses insurance coverage and deductibles."
        
        similarity = self.service._calculate_keyword_similarity(query, chunk_content)
        
        # Should return low similarity due to no keyword matches
        assert 0.0 <= similarity <= 1.0
        assert similarity < 0.3  # Should be low due to no matches
    
    def test_structure_score_calculation(self):
        """Test structure score calculation"""
        test_cases = [
            # High structure score cases
            {
                'chunk': {
                    'structure_type': 'section',
                    'has_headers': True,
                    'parent_section': 'Coverage Details',
                    'confidence_score': 0.9
                },
                'expected_min': 0.7
            },
            # Medium structure score cases
            {
                'chunk': {
                    'structure_type': 'paragraph',
                    'has_headers': False,
                    'parent_section': None,
                    'confidence_score': 0.6
                },
                'expected_min': 0.3
            },
            # Low structure score cases
            {
                'chunk': {
                    'structure_type': 'fragment',
                    'has_headers': False,
                    'parent_section': None,
                    'confidence_score': 0.2
                },
                'expected_min': 0.0
            }
        ]
        
        for test_case in test_cases:
            score = self.service._calculate_structure_score(test_case['chunk'])
            assert 0.0 <= score <= 1.0
            assert score >= test_case['expected_min'] - 0.1  # Allow some tolerance
    
    def test_position_score_calculation(self):
        """Test position score calculation"""
        test_cases = [
            # Early position (should have higher score)
            {'chunk': {'start_pos': 100, 'document_length': 10000}, 'expected_min': 0.8},
            # Middle position
            {'chunk': {'start_pos': 5000, 'document_length': 10000}, 'expected_min': 0.4},
            # Late position (should have lower score)
            {'chunk': {'start_pos': 9000, 'document_length': 10000}, 'expected_min': 0.1}
        ]
        
        for test_case in test_cases:
            score = self.service._calculate_position_score(test_case['chunk'])
            assert 0.0 <= score <= 1.0
            assert score >= test_case['expected_min'] - 0.2  # Allow tolerance
    
    def test_metadata_score_calculation(self):
        """Test metadata score calculation"""
        query = "insurance policy coverage"
        
        test_cases = [
            # High metadata relevance
            {
                'chunk': {
                    'metadata': {
                        'title': 'Insurance Policy Coverage Guide',
                        'section': 'Coverage Details',
                        'keywords': ['insurance', 'policy', 'coverage']
                    }
                },
                'expected_min': 0.7
            },
            # Medium metadata relevance
            {
                'chunk': {
                    'metadata': {
                        'title': 'General Policy Information',
                        'section': 'Overview',
                        'keywords': ['policy']
                    }
                },
                'expected_min': 0.3
            },
            # Low metadata relevance
            {
                'chunk': {
                    'metadata': {
                        'title': 'Contact Information',
                        'section': 'Appendix',
                        'keywords': ['contact', 'phone']
                    }
                },
                'expected_min': 0.0
            }
        ]
        
        for test_case in test_cases:
            score = self.service._calculate_metadata_score(query, test_case['chunk'])
            assert 0.0 <= score <= 1.0
            assert score >= test_case['expected_min'] - 0.2  # Allow tolerance
    
    def test_hybrid_similarity_scoring(self):
        """Test hybrid similarity scoring"""
        query = "insurance policy deductible"
        query_embedding = [0.1] * 1536
        
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'This insurance policy has a $500 deductible for collision coverage.',
                'embedding': [0.15] * 1536,  # Similar to query
                'structure_type': 'section',
                'has_headers': True,
                'parent_section': 'Coverage Details',
                'confidence_score': 0.9,
                'start_pos': 1000,
                'metadata': {
                    'title': 'Insurance Policy Guide',
                    'section': 'Deductibles',
                    'keywords': ['insurance', 'deductible']
                }
            },
            {
                'chunk_id': 'chunk2',
                'content': 'Contact our customer service for general inquiries.',
                'embedding': [0.05] * 1536,  # Less similar to query
                'structure_type': 'paragraph',
                'has_headers': False,
                'parent_section': None,
                'confidence_score': 0.5,
                'start_pos': 8000,
                'metadata': {
                    'title': 'Contact Information',
                    'section': 'Appendix',
                    'keywords': ['contact', 'service']
                }
            }
        ]
        
        # Add document_length to chunks
        for chunk in chunks:
            chunk['document_length'] = 10000
        
        scores = self.service.calculate_hybrid_similarity_scores(
            query, query_embedding, chunks, SimilarityMethod.HYBRID
        )
        
        # Verify results
        assert len(scores) == 2
        assert all(isinstance(score, SimilarityScore) for score in scores)
        
        # First chunk should have higher score due to better content match
        chunk1_score = next(s for s in scores if s.chunk_id == 'chunk1')
        chunk2_score = next(s for s in scores if s.chunk_id == 'chunk2')
        
        assert chunk1_score.final_score > chunk2_score.final_score
        assert chunk1_score.semantic_score > chunk2_score.semantic_score
        assert chunk1_score.keyword_score > chunk2_score.keyword_score
    
    def test_semantic_only_similarity(self):
        """Test semantic-only similarity scoring"""
        query = "test query"
        query_embedding = [0.1] * 1536
        
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'Test content',
                'embedding': [0.15] * 1536
            }
        ]
        
        scores = self.service.calculate_hybrid_similarity_scores(
            query, query_embedding, chunks, SimilarityMethod.SEMANTIC_ONLY
        )
        
        assert len(scores) == 1
        score = scores[0]
        
        # Should only use semantic similarity
        assert score.semantic_score > 0
        assert score.keyword_score == 0
        assert score.structure_score == 0
        assert score.position_score == 0
        assert score.metadata_score == 0
        assert score.final_score == score.semantic_score
    
    def test_keyword_only_similarity(self):
        """Test keyword-only similarity scoring"""
        query = "insurance policy"
        query_embedding = [0.1] * 1536
        
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'This insurance policy provides coverage.',
                'embedding': [0.05] * 1536
            }
        ]
        
        scores = self.service.calculate_hybrid_similarity_scores(
            query, query_embedding, chunks, SimilarityMethod.KEYWORD_ONLY
        )
        
        assert len(scores) == 1
        score = scores[0]
        
        # Should only use keyword similarity
        assert score.keyword_score > 0
        assert score.semantic_score == 0
        assert score.structure_score == 0
        assert score.position_score == 0
        assert score.metadata_score == 0
        assert score.final_score == score.keyword_score
    
    def test_multi_factor_similarity(self):
        """Test multi-factor similarity scoring"""
        query = "insurance deductible"
        query_embedding = [0.1] * 1536
        
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'Insurance deductible is $500.',
                'embedding': [0.12] * 1536,
                'structure_type': 'section',
                'has_headers': True,
                'confidence_score': 0.9,
                'start_pos': 1000,
                'document_length': 10000,
                'metadata': {
                    'title': 'Insurance Guide',
                    'keywords': ['insurance', 'deductible']
                }
            }
        ]
        
        scores = self.service.calculate_hybrid_similarity_scores(
            query, query_embedding, chunks, SimilarityMethod.MULTI_FACTOR
        )
        
        assert len(scores) == 1
        score = scores[0]
        
        # Should use all factors
        assert score.semantic_score > 0
        assert score.keyword_score > 0
        assert score.structure_score > 0
        assert score.position_score > 0
        assert score.metadata_score > 0
        
        # Final score should be weighted combination
        expected_final = (
            score.semantic_score * self.service.similarity_weights['semantic'] +
            score.keyword_score * self.service.similarity_weights['keyword'] +
            score.structure_score * self.service.similarity_weights['structure'] +
            score.position_score * self.service.similarity_weights['position'] +
            score.metadata_score * self.service.similarity_weights['metadata']
        )
        
        assert abs(score.final_score - expected_final) < 0.01  # Allow small floating point differences
    
    @patch('app.services.vector_database.pinecone')
    def test_store_embeddings_pinecone(self, mock_pinecone):
        """Test storing embeddings in Pinecone"""
        # Mock Pinecone index
        mock_index = Mock()
        mock_pinecone.Index.return_value = mock_index
        mock_index.upsert.return_value = {'upserted_count': 2}
        
        chunks_with_embeddings = [
            {
                'chunk_id': 'chunk1',
                'content': 'Content 1',
                'embedding': [0.1] * 1536,
                'metadata': {'source': 'doc1.pdf'}
            },
            {
                'chunk_id': 'chunk2',
                'content': 'Content 2',
                'embedding': [0.2] * 1536,
                'metadata': {'source': 'doc1.pdf'}
            }
        ]
        
        # Initialize service with Pinecone
        service = VectorDatabaseService()
        service.use_pinecone = True
        service.pinecone_index = mock_index
        
        result = service.store_embeddings(chunks_with_embeddings)
        
        # Verify storage
        assert result['stored_count'] == 2
        assert result['method'] == 'pinecone'
        mock_index.upsert.assert_called_once()
    
    def test_store_embeddings_faiss(self):
        """Test storing embeddings in FAISS"""
        with patch('app.services.vector_database.faiss') as mock_faiss:
            # Mock FAISS index
            mock_index = Mock()
            mock_faiss.IndexFlatIP.return_value = mock_index
            mock_index.add.return_value = None
            mock_index.ntotal = 2
            
            chunks_with_embeddings = [
                {
                    'chunk_id': 'chunk1',
                    'content': 'Content 1',
                    'embedding': [0.1] * 1536,
                    'metadata': {'source': 'doc1.pdf'}
                },
                {
                    'chunk_id': 'chunk2',
                    'content': 'Content 2',
                    'embedding': [0.2] * 1536,
                    'metadata': {'source': 'doc1.pdf'}
                }
            ]
            
            # Initialize service with FAISS
            service = VectorDatabaseService()
            service.use_pinecone = False
            service._initialize_faiss(1536)
            service.faiss_index = mock_index
            
            result = service.store_embeddings(chunks_with_embeddings)
            
            # Verify storage
            assert result['stored_count'] == 2
            assert result['method'] == 'faiss'
            mock_index.add.assert_called_once()
    
    @patch('app.services.vector_database.pinecone')
    def test_search_similar_chunks_pinecone(self, mock_pinecone):
        """Test searching similar chunks in Pinecone"""
        # Mock Pinecone index
        mock_index = Mock()
        mock_pinecone.Index.return_value = mock_index
        
        # Mock search results
        mock_index.query.return_value = {
            'matches': [
                {
                    'id': 'chunk1',
                    'score': 0.9,
                    'metadata': {
                        'content': 'Insurance policy content',
                        'source': 'policy.pdf'
                    }
                },
                {
                    'id': 'chunk2',
                    'score': 0.8,
                    'metadata': {
                        'content': 'Coverage details',
                        'source': 'policy.pdf'
                    }
                }
            ]
        }
        
        # Initialize service with Pinecone
        service = VectorDatabaseService()
        service.use_pinecone = True
        service.pinecone_index = mock_index
        
        query_embedding = [0.1] * 1536
        results = service.search_similar_chunks(query_embedding, top_k=2)
        
        # Verify results
        assert len(results) == 2
        assert results[0]['chunk_id'] == 'chunk1'
        assert results[0]['similarity_score'] == 0.9
        assert results[0]['content'] == 'Insurance policy content'
        assert results[1]['chunk_id'] == 'chunk2'
        assert results[1]['similarity_score'] == 0.8
        
        # Verify Pinecone was queried
        mock_index.query.assert_called_once()
    
    def test_search_similar_chunks_faiss(self):
        """Test searching similar chunks in FAISS"""
        with patch('app.services.vector_database.faiss') as mock_faiss:
            # Mock FAISS index
            mock_index = Mock()
            mock_faiss.IndexFlatIP.return_value = mock_index
            
            # Mock search results
            mock_index.search.return_value = (
                np.array([[0.9, 0.8]]),  # Scores
                np.array([[0, 1]])       # Indices
            )
            
            # Initialize service with FAISS
            service = VectorDatabaseService()
            service.use_pinecone = False
            service._initialize_faiss(1536)
            service.faiss_index = mock_index
            
            # Mock stored chunks metadata
            service.chunk_metadata = {
                0: {
                    'chunk_id': 'chunk1',
                    'content': 'Insurance policy content',
                    'metadata': {'source': 'policy.pdf'}
                },
                1: {
                    'chunk_id': 'chunk2',
                    'content': 'Coverage details',
                    'metadata': {'source': 'policy.pdf'}
                }
            }
            
            query_embedding = [0.1] * 1536
            results = service.search_similar_chunks(query_embedding, top_k=2)
            
            # Verify results
            assert len(results) == 2
            assert results[0]['chunk_id'] == 'chunk1'
            assert results[0]['similarity_score'] == 0.9
            assert results[0]['content'] == 'Insurance policy content'
            
            # Verify FAISS was searched
            mock_index.search.assert_called_once()
    
    def test_search_with_hybrid_scoring(self):
        """Test search with hybrid scoring"""
        with patch.object(self.service, 'search_similar_chunks') as mock_search, \
             patch.object(self.service, 'calculate_hybrid_similarity_scores') as mock_hybrid:
            
            # Mock basic search results
            mock_search.return_value = [
                {
                    'chunk_id': 'chunk1',
                    'content': 'Insurance policy content',
                    'similarity_score': 0.8,
                    'embedding': [0.1] * 1536,
                    'metadata': {'source': 'policy.pdf'}
                }
            ]
            
            # Mock hybrid scoring
            mock_hybrid.return_value = [
                SimilarityScore(
                    chunk_id='chunk1',
                    semantic_score=0.8,
                    keyword_score=0.9,
                    structure_score=0.7,
                    position_score=0.6,
                    metadata_score=0.8,
                    final_score=0.82,
                    ranking_factors={'semantic': 0.8, 'keyword': 0.9}
                )
            ]
            
            query = "insurance policy"
            query_embedding = [0.1] * 1536
            
            results = self.service.search_with_hybrid_scoring(
                query, query_embedding, top_k=5, method=SimilarityMethod.HYBRID
            )
            
            # Verify results
            assert len(results) == 1
            result = results[0]
            assert result['chunk_id'] == 'chunk1'
            assert result['final_score'] == 0.82
            assert 'ranking_factors' in result
            
            # Verify methods were called
            mock_search.assert_called_once()
            mock_hybrid.assert_called_once()
    
    def test_filter_chunks_by_metadata(self):
        """Test filtering chunks by metadata"""
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'Content 1',
                'metadata': {'source': 'policy.pdf', 'section': 'Coverage'}
            },
            {
                'chunk_id': 'chunk2',
                'content': 'Content 2',
                'metadata': {'source': 'guide.pdf', 'section': 'Overview'}
            },
            {
                'chunk_id': 'chunk3',
                'content': 'Content 3',
                'metadata': {'source': 'policy.pdf', 'section': 'Claims'}
            }
        ]
        
        # Filter by source
        filtered = self.service.filter_chunks_by_metadata(
            chunks, {'source': 'policy.pdf'}
        )
        
        assert len(filtered) == 2
        assert all(chunk['metadata']['source'] == 'policy.pdf' for chunk in filtered)
        
        # Filter by multiple criteria
        filtered = self.service.filter_chunks_by_metadata(
            chunks, {'source': 'policy.pdf', 'section': 'Coverage'}
        )
        
        assert len(filtered) == 1
        assert filtered[0]['chunk_id'] == 'chunk1'
    
    def test_remove_duplicate_chunks(self):
        """Test duplicate chunk removal"""
        chunks = [
            {
                'chunk_id': 'chunk1',
                'content': 'This is unique content.',
                'similarity_score': 0.9
            },
            {
                'chunk_id': 'chunk2',
                'content': 'This is unique content.',  # Duplicate content
                'similarity_score': 0.8
            },
            {
                'chunk_id': 'chunk3',
                'content': 'This is different content.',
                'similarity_score': 0.7
            }
        ]
        
        deduplicated = self.service.remove_duplicate_chunks(chunks)
        
        # Should keep only unique content, preferring higher similarity scores
        assert len(deduplicated) == 2
        assert deduplicated[0]['chunk_id'] == 'chunk1'  # Higher score kept
        assert deduplicated[1]['chunk_id'] == 'chunk3'
    
    def test_get_database_stats(self):
        """Test database statistics retrieval"""
        with patch.object(self.service, '_get_pinecone_stats') as mock_pinecone_stats, \
             patch.object(self.service, '_get_faiss_stats') as mock_faiss_stats:
            
            # Mock stats
            mock_pinecone_stats.return_value = {
                'total_vectors': 1000,
                'dimension': 1536,
                'index_size_mb': 50.5
            }
            
            mock_faiss_stats.return_value = {
                'total_vectors': 500,
                'dimension': 1536,
                'memory_usage_mb': 25.2
            }
            
            # Test Pinecone stats
            self.service.use_pinecone = True
            stats = self.service.get_database_stats()
            
            assert 'total_vectors' in stats
            assert 'dimension' in stats
            assert stats['backend'] == 'pinecone'
            
            # Test FAISS stats
            self.service.use_pinecone = False
            stats = self.service.get_database_stats()
            
            assert 'total_vectors' in stats
            assert 'dimension' in stats
            assert stats['backend'] == 'faiss'
    
    def test_delete_chunks(self):
        """Test chunk deletion"""
        with patch.object(self.service, 'pinecone_index') as mock_index:
            mock_index.delete.return_value = {'deleted_count': 2}
            
            self.service.use_pinecone = True
            chunk_ids = ['chunk1', 'chunk2']
            
            result = self.service.delete_chunks(chunk_ids)
            
            assert result['deleted_count'] == 2
            mock_index.delete.assert_called_once_with(ids=chunk_ids)
    
    def test_update_similarity_weights(self):
        """Test updating similarity weights"""
        new_weights = {
            'semantic': 0.5,
            'keyword': 0.3,
            'structure': 0.1,
            'position': 0.05,
            'metadata': 0.05
        }
        
        self.service.update_similarity_weights(new_weights)
        
        # Verify weights were updated
        for key, value in new_weights.items():
            assert self.service.similarity_weights[key] == value
        
        # Verify weights sum to 1.0
        total_weight = sum(self.service.similarity_weights.values())
        assert abs(total_weight - 1.0) < 0.01


class TestVectorDatabaseIntegration:
    """Integration tests for vector database service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = VectorDatabaseService()
    
    def test_end_to_end_storage_and_search(self):
        """Test complete storage and search workflow"""
        with patch('app.services.vector_database.faiss') as mock_faiss:
            # Mock FAISS index
            mock_index = Mock()
            mock_faiss.IndexFlatIP.return_value = mock_index
            mock_index.add.return_value = None
            mock_index.ntotal = 3
            
            # Mock search results
            mock_index.search.return_value = (
                np.array([[0.9, 0.8, 0.7]]),  # Scores
                np.array([[0, 1, 2]])         # Indices
            )
            
            # Initialize service with FAISS
            self.service.use_pinecone = False
            self.service._initialize_faiss(1536)
            self.service.faiss_index = mock_index
            
            # Test data
            chunks_with_embeddings = [
                {
                    'chunk_id': 'chunk1',
                    'content': 'Insurance policy covers collision damage with $500 deductible.',
                    'embedding': [0.1] * 1536,
                    'structure_type': 'section',
                    'has_headers': True,
                    'confidence_score': 0.9,
                    'start_pos': 1000,
                    'document_length': 10000,
                    'metadata': {
                        'source': 'policy.pdf',
                        'title': 'Insurance Policy',
                        'keywords': ['insurance', 'collision', 'deductible']
                    }
                },
                {
                    'chunk_id': 'chunk2',
                    'content': 'Comprehensive coverage includes theft and vandalism protection.',
                    'embedding': [0.2] * 1536,
                    'structure_type': 'paragraph',
                    'has_headers': False,
                    'confidence_score': 0.8,
                    'start_pos': 3000,
                    'document_length': 10000,
                    'metadata': {
                        'source': 'policy.pdf',
                        'title': 'Insurance Policy',
                        'keywords': ['comprehensive', 'theft', 'vandalism']
                    }
                },
                {
                    'chunk_id': 'chunk3',
                    'content': 'Contact customer service for claims processing assistance.',
                    'embedding': [0.05] * 1536,
                    'structure_type': 'paragraph',
                    'has_headers': False,
                    'confidence_score': 0.6,
                    'start_pos': 8000,
                    'document_length': 10000,
                    'metadata': {
                        'source': 'policy.pdf',
                        'title': 'Insurance Policy',
                        'keywords': ['contact', 'customer', 'claims']
                    }
                }
            ]
            
            # Store embeddings
            storage_result = self.service.store_embeddings(chunks_with_embeddings)
            
            # Verify storage
            assert storage_result['stored_count'] == 3
            assert storage_result['method'] == 'faiss'
            
            # Set up chunk metadata for search
            self.service.chunk_metadata = {
                i: chunk for i, chunk in enumerate(chunks_with_embeddings)
            }
            
            # Search with hybrid scoring
            query = "insurance collision deductible"
            query_embedding = [0.12] * 1536
            
            results = self.service.search_with_hybrid_scoring(
                query, query_embedding, top_k=3, method=SimilarityMethod.HYBRID
            )
            
            # Verify search results
            assert len(results) == 3
            
            # Results should be ordered by final score
            scores = [result['final_score'] for result in results]
            assert scores == sorted(scores, reverse=True)
            
            # First result should be most relevant (chunk1 about collision)
            best_result = results[0]
            assert best_result['chunk_id'] == 'chunk1'
            assert 'collision' in best_result['content']
            assert 'deductible' in best_result['content']
    
    def test_performance_with_large_dataset(self):
        """Test performance with large dataset"""
        with patch('app.services.vector_database.faiss') as mock_faiss:
            # Mock FAISS index
            mock_index = Mock()
            mock_faiss.IndexFlatIP.return_value = mock_index
            mock_index.add.return_value = None
            mock_index.ntotal = 10000
            
            # Create large dataset
            large_dataset = [
                {
                    'chunk_id': f'chunk{i}',
                    'content': f'Content for chunk {i} with various terms and information.',
                    'embedding': [0.1 + (i * 0.001)] * 1536,
                    'metadata': {'source': f'doc{i % 100}.pdf'}
                }
                for i in range(10000)
            ]
            
            # Initialize service
            self.service.use_pinecone = False
            self.service._initialize_faiss(1536)
            self.service.faiss_index = mock_index
            
            # Measure storage performance
            import time
            start_time = time.time()
            storage_result = self.service.store_embeddings(large_dataset)
            storage_time = time.time() - start_time
            
            # Verify storage completed efficiently
            assert storage_result['stored_count'] == 10000
            assert storage_time < 10.0  # Should complete within 10 seconds
            
            # Mock search results for performance test
            mock_index.search.return_value = (
                np.array([[0.9] * 100]),  # Top 100 scores
                np.array([list(range(100))])  # Top 100 indices
            )
            
            # Set up metadata for search
            self.service.chunk_metadata = {
                i: large_dataset[i] for i in range(100)
            }
            
            # Measure search performance
            query_embedding = [0.15] * 1536
            start_time = time.time()
            results = self.service.search_similar_chunks(query_embedding, top_k=100)
            search_time = time.time() - start_time
            
            # Verify search completed efficiently
            assert len(results) == 100
            assert search_time < 5.0  # Should complete within 5 seconds


if __name__ == "__main__":
    pytest.main([__file__, "-v"])