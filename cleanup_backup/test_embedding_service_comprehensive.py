"""
Comprehensive unit tests for embedding service
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import List, Dict, Any

from app.services.embedding_service import EmbeddingService
from app.core.token_monitor import TokenUsage


class TestEmbeddingService:
    """Comprehensive tests for EmbeddingService class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = EmbeddingService()
    
    def test_initialization(self):
        """Test EmbeddingService initialization"""
        assert self.service is not None
        assert self.service.model == "text-embedding-ada-002"
        assert self.service.max_tokens == 8191
        assert self.service.batch_size == 100
    
    @pytest.mark.asyncio
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embedding_success(self, mock_token_monitor, mock_openai):
        """Test successful single embedding generation"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 100
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.return_value = "optimized text"
        mock_token_monitor.record_usage.return_value = None
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3]
        mock_response.usage.total_tokens = 100
        mock_openai.return_value = mock_response
        
        text = "Test text for embedding"
        embedding, usage = await self.service.generate_embedding(text)
        
        # Verify results
        assert embedding == [0.1, 0.2, 0.3]
        assert isinstance(usage, TokenUsage)
        
        # Verify API call
        mock_openai.assert_called_once()
        call_args = mock_openai.call_args
        assert call_args[1]['input'] == "optimized text"
        assert call_args[1]['model'] == self.service.model
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embedding_budget_exceeded(self, mock_token_monitor):
        """Test embedding generation when budget is exceeded"""
        # Mock token monitor to indicate budget exceeded
        mock_token_monitor.estimate_tokens.return_value = 10000
        mock_token_monitor.check_budget.return_value = (False, "Budget exceeded")
        
        text = "Test text for embedding"
        
        with pytest.raises(ValueError) as exc_info:
            await self.service.generate_embedding(text)
        
        assert "Token budget exceeded" in str(exc_info.value)
    
    @pytest.mark.asyncio
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embedding_api_error(self, mock_token_monitor, mock_openai):
        """Test embedding generation with API error"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 100
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.return_value = "optimized text"
        
        # Mock OpenAI to raise exception
        mock_openai.side_effect = Exception("API Error")
        
        text = "Test text for embedding"
        
        with pytest.raises(Exception) as exc_info:
            await self.service.generate_embedding(text)
        
        assert "API Error" in str(exc_info.value)
    
    @pytest.mark.asyncio
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embeddings_batch_success(self, mock_token_monitor, mock_openai):
        """Test successful batch embedding generation"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 50
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
        mock_token_monitor.record_usage.return_value = None
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock(), Mock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3]
        mock_response.data[1].embedding = [0.4, 0.5, 0.6]
        mock_response.usage.total_tokens = 100
        mock_openai.return_value = mock_response
        
        texts = ["Text 1", "Text 2"]
        embeddings, usages = await self.service.generate_embeddings_batch(texts)
        
        # Verify results
        assert len(embeddings) == 2
        assert embeddings[0] == [0.1, 0.2, 0.3]
        assert embeddings[1] == [0.4, 0.5, 0.6]
        assert len(usages) == 2
        
        # Verify API call
        mock_openai.assert_called_once()
        call_args = mock_openai.call_args
        assert call_args[1]['input'] == texts
    
    @pytest.mark.asyncio
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embeddings_batch_large_batch(self, mock_token_monitor, mock_openai):
        """Test batch embedding generation with large batch (should split)"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 50
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
        mock_token_monitor.record_usage.return_value = None
        
        # Mock OpenAI response for each batch
        def mock_openai_response(*args, **kwargs):
            batch_size = len(kwargs['input'])
            mock_response = Mock()
            mock_response.data = [Mock() for _ in range(batch_size)]
            for i, data in enumerate(mock_response.data):
                data.embedding = [0.1 * (i + 1)] * 3
            mock_response.usage.total_tokens = batch_size * 50
            return mock_response
        
        mock_openai.side_effect = mock_openai_response
        
        # Create large batch (more than batch_size)
        texts = [f"Text {i}" for i in range(150)]  # More than batch_size of 100
        
        embeddings, usages = await self.service.generate_embeddings_batch(texts)
        
        # Verify results
        assert len(embeddings) == 150
        assert len(usages) == 150
        
        # Should have made 2 API calls (100 + 50)
        assert mock_openai.call_count == 2
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.cache_service')
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embeddings_for_chunks_with_caching(self, mock_token_monitor, mock_openai, mock_cache):
        """Test embedding generation for chunks with caching"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 50
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
        mock_token_monitor.record_usage.return_value = None
        
        # Mock cache (no cached embeddings initially)
        mock_cache.get_document_embeddings.return_value = None
        mock_cache.cache_document_embeddings.return_value = None
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.data = [Mock(), Mock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3]
        mock_response.data[1].embedding = [0.4, 0.5, 0.6]
        mock_response.usage.total_tokens = 100
        mock_openai.return_value = mock_response
        
        chunks = [
            {
                "content": "Chunk 1 content",
                "content_hash": "hash1",
                "metadata": {"document_id": "doc1"}
            },
            {
                "content": "Chunk 2 content",
                "content_hash": "hash2",
                "metadata": {"document_id": "doc1"}
            }
        ]
        
        result_chunks, usages = await self.service.generate_embeddings_for_chunks(chunks)
        
        # Verify results
        assert len(result_chunks) == 2
        assert result_chunks[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result_chunks[1]["embedding"] == [0.4, 0.5, 0.6]
        assert len(usages) == 2
        
        # Verify caching was attempted
        mock_cache.get_document_embeddings.assert_called()
        mock_cache.cache_document_embeddings.assert_called()
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.cache_service')
    async def test_generate_embeddings_for_chunks_cache_hit(self, mock_cache):
        """Test embedding generation with cache hit"""
        # Mock cache to return cached embeddings
        cached_embeddings = [
            {"content_hash": "hash1", "embedding": [0.1, 0.2, 0.3]},
            {"content_hash": "hash2", "embedding": [0.4, 0.5, 0.6]}
        ]
        mock_cache.get_document_embeddings.return_value = cached_embeddings
        
        chunks = [
            {
                "content": "Chunk 1 content",
                "content_hash": "hash1",
                "metadata": {"document_id": "doc1"}
            },
            {
                "content": "Chunk 2 content",
                "content_hash": "hash2",
                "metadata": {"document_id": "doc1"}
            }
        ]
        
        result_chunks, usages = await self.service.generate_embeddings_for_chunks(chunks)
        
        # Verify results from cache
        assert len(result_chunks) == 2
        assert result_chunks[0]["embedding"] == [0.1, 0.2, 0.3]
        assert result_chunks[1]["embedding"] == [0.4, 0.5, 0.6]
        assert len(usages) == 0  # No token usage for cached results
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.parallel_processor')
    @patch('openai.Embedding.acreate')
    @patch('app.services.embedding_service.token_monitor')
    async def test_generate_embeddings_parallel_processing(self, mock_token_monitor, mock_openai, mock_parallel):
        """Test parallel embedding generation"""
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 50
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
        mock_token_monitor.record_usage.return_value = None
        
        # Mock parallel processor
        async def mock_process_batch(batch, func):
            # Simulate parallel processing
            results = []
            for item in batch:
                # Mock embedding result
                result = ([0.1, 0.2, 0.3], TokenUsage(
                    prompt_tokens=50,
                    completion_tokens=0,
                    total_tokens=50,
                    estimated_cost=0.01
                ))
                results.append(result)
            return results
        
        mock_parallel.process_batch_parallel.side_effect = mock_process_batch
        
        texts = ["Text 1", "Text 2", "Text 3"]
        
        # Enable parallel processing
        embeddings, usages = await self.service.generate_embeddings_batch_parallel(texts)
        
        # Verify results
        assert len(embeddings) == 3
        assert len(usages) == 3
        assert all(emb == [0.1, 0.2, 0.3] for emb in embeddings)
        
        # Verify parallel processing was used
        mock_parallel.process_batch_parallel.assert_called_once()
    
    def test_estimate_embedding_cost(self):
        """Test embedding cost estimation"""
        texts = ["Short text", "This is a longer text with more tokens"]
        
        with patch('app.services.embedding_service.token_monitor') as mock_token_monitor:
            mock_token_monitor.estimate_tokens.side_effect = [10, 20]
            mock_token_monitor.calculate_cost.side_effect = [0.001, 0.002]
            
            total_cost = self.service.estimate_embedding_cost(texts)
            
            assert total_cost == 0.003
            assert mock_token_monitor.estimate_tokens.call_count == 2
            assert mock_token_monitor.calculate_cost.call_count == 2
    
    def test_optimize_text_for_embedding(self):
        """Test text optimization for embedding"""
        # Test with text under limit
        short_text = "This is a short text."
        optimized = self.service.optimize_text_for_embedding(short_text)
        assert optimized == short_text
        
        # Test with text over limit
        long_text = "word " * 10000  # Very long text
        optimized = self.service.optimize_text_for_embedding(long_text)
        assert len(optimized) < len(long_text)
        assert optimized.endswith("...")  # Should be truncated
    
    def test_validate_embedding_input(self):
        """Test embedding input validation"""
        # Valid inputs
        assert self.service._validate_embedding_input("Valid text") is True
        assert self.service._validate_embedding_input("Text with numbers 123") is True
        
        # Invalid inputs
        assert self.service._validate_embedding_input("") is False
        assert self.service._validate_embedding_input("   ") is False
        assert self.service._validate_embedding_input(None) is False
    
    @pytest.mark.asyncio
    async def test_embedding_quality_check(self):
        """Test embedding quality validation"""
        # Valid embedding
        valid_embedding = [0.1] * 1536  # Correct dimension
        assert self.service._validate_embedding_quality(valid_embedding) is True
        
        # Invalid embeddings
        assert self.service._validate_embedding_quality([]) is False
        assert self.service._validate_embedding_quality([0.1] * 100) is False  # Wrong dimension
        assert self.service._validate_embedding_quality(None) is False
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.logger')
    async def test_error_logging(self, mock_logger):
        """Test error logging functionality"""
        with patch('openai.Embedding.acreate') as mock_openai:
            mock_openai.side_effect = Exception("API Error")
            
            with patch('app.services.embedding_service.token_monitor') as mock_token_monitor:
                mock_token_monitor.estimate_tokens.return_value = 100
                mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                mock_token_monitor.optimize_text_for_tokens.return_value = "text"
                
                try:
                    await self.service.generate_embedding("test text")
                except Exception:
                    pass
                
                # Verify error was logged
                mock_logger.error.assert_called()
    
    def test_get_embedding_stats(self):
        """Test embedding statistics retrieval"""
        stats = self.service.get_embedding_stats()
        
        # Verify stats structure
        assert 'total_embeddings_generated' in stats
        assert 'total_tokens_used' in stats
        assert 'total_cost' in stats
        assert 'average_tokens_per_embedding' in stats
        assert 'cache_hit_rate' in stats
        
        # Verify stats are numeric
        for key, value in stats.items():
            if key != 'cache_hit_rate':
                assert isinstance(value, (int, float))
    
    @pytest.mark.asyncio
    async def test_batch_size_optimization(self):
        """Test batch size optimization based on content"""
        # Test with small texts (should use larger batches)
        small_texts = ["short"] * 200
        optimal_batch_size = self.service._calculate_optimal_batch_size(small_texts)
        assert optimal_batch_size >= self.service.batch_size
        
        # Test with large texts (should use smaller batches)
        large_texts = ["very long text " * 100] * 50
        optimal_batch_size = self.service._calculate_optimal_batch_size(large_texts)
        assert optimal_batch_size <= self.service.batch_size
    
    @pytest.mark.asyncio
    @patch('app.services.embedding_service.asyncio.sleep')
    async def test_rate_limiting(self, mock_sleep):
        """Test rate limiting functionality"""
        with patch('openai.Embedding.acreate') as mock_openai:
            # Mock rate limit error
            rate_limit_error = Exception("Rate limit exceeded")
            rate_limit_error.status_code = 429
            mock_openai.side_effect = [rate_limit_error, Mock()]
            
            # Mock successful response after retry
            mock_response = Mock()
            mock_response.data = [Mock()]
            mock_response.data[0].embedding = [0.1, 0.2, 0.3]
            mock_response.usage.total_tokens = 100
            mock_openai.side_effect = [rate_limit_error, mock_response]
            
            with patch('app.services.embedding_service.token_monitor') as mock_token_monitor:
                mock_token_monitor.estimate_tokens.return_value = 100
                mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                mock_token_monitor.optimize_text_for_tokens.return_value = "text"
                mock_token_monitor.record_usage.return_value = None
                
                # Should retry and succeed
                embedding, usage = await self.service.generate_embedding("test text")
                
                assert embedding == [0.1, 0.2, 0.3]
                assert mock_openai.call_count == 2  # Initial call + retry
                mock_sleep.assert_called()  # Should have waited before retry


class TestEmbeddingServiceIntegration:
    """Integration tests for embedding service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = EmbeddingService()
    
    @pytest.mark.asyncio
    async def test_end_to_end_embedding_workflow(self):
        """Test complete embedding workflow"""
        with patch('openai.Embedding.acreate') as mock_openai, \
             patch('app.services.embedding_service.token_monitor') as mock_token_monitor, \
             patch('app.services.embedding_service.cache_service') as mock_cache:
            
            # Mock dependencies
            mock_token_monitor.estimate_tokens.return_value = 50
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
            mock_token_monitor.record_usage.return_value = None
            
            mock_cache.get_document_embeddings.return_value = None
            mock_cache.cache_document_embeddings.return_value = None
            
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.data = [Mock() for _ in range(3)]
            for i, data in enumerate(mock_response.data):
                data.embedding = [0.1 * (i + 1)] * 1536
            mock_response.usage.total_tokens = 150
            mock_openai.return_value = mock_response
            
            # Test data
            chunks = [
                {
                    "content": f"Chunk {i} content with some text",
                    "content_hash": f"hash{i}",
                    "metadata": {"document_id": "doc1", "chunk_index": i}
                }
                for i in range(3)
            ]
            
            # Process embeddings
            result_chunks, usages = await self.service.generate_embeddings_for_chunks(chunks)
            
            # Verify results
            assert len(result_chunks) == 3
            assert len(usages) == 3
            
            for i, chunk in enumerate(result_chunks):
                assert "embedding" in chunk
                assert len(chunk["embedding"]) == 1536
                assert chunk["content"] == f"Chunk {i} content with some text"
                assert chunk["content_hash"] == f"hash{i}"
            
            # Verify all usages are recorded
            for usage in usages:
                assert isinstance(usage, TokenUsage)
                assert usage.total_tokens > 0
    
    @pytest.mark.asyncio
    async def test_performance_with_large_batch(self):
        """Test performance with large batch of embeddings"""
        with patch('openai.Embedding.acreate') as mock_openai, \
             patch('app.services.embedding_service.token_monitor') as mock_token_monitor:
            
            # Mock dependencies
            mock_token_monitor.estimate_tokens.return_value = 50
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.optimize_text_for_tokens.side_effect = lambda x, *args: x
            mock_token_monitor.record_usage.return_value = None
            
            # Mock OpenAI to return appropriate batch sizes
            def mock_openai_response(*args, **kwargs):
                batch_size = len(kwargs['input'])
                mock_response = Mock()
                mock_response.data = [Mock() for _ in range(batch_size)]
                for i, data in enumerate(mock_response.data):
                    data.embedding = [0.1] * 1536
                mock_response.usage.total_tokens = batch_size * 50
                return mock_response
            
            mock_openai.side_effect = mock_openai_response
            
            # Create large batch
            texts = [f"Text content {i}" for i in range(250)]
            
            import time
            start_time = time.time()
            embeddings, usages = await self.service.generate_embeddings_batch(texts)
            end_time = time.time()
            
            processing_time = end_time - start_time
            
            # Verify results
            assert len(embeddings) == 250
            assert len(usages) == 250
            assert processing_time < 30.0  # Should complete within 30 seconds
            
            # Should have made multiple API calls due to batching
            assert mock_openai.call_count >= 3  # 250 items / 100 batch_size = 3 calls


if __name__ == "__main__":
    pytest.main([__file__, "-v"])