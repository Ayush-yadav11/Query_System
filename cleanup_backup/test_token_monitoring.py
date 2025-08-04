"""
Tests for token usage monitoring and optimization
"""

import pytest
import asyncio
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock
import json

from app.core.token_monitor import (
    TokenUsage, TokenBudget, TokenCounter, TokenMonitor, token_monitor
)
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service


class TestTokenUsage:
    """Test TokenUsage dataclass"""
    
    def test_token_usage_creation(self):
        """Test TokenUsage creation and serialization"""
        usage = TokenUsage(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            estimated_cost=0.005,
            model="gpt-4-turbo-preview",
            operation_type="completion"
        )
        
        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.estimated_cost == 0.005
        assert usage.model == "gpt-4-turbo-preview"
        assert usage.operation_type == "completion"
        assert isinstance(usage.timestamp, datetime)
        
        # Test serialization
        usage_dict = usage.to_dict()
        assert usage_dict["prompt_tokens"] == 100
        assert usage_dict["completion_tokens"] == 50
        assert usage_dict["total_tokens"] == 150
        assert "timestamp" in usage_dict


class TestTokenBudget:
    """Test TokenBudget functionality"""
    
    def test_budget_creation(self):
        """Test budget creation with defaults"""
        budget = TokenBudget()
        assert budget.daily_limit == 100000
        assert budget.hourly_limit == 10000
        assert budget.current_daily_usage == 0
        assert budget.current_hourly_usage == 0
    
    def test_budget_consumption(self):
        """Test token consumption within budget"""
        budget = TokenBudget(daily_limit=1000, hourly_limit=100)
        
        # Test consumption within limits
        can_consume, message = budget.can_consume(50)
        assert can_consume is True
        assert "Within budget" in message
        
        budget.consume(50)
        assert budget.current_daily_usage == 50
        assert budget.current_hourly_usage == 50
        
        # Test consumption at limits
        can_consume, message = budget.can_consume(51)
        assert can_consume is False
        assert "Hourly token limit exceeded" in message
    
    def test_budget_reset(self):
        """Test budget reset functionality"""
        budget = TokenBudget(daily_limit=1000, hourly_limit=100)
        budget.consume(50)
        
        # Simulate hour passing
        budget.last_reset_hourly = datetime.utcnow() - timedelta(hours=2)
        budget.reset_if_needed()
        
        assert budget.current_hourly_usage == 0
        assert budget.current_daily_usage == 50  # Daily should not reset
    
    def test_remaining_tokens(self):
        """Test remaining token calculation"""
        budget = TokenBudget(daily_limit=1000, hourly_limit=100)
        budget.consume(30)
        
        remaining = budget.get_remaining()
        assert remaining["daily_remaining"] == 970
        assert remaining["hourly_remaining"] == 70


class TestTokenCounter:
    """Test TokenCounter functionality"""
    
    def test_token_counting(self):
        """Test basic token counting"""
        counter = TokenCounter()
        
        # Test simple text
        text = "Hello world, this is a test."
        tokens = counter.count_tokens(text, "gpt-4-turbo-preview")
        assert tokens > 0
        assert isinstance(tokens, int)
    
    def test_message_token_counting(self):
        """Test token counting for chat messages"""
        counter = TokenCounter()
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ]
        
        tokens = counter.count_tokens_for_messages(messages, "gpt-4-turbo-preview")
        assert tokens > 0
        assert isinstance(tokens, int)
    
    def test_completion_token_estimation(self):
        """Test completion token estimation"""
        counter = TokenCounter()
        
        prompt_tokens = 100
        estimated = counter.estimate_completion_tokens(prompt_tokens, max_tokens=200)
        assert estimated <= 200
        assert estimated > 0
    
    def test_encoder_caching(self):
        """Test that encoders are cached properly"""
        counter = TokenCounter()
        
        # First call should create encoder
        tokens1 = counter.count_tokens("test", "gpt-4-turbo-preview")
        
        # Second call should use cached encoder
        tokens2 = counter.count_tokens("test", "gpt-4-turbo-preview")
        
        assert tokens1 == tokens2
        assert "gpt-4-turbo-preview" in counter._encoders


class TestTokenMonitor:
    """Test TokenMonitor functionality"""
    
    def test_monitor_creation(self):
        """Test monitor creation and initialization"""
        monitor = TokenMonitor()
        assert isinstance(monitor.counter, TokenCounter)
        assert isinstance(monitor.budget, TokenBudget)
        assert monitor.usage_history == []
    
    def test_token_estimation(self):
        """Test token estimation through monitor"""
        monitor = TokenMonitor()
        
        text = "This is a test sentence for token estimation."
        tokens = monitor.estimate_tokens(text)
        assert tokens > 0
        assert isinstance(tokens, int)
    
    def test_cost_calculation(self):
        """Test cost calculation"""
        monitor = TokenMonitor()
        
        usage = TokenUsage(
            prompt_tokens=100,
            completion_tokens=50,
            model="gpt-4-turbo-preview"
        )
        
        cost = monitor.calculate_cost(usage)
        assert cost > 0
        assert isinstance(cost, float)
    
    def test_usage_recording(self):
        """Test usage recording and history"""
        monitor = TokenMonitor()
        
        usage = monitor.record_usage(
            prompt_tokens=100,
            completion_tokens=50,
            model="gpt-4-turbo-preview",
            operation_type="test"
        )
        
        assert len(monitor.usage_history) == 1
        assert usage.total_tokens == 150
        assert usage.estimated_cost > 0
    
    def test_usage_stats(self):
        """Test usage statistics generation"""
        monitor = TokenMonitor()
        
        # Record some usage
        monitor.record_usage(100, 50, "gpt-4-turbo-preview", "completion")
        monitor.record_usage(200, 100, "text-embedding-ada-002", "embedding")
        
        stats = monitor.get_usage_stats(24)
        
        assert stats["total_tokens"] == 450
        assert stats["operations_count"] == 2
        assert "by_model" in stats
        assert "by_operation_type" in stats
        assert "budget_status" in stats
    
    def test_text_optimization(self):
        """Test text optimization for token limits"""
        monitor = TokenMonitor()
        
        long_text = "This is a very long text. " * 100
        original_tokens = monitor.estimate_tokens(long_text)
        
        optimized_text = monitor.optimize_text_for_tokens(long_text, 50)
        optimized_tokens = monitor.estimate_tokens(optimized_text)
        
        assert optimized_tokens <= 50
        assert len(optimized_text) < len(long_text)
    
    def test_budget_checking(self):
        """Test budget checking functionality"""
        monitor = TokenMonitor()
        monitor.budget.daily_limit = 1000
        monitor.budget.hourly_limit = 100
        
        # Should be within budget initially
        can_proceed, message = monitor.check_budget(50)
        assert can_proceed is True
        
        # Consume most of hourly budget
        monitor.budget.consume(95)
        
        # Should exceed hourly budget
        can_proceed, message = monitor.check_budget(10)
        assert can_proceed is False
        assert "Hourly" in message
    
    def test_export_functionality(self):
        """Test usage data export"""
        monitor = TokenMonitor()
        
        # Record some usage
        monitor.record_usage(100, 50, "gpt-4-turbo-preview", "completion")
        
        export_data = monitor.export_usage_data(24)
        parsed_data = json.loads(export_data)
        
        assert "export_timestamp" in parsed_data
        assert "summary" in parsed_data
        assert "detailed_usage" in parsed_data
        assert len(parsed_data["detailed_usage"]) == 1


class TestEmbeddingServiceIntegration:
    """Test embedding service integration with token monitoring"""
    
    @pytest.mark.asyncio
    async def test_embedding_with_monitoring(self):
        """Test embedding generation with token monitoring"""
        with patch('openai.Embedding.acreate') as mock_create:
            mock_create.return_value = {
                'data': [{'embedding': [0.1, 0.2, 0.3]}]
            }
            
            text = "Test text for embedding"
            embedding, usage = await embedding_service.generate_embedding(text)
            
            assert len(embedding) == 3
            assert isinstance(usage, TokenUsage)
            assert usage.operation_type == "embedding"
            assert usage.total_tokens > 0
    
    @pytest.mark.asyncio
    async def test_batch_embedding_with_monitoring(self):
        """Test batch embedding generation with token monitoring"""
        with patch('openai.Embedding.acreate') as mock_create:
            mock_create.return_value = {
                'data': [
                    {'embedding': [0.1, 0.2, 0.3]},
                    {'embedding': [0.4, 0.5, 0.6]}
                ]
            }
            
            texts = ["Text 1", "Text 2"]
            embeddings, usages = await embedding_service.generate_embeddings_batch(texts)
            
            assert len(embeddings) == 2
            assert len(usages) == 2
            assert all(isinstance(usage, TokenUsage) for usage in usages)
    
    @pytest.mark.asyncio
    async def test_optimized_embedding_generation(self):
        """Test optimized embedding generation"""
        with patch('openai.Embedding.acreate') as mock_create:
            mock_create.return_value = {
                'data': [{'embedding': [0.1, 0.2, 0.3]}]
            }
            
            texts = ["Short text", "This is a longer text that might need optimization"]
            embeddings, metadata = await embedding_service.generate_embeddings_optimized(
                texts, max_tokens_per_text=10
            )
            
            assert len(embeddings) == 2
            assert "processing_time" in metadata
            assert "total_cost" in metadata
            assert "budget_status" in metadata
    
    def test_token_usage_stats(self):
        """Test token usage statistics retrieval"""
        stats = embedding_service.get_token_usage_stats(24)
        
        assert isinstance(stats, dict)
        assert "total_tokens" in stats
        assert "budget_status" in stats


class TestLLMServiceIntegration:
    """Test LLM service integration with token monitoring"""
    
    @pytest.mark.asyncio
    async def test_query_processing_with_monitoring(self):
        """Test query processing with token monitoring"""
        with patch('openai.ChatCompletion.acreate') as mock_create:
            mock_create.return_value = Mock(
                choices=[Mock(message=Mock(content="Test answer"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50)
            )
            
            question = "What is the capital of France?"
            context_chunks = [{"content": "France is a country in Europe."}]
            
            result = await llm_service.process_query(question, context_chunks)
            
            assert "token_usage" in result
            assert "estimated_cost" in result
            assert result["token_usage"]["total_tokens"] == 150
    
    def test_context_optimization(self):
        """Test context optimization for token efficiency"""
        context_chunks = [
            {"content": "Short chunk", "similarity_score": 0.9},
            {"content": "This is a much longer chunk that contains more detailed information", "similarity_score": 0.8},
            {"content": "Another chunk", "similarity_score": 0.7}
        ]
        
        question = "Test question"
        optimized_chunks = llm_service.optimize_context_for_tokens(
            context_chunks, question, max_context_tokens=100
        )
        
        assert len(optimized_chunks) <= len(context_chunks)
        # Should prioritize higher similarity scores
        if optimized_chunks:
            assert optimized_chunks[0]["similarity_score"] >= optimized_chunks[-1]["similarity_score"]
    
    @pytest.mark.asyncio
    async def test_optimized_query_processing(self):
        """Test optimized query processing"""
        with patch('openai.ChatCompletion.acreate') as mock_create:
            mock_create.return_value = Mock(
                choices=[Mock(message=Mock(content="Test answer"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50)
            )
            
            question = "Test question"
            context_chunks = [{"content": "Test context", "similarity_score": 0.9}]
            
            result = await llm_service.process_query_optimized(
                question, context_chunks, max_context_tokens=1000
            )
            
            assert "optimization_metadata" in result
            assert "original_chunks_count" in result["optimization_metadata"]
            assert "optimized_chunks_count" in result["optimization_metadata"]
    
    def test_cost_estimation(self):
        """Test query cost estimation"""
        question = "What is the capital of France?"
        context_chunks = [{"content": "France is a country in Europe."}]
        
        estimation = llm_service.estimate_query_cost(question, context_chunks)
        
        assert "estimated_prompt_tokens" in estimation
        assert "estimated_completion_tokens" in estimation
        assert "estimated_total_tokens" in estimation
        assert "estimated_cost" in estimation
        assert "budget_status" in estimation


class TestTokenMonitorIntegration:
    """Test global token monitor integration"""
    
    def test_global_monitor_access(self):
        """Test global token monitor instance"""
        assert token_monitor is not None
        assert isinstance(token_monitor, TokenMonitor)
    
    def test_budget_status_retrieval(self):
        """Test budget status retrieval"""
        status = token_monitor.get_budget_status()
        
        assert "daily_limit" in status
        assert "hourly_limit" in status
        assert "daily_used" in status
        assert "hourly_used" in status
        assert "daily_remaining" in status
        assert "hourly_remaining" in status
    
    def test_usage_history_management(self):
        """Test usage history management and cleanup"""
        # Record many usage entries
        for i in range(1005):
            token_monitor.record_usage(10, 5, "test-model", "test")
        
        # Should keep only last 1000 entries
        assert len(token_monitor.usage_history) == 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])