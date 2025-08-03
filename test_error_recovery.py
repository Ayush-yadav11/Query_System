"""
Tests for error recovery and graceful degradation functionality
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import List, Dict, Any

from app.core.error_recovery import (
    ErrorRecoveryService,
    FailureType,
    RecoveryStrategy,
    CircuitBreakerState,
    with_recovery
)
from app.services.fallback_handlers import (
    DocumentProcessingFallback,
    EmbeddingServiceFallback,
    LLMServiceFallback,
    PartialSuccessHandler
)

class TestErrorRecoveryService:
    """Test cases for ErrorRecoveryService"""
    
    @pytest.fixture
    def recovery_service(self):
        """Create a fresh ErrorRecoveryService instance"""
        return ErrorRecoveryService()
    
    def test_classify_error_network_error(self, recovery_service):
        """Test error classification for network errors"""
        network_errors = [
            Exception("Connection timeout"),
            Exception("Network unreachable"),
            Exception("Connection refused")
        ]
        
        for error in network_errors:
            failure_type = recovery_service.classify_error(error, "test_operation")
            assert failure_type == FailureType.NETWORK_ERROR
    
    def test_classify_error_rate_limit(self, recovery_service):
        """Test error classification for rate limit errors"""
        rate_limit_errors = [
            Exception("Rate limit exceeded"),
            Exception("Too many requests"),
            Exception("Quota exceeded")
        ]
        
        for error in rate_limit_errors:
            failure_type = recovery_service.classify_error(error, "test_operation")
            assert failure_type == FailureType.API_RATE_LIMIT
    
    def test_classify_error_validation(self, recovery_service):
        """Test error classification for validation errors"""
        validation_errors = [
            Exception("Validation failed"),
            Exception("Invalid input"),
            Exception("Bad request")
        ]
        
        for error in validation_errors:
            failure_type = recovery_service.classify_error(error, "test_operation")
            assert failure_type == FailureType.VALIDATION_ERROR
    
    def test_get_recovery_strategy(self, recovery_service):
        """Test recovery strategy selection"""
        strategy_tests = [
            (FailureType.NETWORK_ERROR, RecoveryStrategy.RETRY_WITH_BACKOFF),
            (FailureType.API_RATE_LIMIT, RecoveryStrategy.RETRY_WITH_BACKOFF),
            (FailureType.VALIDATION_ERROR, RecoveryStrategy.FAIL_FAST),
            (FailureType.SERVICE_UNAVAILABLE, RecoveryStrategy.CIRCUIT_BREAKER)
        ]
        
        for failure_type, expected_strategy in strategy_tests:
            strategy = recovery_service.get_recovery_strategy(failure_type, "test_operation")
            assert strategy == expected_strategy
    
    def test_calculate_backoff_delay(self, recovery_service):
        """Test exponential backoff calculation"""
        config = {
            "base_delay": 1.0,
            "max_delay": 60.0,
            "exponential_base": 2.0,
            "jitter": False
        }
        
        # Test exponential growth
        delay1 = recovery_service.calculate_backoff_delay(1, config)
        delay2 = recovery_service.calculate_backoff_delay(2, config)
        delay3 = recovery_service.calculate_backoff_delay(3, config)
        
        assert delay1 == 1.0
        assert delay2 == 2.0
        assert delay3 == 4.0
        
        # Test max delay cap
        delay_large = recovery_service.calculate_backoff_delay(10, config)
        assert delay_large == 60.0
    
    def test_circuit_breaker_states(self, recovery_service):
        """Test circuit breaker state transitions"""
        service_name = "test_service"
        cb = recovery_service.get_circuit_breaker(service_name)
        
        # Initially closed
        assert cb.state == CircuitBreakerState.CLOSED
        assert recovery_service.should_allow_request(service_name) is True
        
        # Record failures to trigger open state
        for _ in range(cb.failure_threshold):
            recovery_service.record_failure(service_name)
        
        assert cb.state == CircuitBreakerState.OPEN
        assert recovery_service.should_allow_request(service_name) is False
        
        # Test half-open after timeout
        cb.last_failure_time = time.time() - cb.recovery_timeout - 1
        assert recovery_service.should_allow_request(service_name) is True
        assert cb.state == CircuitBreakerState.HALF_OPEN
        
        # Record successes to close circuit
        for _ in range(cb.success_threshold):
            recovery_service.record_success(service_name)
        
        assert cb.state == CircuitBreakerState.CLOSED
    
    @pytest.mark.asyncio
    async def test_execute_with_recovery_success(self, recovery_service):
        """Test successful operation execution"""
        async def successful_operation(**kwargs):
            return "success"
        
        result = await recovery_service.execute_with_recovery(
            operation=successful_operation,
            operation_name="test_operation",
            service_name="test_service"
        )
        
        assert result.success is True
        assert result.result == "success"
        assert result.attempts_made == 1
    
    @pytest.mark.asyncio
    async def test_execute_with_recovery_retry(self, recovery_service):
        """Test operation with retries"""
        call_count = 0
        
        async def failing_then_success_operation(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("Temporary failure")
            return "success"
        
        result = await recovery_service.execute_with_recovery(
            operation=failing_then_success_operation,
            operation_name="test_operation",
            service_name="test_service"
        )
        
        assert result.success is True
        assert result.result == "success"
        assert result.attempts_made == 3
    
    @pytest.mark.asyncio
    async def test_execute_with_recovery_fallback(self, recovery_service):
        """Test fallback operation execution"""
        async def failing_operation(**kwargs):
            raise Exception("Operation failed")
        
        async def fallback_operation(**kwargs):
            return "fallback_result"
        
        result = await recovery_service.execute_with_recovery(
            operation=failing_operation,
            operation_name="test_operation",
            service_name="test_service",
            fallback_operation=fallback_operation
        )
        
        assert result.success is True
        assert result.result == "fallback_result"
        assert result.degraded_mode is True
        assert result.recovery_strategy_used == RecoveryStrategy.FALLBACK_TO_CACHE
    
    @pytest.mark.asyncio
    async def test_execute_with_recovery_circuit_breaker(self, recovery_service):
        """Test circuit breaker behavior"""
        service_name = "test_service"
        
        # Trigger circuit breaker
        cb = recovery_service.get_circuit_breaker(service_name)
        cb.state = CircuitBreakerState.OPEN
        cb.last_failure_time = time.time()  # Set recent failure time
        
        async def operation(**kwargs):
            return "success"
        
        async def fallback_operation(**kwargs):
            return "fallback"
        
        result = await recovery_service.execute_with_recovery(
            operation=operation,
            operation_name="test_operation",
            service_name=service_name,
            fallback_operation=fallback_operation
        )
        
        assert result.success is True
        assert result.result == "fallback"
        assert result.degraded_mode is True
        assert result.recovery_strategy_used == RecoveryStrategy.FALLBACK_TO_CACHE
    
    def test_failure_statistics(self, recovery_service):
        """Test failure statistics collection"""
        # Record some failures
        from app.core.error_recovery import FailureContext
        
        failures = [
            FailureContext(
                failure_type=FailureType.NETWORK_ERROR,
                error_message="Network error",
                operation_name="test_op",
                attempt_count=1,
                timestamp=time.time()
            ),
            FailureContext(
                failure_type=FailureType.API_RATE_LIMIT,
                error_message="Rate limit",
                operation_name="test_op",
                attempt_count=1,
                timestamp=time.time()
            )
        ]
        
        for failure in failures:
            recovery_service.record_failure_context(failure)
        
        stats = recovery_service.get_failure_statistics(time_window=3600)
        
        assert stats["total_failures"] == 2
        assert "network_error" in stats["failure_types"]
        assert "api_rate_limit" in stats["failure_types"]
        assert "test_op" in stats["operations"]

class TestDocumentProcessingFallback:
    """Test cases for DocumentProcessingFallback"""
    
    @pytest.mark.asyncio
    async def test_simple_text_extraction(self):
        """Test simple text extraction fallback"""
        file_content = b"This is a test document with some text content."
        filename = "test.txt"
        
        text, metadata = await DocumentProcessingFallback.simple_text_extraction(file_content, filename)
        
        assert "test document" in text
        assert metadata["extraction_method"] == "fallback_text_decode"
        assert metadata["degraded_mode"] is True
        assert "warnings" in metadata
    
    @pytest.mark.asyncio
    async def test_simple_text_extraction_invalid_content(self):
        """Test simple text extraction with invalid content"""
        file_content = b"\x00\x01\x02\x03"  # Invalid UTF-8
        filename = "test.bin"
        
        text, metadata = await DocumentProcessingFallback.simple_text_extraction(file_content, filename)
        
        assert isinstance(text, str)
        assert metadata["extraction_method"] == "fallback_text_decode"
        assert metadata["degraded_mode"] is True
    
    @pytest.mark.asyncio
    async def test_basic_chunking(self):
        """Test basic text chunking fallback"""
        text = "This is a test document. " * 100  # Create long text
        
        chunks = await DocumentProcessingFallback.basic_chunking(text, chunk_size=200)
        
        assert len(chunks) > 1
        assert all(chunk["metadata"]["chunking_method"] == "fallback_basic" for chunk in chunks)
        assert all(chunk["metadata"]["degraded_mode"] is True for chunk in chunks)
        assert all("content_hash" in chunk for chunk in chunks)
    
    @pytest.mark.asyncio
    async def test_basic_chunking_short_text(self):
        """Test basic chunking with short text"""
        text = "Short text"
        
        chunks = await DocumentProcessingFallback.basic_chunking(text, chunk_size=1000)
        
        assert len(chunks) == 1
        assert chunks[0]["content"] == text
        assert chunks[0]["metadata"]["chunking_method"] == "fallback_basic"

class TestEmbeddingServiceFallback:
    """Test cases for EmbeddingServiceFallback"""
    
    @pytest.mark.asyncio
    async def test_cached_embeddings_lookup(self):
        """Test cached embeddings lookup"""
        texts = ["test text 1", "test text 2"]
        
        # Mock cache service
        with patch('app.services.fallback_handlers.cache_service') as mock_cache:
            mock_cache.get = AsyncMock(side_effect=[
                '[[0.1, 0.2, 0.3]]',  # First text cached
                None  # Second text not cached
            ])
            
            embeddings, cache_hits = await EmbeddingServiceFallback.cached_embeddings_lookup(texts)
            
            assert len(embeddings) == 2
            assert embeddings[0] == [[0.1, 0.2, 0.3]]
            assert embeddings[1] is None
            assert cache_hits == [True, False]
    
    @pytest.mark.asyncio
    async def test_simple_text_similarity(self):
        """Test simple text similarity fallback"""
        query_text = "insurance policy coverage"
        document_chunks = [
            {
                "chunk_id": "1",
                "content": "This insurance policy provides comprehensive coverage for various risks.",
                "metadata": {}
            },
            {
                "chunk_id": "2", 
                "content": "The weather was nice today and birds were singing.",
                "metadata": {}
            }
        ]
        
        results = await EmbeddingServiceFallback.simple_text_similarity(query_text, document_chunks)
        
        assert len(results) == 2
        assert results[0]["similarity_score"] > results[1]["similarity_score"]  # First chunk more relevant
        assert all(result["metadata"]["similarity_method"] == "fallback_jaccard" for result in results)
        assert all(result["metadata"]["degraded_mode"] is True for result in results)

class TestLLMServiceFallback:
    """Test cases for LLMServiceFallback"""
    
    @pytest.mark.asyncio
    async def test_template_based_response_what_question(self):
        """Test template-based response for 'what' questions"""
        question = "What is the coverage limit?"
        context_chunks = [
            {
                "content": "The coverage limit is $100,000 per incident.",
                "metadata": {}
            }
        ]
        
        response = await LLMServiceFallback.template_based_response(question, context_chunks)
        
        assert "coverage limit" in response["answer"].lower()
        assert response["confidence_score"] == 0.3
        assert response["degraded_mode"] is True
        assert response["fallback_method"] == "template_based"
        assert "simplified fallback method" in response["answer"]
    
    @pytest.mark.asyncio
    async def test_template_based_response_how_question(self):
        """Test template-based response for 'how' questions"""
        question = "How do I file a claim?"
        context_chunks = [
            {
                "content": "To file a claim, contact customer service at 1-800-CLAIMS.",
                "metadata": {}
            }
        ]
        
        response = await LLMServiceFallback.template_based_response(question, context_chunks)
        
        assert "procedures or processes" in response["answer"]
        assert response["degraded_mode"] is True
    
    @pytest.mark.asyncio
    async def test_cached_similar_response(self):
        """Test cached similar response lookup"""
        question = "What is the deductible amount?"
        
        # Mock cache service
        with patch('app.services.fallback_handlers.cache_service') as mock_cache:
            mock_cache.get = AsyncMock(return_value='{"answer": "The deductible is $500", "confidence_score": 0.8}')
            
            response = await LLMServiceFallback.cached_similar_response(question)
            
            assert response is not None
            assert response["answer"] == "The deductible is $500"
            assert response["degraded_mode"] is True
            assert response["fallback_method"] == "cached_similar"
            assert abs(response["confidence_score"] - 0.6) < 0.01  # Reduced from 0.8

class TestPartialSuccessHandler:
    """Test cases for PartialSuccessHandler"""
    
    @pytest.mark.asyncio
    async def test_handle_partial_document_processing(self):
        """Test partial document processing handler"""
        error = Exception("Document processing failed")
        document_url = "https://example.com/doc.pdf"
        
        # Mock cache service
        with patch('app.services.fallback_handlers.cache_service') as mock_cache:
            mock_cache.get = AsyncMock(return_value='{"document_id": "cached_123", "chunks_created": 5}')
            
            result = await PartialSuccessHandler.handle_partial_document_processing(
                error=error,
                document_url=document_url
            )
            
            assert result["document_id"] == "cached_123"
            assert result["degraded_mode"] is True
            assert result["partial_success"] is True
    
    @pytest.mark.asyncio
    async def test_handle_partial_question_processing(self):
        """Test partial question processing handler"""
        error = Exception("Some questions failed")
        questions = ["Question 1", "Question 2", "Question 3"]
        processed_answers = [
            {"answer": "Answer 1", "confidence_score": 0.8}
        ]
        failed_indices = [1, 2]
        
        result = await PartialSuccessHandler.handle_partial_question_processing(
            error=error,
            questions=questions,
            processed_answers=processed_answers,
            failed_indices=failed_indices
        )
        
        assert len(result) == 3
        assert result[0]["answer"] == "Answer 1"  # Successful answer preserved
        assert "error while processing" in result[1]["answer"]  # Fallback for failed question
        assert result[1]["degraded_mode"] is True
        assert result[1]["partial_success"] is True

class TestWithRecoveryDecorator:
    """Test cases for the @with_recovery decorator"""
    
    @pytest.mark.asyncio
    async def test_with_recovery_success(self):
        """Test decorator with successful operation"""
        @with_recovery(
            operation_name="test_operation",
            service_name="test_service"
        )
        async def test_function(value):
            return f"processed_{value}"
        
        result = await test_function("test")
        assert result == "processed_test"
    
    @pytest.mark.asyncio
    async def test_with_recovery_with_fallback(self):
        """Test decorator with fallback operation"""
        async def fallback_op(**kwargs):
            return "fallback_result"
        
        @with_recovery(
            operation_name="test_operation",
            service_name="test_service",
            fallback_operation=fallback_op
        )
        async def test_function(value):
            raise Exception("Operation failed")
        
        result = await test_function("test")
        assert result == "fallback_result"

@pytest.mark.asyncio
async def test_integration_error_recovery_flow():
    """Integration test for complete error recovery flow"""
    recovery_service = ErrorRecoveryService()
    
    # Simulate a service that fails initially then succeeds
    call_count = 0
    
    async def unreliable_service(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise Exception("Service temporarily unavailable")
        return {"result": "success", "attempts": call_count}
    
    async def fallback_service(**kwargs):
        return {"result": "fallback", "degraded": True}
    
    # Test successful retry
    result = await recovery_service.execute_with_recovery(
        operation=unreliable_service,
        operation_name="integration_test",
        service_name="test_service",
        fallback_operation=fallback_service
    )
    
    assert result.success is True
    assert result.result["result"] == "success"
    assert result.attempts_made == 3
    
    # Test circuit breaker behavior
    service_name = "circuit_test"
    cb = recovery_service.get_circuit_breaker(service_name)
    
    # Trigger circuit breaker
    for _ in range(cb.failure_threshold):
        recovery_service.record_failure(service_name)
    
    # Should use fallback due to open circuit
    result = await recovery_service.execute_with_recovery(
        operation=unreliable_service,
        operation_name="circuit_test",
        service_name=service_name,
        fallback_operation=fallback_service
    )
    
    assert result.success is True
    assert result.result["result"] == "fallback"
    assert result.degraded_mode is True

if __name__ == "__main__":
    pytest.main([__file__, "-v"])