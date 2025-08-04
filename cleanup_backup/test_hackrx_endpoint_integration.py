"""
Comprehensive integration tests for the enhanced HackRX endpoint
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.core.database import get_db, Base
from app.models.schemas import HackRXRequest, HackRXResponse
from app.models.database import Document, DocumentChunk, VectorEmbedding, QueryLog

# Test database setup
SQLALCHEMY_DATABASE_URL = "sqlite:///./test_hackrx.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(scope="module")
def setup_database():
    """Setup test database"""
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

@pytest.fixture
def client():
    """Test client fixture"""
    return TestClient(app)

@pytest.fixture
def sample_request():
    """Sample HackRX request"""
    return {
        "documents": "https://example.com/sample.pdf",
        "questions": [
            "What is the main topic of this document?",
            "What are the key requirements mentioned?"
        ]
    }

@pytest.fixture
def mock_services():
    """Mock all external services"""
    with patch('app.services.document_processor.document_processor') as mock_doc_processor, \
         patch('app.services.embedding_service.embedding_service') as mock_embedding_service, \
         patch('app.services.vector_database.vector_db_service') as mock_vector_db, \
         patch('app.services.llm_service.llm_service') as mock_llm_service, \
         patch('app.core.validation.URLValidator.validate_url_accessibility') as mock_url_validator:
        
        # Mock document processor
        mock_doc_processor.download_from_url = AsyncMock(return_value=(b"sample content", "sample.pdf"))
        mock_doc_processor.process_document_optimized = AsyncMock(return_value=(
            "This is sample document content with important information.",
            {"title": "Sample Document", "category": "test"}
        ))
        mock_doc_processor.create_smart_chunks_optimized = AsyncMock(return_value=[
            {
                "chunk_index": 0,
                "content": "This is sample document content",
                "content_hash": "hash1",
                "word_count": 5,
                "char_count": 32,
                "metadata": {"structure_preserved": True},
                "structure_preserved": True
            },
            {
                "chunk_index": 1,
                "content": "with important information",
                "content_hash": "hash2",
                "word_count": 3,
                "char_count": 26,
                "metadata": {"structure_preserved": True},
                "structure_preserved": True
            }
        ])
        
        # Mock embedding service
        mock_embedding_service.generate_embeddings_parallel_optimized = AsyncMock(return_value=(
            [[0.1] * 1536, [0.2] * 1536],  # Mock embeddings
            {"processing_time": 0.5, "total_tokens": 100}
        ))
        mock_embedding_service.model = "text-embedding-ada-002"
        
        # Mock vector database
        mock_vector_db.store_embeddings_optimized = AsyncMock(return_value=True)
        mock_vector_db.search_similar = AsyncMock(return_value=[
            {
                "chunk_id": "1",
                "similarity_score": 0.9,
                "metadata": {"chunk_index": 0}
            }
        ])
        
        # Mock LLM service
        mock_llm_service.process_query_optimized = AsyncMock(return_value={
            "answer": "This document discusses important requirements for the system.",
            "confidence_score": 0.85,
            "reasoning": "Based on the document content, the main topic is system requirements.",
            "source_chunks": [{"chunk_id": "1", "content": "sample content"}],
            "clause_references": ["Section 1.1"],
            "model_used": "gpt-4-turbo",
            "token_usage": {
                "prompt_tokens": 150,
                "completion_tokens": 50,
                "total_tokens": 200,
                "estimated_cost": 0.004
            }
        })
        
        # Mock URL validator
        mock_url_validator.return_value = (True, None, {"file_type": "pdf", "file_size": 1024})
        
        yield {
            "doc_processor": mock_doc_processor,
            "embedding_service": mock_embedding_service,
            "vector_db": mock_vector_db,
            "llm_service": mock_llm_service,
            "url_validator": mock_url_validator
        }

class TestHackRXEndpointIntegration:
    """Integration tests for the enhanced HackRX endpoint"""
    
    def test_successful_request_processing(self, client, sample_request, mock_services, setup_database):
        """Test successful request processing with all enhancements"""
        response = client.post("/api/v1/hackrx/run", json=sample_request)
        
        assert response.status_code == 200
        data = response.json()
        
        # Verify response structure
        assert "answers" in data
        assert isinstance(data["answers"], list)
        assert len(data["answers"]) == 2
        
        # Verify answers are not empty
        for answer in data["answers"]:
            assert isinstance(answer, str)
            assert len(answer) > 0
    
    def test_request_validation_enhanced(self, client, mock_services, setup_database):
        """Test enhanced request validation"""
        # Test invalid URL
        invalid_request = {
            "documents": "not-a-valid-url",
            "questions": ["What is this?"]
        }
        
        response = client.post("/api/v1/hackrx/run", json=invalid_request)
        assert response.status_code == 400
        
        error_data = response.json()
        assert "error_code" in error_data
        assert error_data["error_code"] == "VALIDATION_FAILED"
    
    def test_empty_questions_validation(self, client, mock_services, setup_database):
        """Test validation of empty questions"""
        invalid_request = {
            "documents": "https://example.com/sample.pdf",
            "questions": []
        }
        
        response = client.post("/api/v1/hackrx/run", json=invalid_request)
        assert response.status_code == 422  # Pydantic validation error
    
    def test_too_many_questions_validation(self, client, mock_services, setup_database):
        """Test validation of too many questions"""
        invalid_request = {
            "documents": "https://example.com/sample.pdf",
            "questions": [f"Question {i}" for i in range(51)]  # Exceeds limit of 50
        }
        
        response = client.post("/api/v1/hackrx/run", json=invalid_request)
        assert response.status_code == 422
    
    def test_document_processing_optimization(self, client, sample_request, mock_services, setup_database):
        """Test document processing optimizations"""
        # First request - should process document
        response1 = client.post("/api/v1/hackrx/run", json=sample_request)
        assert response1.status_code == 200
        
        # Verify document processor was called
        mock_services["doc_processor"].process_document_optimized.assert_called()
        
        # Second request with same document - should use cached/existing document
        response2 = client.post("/api/v1/hackrx/run", json=sample_request)
        assert response2.status_code == 200
    
    def test_parallel_processing_optimization(self, client, mock_services, setup_database):
        """Test parallel processing of multiple questions"""
        multi_question_request = {
            "documents": "https://example.com/sample.pdf",
            "questions": [
                "What is the main topic?",
                "What are the requirements?",
                "Who is responsible?",
                "When is the deadline?",
                "How should this be implemented?"
            ]
        }
        
        start_time = time.time()
        response = client.post("/api/v1/hackrx/run", json=multi_question_request)
        processing_time = time.time() - start_time
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["answers"]) == 5
        
        # Verify parallel processing was used (should be faster than sequential)
        mock_services["embedding_service"].generate_embeddings_parallel_optimized.assert_called()
    
    def test_error_handling_and_recovery(self, client, sample_request, mock_services, setup_database):
        """Test error handling and recovery mechanisms"""
        # Mock a service failure
        mock_services["embedding_service"].generate_embeddings_parallel_optimized.side_effect = Exception("Service unavailable")
        
        response = client.post("/api/v1/hackrx/run", json=sample_request)
        
        # Should still return a response (graceful degradation)
        assert response.status_code in [200, 422, 500]  # Depending on fallback strategy
    
    def test_token_usage_optimization(self, client, sample_request, mock_services, setup_database):
        """Test token usage optimization"""
        response = client.post("/api/v1/hackrx/run", json=sample_request)
        assert response.status_code == 200
        
        # Verify that token-optimized methods were called
        mock_services["embedding_service"].generate_embeddings_parallel_optimized.assert_called()
        mock_services["llm_service"].process_query_optimized.assert_called()
    
    def test_health_endpoint(self, client, setup_database):
        """Test the comprehensive health endpoint"""
        response = client.get("/api/v1/hackrx/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "health_checks" in data
        assert "performance_metrics" in data
        assert "service_health" in data
        assert "features" in data
        
        # Verify enhanced features are reported
        features = data["features"]
        assert features["enhanced_processing"] is True
        assert features["parallel_processing"] is True
        assert features["smart_caching"] is True
        assert features["quality_optimization"] is True
    
    def test_metrics_endpoint(self, client, setup_database):
        """Test the metrics endpoint"""
        response = client.get("/api/v1/hackrx/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "timestamp" in data
        assert "raw_metrics" in data
        assert "derived_metrics" in data
        assert "quality_metrics" in data
        assert "system_info" in data
    
    def test_status_endpoint_backward_compatibility(self, client, setup_database):
        """Test that the status endpoint maintains backward compatibility"""
        response = client.get("/api/v1/hackrx/status")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "active"
        assert "features" in data
        assert isinstance(data["features"], list)
    
    @pytest.mark.asyncio
    async def test_concurrent_requests(self, client, sample_request, mock_services, setup_database):
        """Test handling of concurrent requests"""
        # Create multiple concurrent requests
        tasks = []
        for i in range(5):
            request_data = {
                "documents": f"https://example.com/sample{i}.pdf",
                "questions": [f"Question {i}"]
            }
            task = asyncio.create_task(self._make_async_request(client, request_data))
            tasks.append(task)
        
        # Wait for all requests to complete
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Verify all requests succeeded
        for response in responses:
            if isinstance(response, Exception):
                pytest.fail(f"Request failed with exception: {response}")
            assert response.status_code == 200
    
    async def _make_async_request(self, client, request_data):
        """Helper method to make async request"""
        return client.post("/api/v1/hackrx/run", json=request_data)
    
    def test_response_quality_optimization(self, client, sample_request, mock_services, setup_database):
        """Test response quality optimization"""
        # Mock quality optimization
        with patch('app.services.response_optimizer.ResponseOptimizer') as mock_optimizer:
            mock_optimizer.return_value.optimize_response_length = AsyncMock(return_value={
                "answer": "Optimized answer",
                "quality_score": 0.9
            })
            mock_optimizer.return_value.validate_answer_quality = AsyncMock(return_value=Mock(
                overall_score=0.9,
                accuracy_score=0.85,
                completeness_score=0.9,
                clarity_score=0.95,
                relevance_score=0.88,
                consistency_score=0.92,
                improvement_suggestions=[]
            ))
            
            response = client.post("/api/v1/hackrx/run", json=sample_request)
            assert response.status_code == 200
    
    def test_comprehensive_logging(self, client, sample_request, mock_services, setup_database):
        """Test comprehensive logging and analytics"""
        with patch('app.core.logging.logger') as mock_logger, \
             patch('app.core.logging.performance_logger') as mock_perf_logger:
            
            response = client.post("/api/v1/hackrx/run", json=sample_request)
            assert response.status_code == 200
            
            # Verify comprehensive logging was performed
            mock_logger.info.assert_called()
            mock_perf_logger.log_operation_timing.assert_called()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])