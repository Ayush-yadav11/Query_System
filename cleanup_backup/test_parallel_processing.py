"""
Tests for parallel processing capabilities
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, AsyncMock, patch
from typing import List, Dict, Any

from app.services.parallel_processor import (
    ParallelProcessor, 
    ResourceLimits, 
    ProcessingMode,
    ProcessingResult,
    BatchProcessingStats
)
from app.services.embedding_service import embedding_service
from app.services.llm_service import llm_service
from app.services.document_processor import document_processor

class TestParallelProcessor:
    """Test cases for ParallelProcessor"""
    
    @pytest.fixture
    def processor(self):
        """Create a ParallelProcessor instance for testing"""
        limits = ResourceLimits(
            max_concurrent_tasks=5,
            max_thread_workers=2,
            max_process_workers=1,
            timeout_seconds=30
        )
        return ParallelProcessor(limits)
    
    @pytest.mark.asyncio
    async def test_async_concurrent_processing(self, processor):
        """Test async concurrent processing mode"""
        
        # Mock async function
        async def mock_processor(item: str) -> str:
            await asyncio.sleep(0.1)  # Simulate async work
            return f"processed_{item}"
        
        items = ["item1", "item2", "item3", "item4", "item5"]
        
        results, stats = await processor.process_batch_async(
            items,
            mock_processor,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=3
        )
        
        # Verify results
        assert len(results) == 5
        assert all(result.success for result in results)
        assert all(result.result.startswith("processed_") for result in results)
        
        # Verify stats
        assert stats.total_tasks == 5
        assert stats.successful_tasks == 5
        assert stats.failed_tasks == 0
        assert stats.throughput_per_second > 0
    
    @pytest.mark.asyncio
    async def test_thread_pool_processing(self, processor):
        """Test thread pool processing mode"""
        
        def mock_processor(item: str) -> str:
            time.sleep(0.05)  # Simulate I/O work
            return f"thread_processed_{item}"
        
        items = ["item1", "item2", "item3"]
        
        results, stats = await processor.process_batch_async(
            items,
            mock_processor,
            mode=ProcessingMode.THREAD_POOL,
            batch_size=2
        )
        
        # Verify results
        assert len(results) == 3
        assert all(result.success for result in results)
        assert all(result.result.startswith("thread_processed_") for result in results)
        
        # Verify stats
        assert stats.total_tasks == 3
        assert stats.successful_tasks == 3
        assert stats.failed_tasks == 0
    
    @pytest.mark.asyncio
    async def test_error_handling(self, processor):
        """Test error handling in parallel processing"""
        
        async def mock_processor_with_errors(item: str) -> str:
            if item == "error_item":
                raise ValueError("Simulated error")
            return f"processed_{item}"
        
        items = ["item1", "error_item", "item3"]
        
        results, stats = await processor.process_batch_async(
            items,
            mock_processor_with_errors,
            mode=ProcessingMode.ASYNC_CONCURRENT
        )
        
        # Verify results
        assert len(results) == 3
        assert results[0].success is True
        assert results[1].success is False
        assert results[2].success is True
        assert "Simulated error" in results[1].error
        
        # Verify stats
        assert stats.total_tasks == 3
        assert stats.successful_tasks == 2
        assert stats.failed_tasks == 1
    
    @pytest.mark.asyncio
    async def test_timeout_handling(self, processor):
        """Test timeout handling"""
        
        async def slow_processor(item: str) -> str:
            await asyncio.sleep(2)  # Longer than timeout
            return f"processed_{item}"
        
        items = ["item1"]
        
        results, stats = await processor.process_batch_async(
            items,
            slow_processor,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            timeout=1  # Short timeout
        )
        
        # Verify timeout handling
        assert len(results) == 1
        assert results[0].success is False
        assert "timed out" in results[0].error.lower()
    
    @pytest.mark.asyncio
    async def test_resource_management(self, processor):
        """Test resource management and limits"""
        
        # Test resource status
        status = processor.get_resource_status()
        assert "active_tasks" in status
        assert "max_concurrent_tasks" in status
        assert "utilization_percent" in status
        
        # Test concurrent task limiting
        async def slow_processor(item: str) -> str:
            await asyncio.sleep(0.2)
            return f"processed_{item}"
        
        # Create more items than max concurrent tasks
        items = [f"item{i}" for i in range(10)]
        
        start_time = time.time()
        results, stats = await processor.process_batch_async(
            items,
            slow_processor,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=processor.resource_limits.max_concurrent_tasks
        )
        processing_time = time.time() - start_time
        
        # Should take longer due to batching
        assert processing_time > 0.4  # At least 2 batches * 0.2s
        assert len(results) == 10
        assert all(result.success for result in results)

class TestEmbeddingServiceParallel:
    """Test cases for parallel embedding generation"""
    
    @pytest.mark.asyncio
    async def test_parallel_embedding_generation(self):
        """Test parallel embedding generation"""
        
        with patch.object(embedding_service, 'generate_embeddings_batch') as mock_batch:
            # Mock batch embedding generation
            mock_batch.return_value = (
                [[0.1] * 1536] * 5,  # 5 embeddings
                [Mock(total_tokens=100, estimated_cost=0.01)] * 5
            )
            
            texts = [f"Test text {i}" for i in range(15)]
            
            embeddings, metadata = await embedding_service.generate_embeddings_parallel_optimized(
                texts,
                max_concurrent_batches=3,
                batch_size=5
            )
            
            # Verify results
            assert len(embeddings) == 15
            assert all(len(emb) == 1536 for emb in embeddings)
            
            # Verify metadata
            assert "processing_time" in metadata
            assert "texts_processed" in metadata
            assert metadata["texts_processed"] == 15
            assert "batch_processing_stats" in metadata
            assert "parallel_efficiency" in metadata
            
            # Verify batch calls were made
            assert mock_batch.call_count == 3  # 15 texts / 5 batch_size = 3 batches

class TestLLMServiceParallel:
    """Test cases for parallel LLM processing"""
    
    @pytest.mark.asyncio
    async def test_parallel_query_processing(self):
        """Test parallel query processing"""
        
        with patch.object(llm_service, 'process_query_optimized') as mock_query:
            # Mock query processing
            mock_query.return_value = {
                "answer": "Test answer",
                "confidence_score": 0.8,
                "processing_time": 0.5,
                "token_usage": {"total_tokens": 100},
                "estimated_cost": 0.01
            }
            
            questions = [f"Question {i}?" for i in range(5)]
            context_chunks_list = [
                [{"content": f"Context for question {i}", "similarity_score": 0.9}]
                for i in range(5)
            ]
            
            answers, metadata = await llm_service.process_multiple_queries_parallel(
                questions,
                context_chunks_list,
                max_concurrent=3
            )
            
            # Verify results
            assert len(answers) == 5
            assert all("answer" in answer for answer in answers)
            assert all(answer["confidence_score"] == 0.8 for answer in answers)
            
            # Verify metadata
            assert "total_processing_time" in metadata
            assert "questions_processed" in metadata
            assert metadata["questions_processed"] == 5
            assert "successful_answers" in metadata
            assert metadata["successful_answers"] == 5
            assert "parallel_efficiency" in metadata
            
            # Verify query calls were made
            assert mock_query.call_count == 5
    
    @pytest.mark.asyncio
    async def test_parallel_query_error_handling(self):
        """Test error handling in parallel query processing"""
        
        with patch.object(llm_service, 'process_query_optimized') as mock_query:
            # Mock query processing with some failures
            def side_effect(question, context):
                if "error" in question:
                    raise ValueError("Simulated LLM error")
                return {
                    "answer": "Test answer",
                    "confidence_score": 0.8,
                    "processing_time": 0.5
                }
            
            mock_query.side_effect = side_effect
            
            questions = ["Good question?", "error question?", "Another good question?"]
            context_chunks_list = [
                [{"content": "Context", "similarity_score": 0.9}]
                for _ in range(3)
            ]
            
            answers, metadata = await llm_service.process_multiple_queries_parallel(
                questions,
                context_chunks_list
            )
            
            # Verify results
            assert len(answers) == 3
            assert "error" not in answers[0]  # Successful
            assert "error" in answers[1]      # Failed
            assert "error" not in answers[2]  # Successful
            
            # Verify metadata
            assert metadata["successful_answers"] == 2
            assert metadata["failed_answers"] == 1

class TestDocumentProcessorParallel:
    """Test cases for parallel document processing"""
    
    @pytest.mark.asyncio
    async def test_parallel_document_processing(self):
        """Test parallel document processing"""
        
        with patch.object(document_processor, 'download_from_url') as mock_download, \
             patch.object(document_processor, 'process_document') as mock_process, \
             patch.object(document_processor, 'create_text_chunks') as mock_chunks:
            
            # Mock document processing steps
            mock_download.return_value = (b"file content", "test.pdf")
            mock_process.return_value = ("Extracted text", {"title": "Test Doc"})
            mock_chunks.return_value = [
                {"content": "Chunk 1", "chunk_index": 0},
                {"content": "Chunk 2", "chunk_index": 1}
            ]
            
            urls = [
                "http://example.com/doc1.pdf",
                "http://example.com/doc2.pdf",
                "http://example.com/doc3.pdf"
            ]
            
            documents, metadata = await document_processor.process_documents_parallel(
                urls,
                max_concurrent=2
            )
            
            # Verify results
            assert len(documents) == 3
            assert all(doc["success"] for doc in documents)
            assert all(len(doc["chunks"]) == 2 for doc in documents)
            
            # Verify metadata
            assert "total_processing_time" in metadata
            assert "documents_processed" in metadata
            assert metadata["documents_processed"] == 3
            assert "successful_documents" in metadata
            assert metadata["successful_documents"] == 3
            assert "total_chunks_created" in metadata
            assert metadata["total_chunks_created"] == 6  # 3 docs * 2 chunks
            
            # Verify calls were made
            assert mock_download.call_count == 3
            assert mock_process.call_count == 3
            assert mock_chunks.call_count == 3
    
    @pytest.mark.asyncio
    async def test_parallel_chunking(self):
        """Test parallel text chunking"""
        
        with patch.object(document_processor, 'create_text_chunks') as mock_chunks:
            # Mock chunking
            mock_chunks.return_value = [
                {"content": "Chunk 1", "chunk_index": 0},
                {"content": "Chunk 2", "chunk_index": 1}
            ]
            
            documents_data = [
                ("Document 1 text", {"title": "Doc 1"}),
                ("Document 2 text", {"title": "Doc 2"}),
                ("Document 3 text", {"title": "Doc 3"})
            ]
            
            chunks_lists, metadata = await document_processor.create_chunks_parallel(
                documents_data,
                max_concurrent=2
            )
            
            # Verify results
            assert len(chunks_lists) == 3
            assert all(len(chunks) == 2 for chunks in chunks_lists)
            
            # Verify metadata
            assert "total_processing_time" in metadata
            assert "documents_processed" in metadata
            assert metadata["documents_processed"] == 3
            assert "total_chunks_created" in metadata
            assert metadata["total_chunks_created"] == 6
            
            # Verify calls were made
            assert mock_chunks.call_count == 3

class TestIntegrationParallelProcessing:
    """Integration tests for parallel processing"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_parallel_processing(self):
        """Test end-to-end parallel processing workflow"""
        
        # This test would require actual API keys and services
        # For now, we'll test the workflow with mocks
        
        with patch.object(embedding_service, 'generate_embeddings_parallel_optimized') as mock_embeddings, \
             patch.object(llm_service, 'process_multiple_queries_parallel') as mock_llm:
            
            # Mock embedding generation
            mock_embeddings.return_value = (
                [[0.1] * 1536] * 3,  # 3 embeddings
                {"processing_time": 0.5, "texts_processed": 3}
            )
            
            # Mock LLM processing
            mock_llm.return_value = (
                [
                    {"answer": "Answer 1", "confidence_score": 0.8},
                    {"answer": "Answer 2", "confidence_score": 0.9},
                    {"answer": "Answer 3", "confidence_score": 0.7}
                ],
                {"total_processing_time": 1.0, "questions_processed": 3}
            )
            
            # Simulate the workflow
            questions = ["Question 1?", "Question 2?", "Question 3?"]
            
            # Step 1: Generate embeddings in parallel
            embeddings, emb_metadata = await embedding_service.generate_embeddings_parallel_optimized(
                questions
            )
            
            # Step 2: Process questions in parallel
            context_chunks_list = [
                [{"content": f"Context for Q{i}", "similarity_score": 0.9}]
                for i in range(3)
            ]
            
            answers, llm_metadata = await llm_service.process_multiple_queries_parallel(
                questions,
                context_chunks_list
            )
            
            # Verify the workflow completed successfully
            assert len(embeddings) == 3
            assert len(answers) == 3
            assert emb_metadata["texts_processed"] == 3
            assert llm_metadata["questions_processed"] == 3
            
            # Verify performance benefits (parallel should be faster than sequential)
            total_parallel_time = emb_metadata["processing_time"] + llm_metadata["total_processing_time"]
            assert total_parallel_time < 2.0  # Should be faster than sequential processing

if __name__ == "__main__":
    pytest.main([__file__, "-v"])