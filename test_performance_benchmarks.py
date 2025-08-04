"""
Performance benchmarking tests for the HackRX endpoint system
"""

import pytest
import asyncio
import time
import statistics
import psutil
import os
from unittest.mock import Mock, patch
from typing import List, Dict, Any, Tuple
import json

from app.services.document_processor import DocumentProcessor
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vector_database import VectorDatabaseService
from app.core.token_monitor import TokenUsage


class PerformanceMetrics:
    """Class to track and analyze performance metrics"""
    
    def __init__(self):
        self.metrics = {}
        self.process = psutil.Process(os.getpid())
    
    def start_measurement(self, operation: str):
        """Start measuring an operation"""
        self.metrics[operation] = {
            'start_time': time.time(),
            'start_memory': self.process.memory_info().rss / 1024 / 1024,  # MB
            'start_cpu': self.process.cpu_percent()
        }
    
    def end_measurement(self, operation: str) -> Dict[str, float]:
        """End measuring an operation and return metrics"""
        if operation not in self.metrics:
            raise ValueError(f"Operation {operation} not started")
        
        end_time = time.time()
        end_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        end_cpu = self.process.cpu_percent()
        
        metrics = self.metrics[operation]
        result = {
            'duration': end_time - metrics['start_time'],
            'memory_used': end_memory - metrics['start_memory'],
            'cpu_usage': end_cpu,
            'peak_memory': end_memory
        }
        
        self.metrics[operation].update(result)
        return result
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all measurements"""
        return {
            operation: {
                'duration': data.get('duration', 0),
                'memory_used': data.get('memory_used', 0),
                'cpu_usage': data.get('cpu_usage', 0),
                'peak_memory': data.get('peak_memory', 0)
            }
            for operation, data in self.metrics.items()
            if 'duration' in data
        }


class TestDocumentProcessingPerformance:
    """Performance tests for document processing"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
        self.metrics = PerformanceMetrics()
    
    def test_pdf_processing_performance(self):
        """Test PDF processing performance with various document sizes"""
        
        test_cases = [
            {
                'name': 'small_pdf',
                'content': "# Small Document\n\nThis is a small test document." * 10,
                'expected_max_time': 1.0
            },
            {
                'name': 'medium_pdf',
                'content': "# Medium Document\n\nThis is a medium test document with more content." * 100,
                'expected_max_time': 2.0
            },
            {
                'name': 'large_pdf',
                'content': "# Large Document\n\nThis is a large test document with substantial content." * 1000,
                'expected_max_time': 5.0
            }
        ]
        
        results = {}
        
        for test_case in test_cases:
            # Mock PDF extraction
            with patch.object(self.processor, 'extract_text_from_pdf') as mock_extract:
                mock_extract.return_value = (
                    test_case['content'],
                    {'document_type': 'pdf', 'pages': len(test_case['content']) // 1000 + 1}
                )
                
                # Measure processing time
                self.metrics.start_measurement(test_case['name'])
                
                pdf_content = b"fake pdf content"
                text, metadata = self.processor.process_document(pdf_content, "test.pdf")
                chunks = self.processor.create_text_chunks(text, metadata)
                
                metrics = self.metrics.end_measurement(test_case['name'])
                
                # Verify performance
                assert metrics['duration'] < test_case['expected_max_time'], \
                    f"{test_case['name']} took {metrics['duration']:.2f}s, expected < {test_case['expected_max_time']}s"
                
                results[test_case['name']] = {
                    'duration': metrics['duration'],
                    'chunks_created': len(chunks),
                    'memory_used': metrics['memory_used'],
                    'throughput': len(chunks) / metrics['duration'] if metrics['duration'] > 0 else 0
                }
                
                print(f"📄 {test_case['name']}: {metrics['duration']:.2f}s, {len(chunks)} chunks, "
                      f"{metrics['memory_used']:.1f}MB memory")
        
        return results
    
    def test_chunking_performance_scaling(self):
        """Test how chunking performance scales with document size"""
        
        base_content = "This is a test sentence for chunking performance analysis. " * 20
        
        scaling_tests = [
            {'multiplier': 1, 'name': '1x'},
            {'multiplier': 5, 'name': '5x'},
            {'multiplier': 10, 'name': '10x'},
            {'multiplier': 20, 'name': '20x'},
            {'multiplier': 50, 'name': '50x'}
        ]
        
        results = []
        
        for test in scaling_tests:
            content = base_content * test['multiplier']
            metadata = {'document_type': 'pdf', 'extraction_method': 'PyPDF2'}
            
            self.metrics.start_measurement(f"chunking_{test['name']}")
            
            chunks = self.processor.create_text_chunks(content, metadata)
            
            metrics = self.metrics.end_measurement(f"chunking_{test['name']}")
            
            result = {
                'multiplier': test['multiplier'],
                'content_size': len(content),
                'chunks_created': len(chunks),
                'duration': metrics['duration'],
                'memory_used': metrics['memory_used'],
                'throughput': len(content) / metrics['duration'] if metrics['duration'] > 0 else 0
            }
            
            results.append(result)
            
            print(f"📊 {test['name']} scaling: {len(content):,} chars → {len(chunks)} chunks "
                  f"in {metrics['duration']:.3f}s ({result['throughput']:,.0f} chars/s)")
        
        # Verify scaling is reasonable (not exponential)
        if len(results) >= 2:
            # Check that 10x content doesn't take more than 15x time
            base_time = results[0]['duration']
            large_time = results[-1]['duration']
            scaling_factor = results[-1]['multiplier']
            
            if base_time > 0:
                time_scaling = large_time / base_time
                assert time_scaling < scaling_factor * 1.5, \
                    f"Chunking scaling is poor: {scaling_factor}x content took {time_scaling:.1f}x time"
        
        return results


class TestEmbeddingServicePerformance:
    """Performance tests for embedding service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = EmbeddingService()
        self.metrics = PerformanceMetrics()
    
    @pytest.mark.asyncio
    async def test_embedding_generation_performance(self):
        """Test embedding generation performance with different batch sizes"""
        
        # Create test chunks
        base_chunk = {
            'content': 'This is a test chunk for embedding generation performance testing.',
            'metadata': {'document_id': 'perf_test'}
        }
        
        batch_sizes = [1, 5, 10, 25, 50, 100]
        results = []
        
        for batch_size in batch_sizes:
            chunks = [
                dict(base_chunk, content=f"{base_chunk['content']} Chunk {i}")
                for i in range(batch_size)
            ]
            
            # Mock embedding generation
            with patch.object(self.service, 'generate_embeddings_batch') as mock_batch:
                mock_batch.return_value = (
                    [[0.1] * 1536 for _ in chunks],
                    [TokenUsage(50, 0, 50, 0.01) for _ in chunks]
                )
                
                self.metrics.start_measurement(f"embedding_batch_{batch_size}")
                
                chunks_with_embeddings, usage_stats = await self.service.generate_embeddings_for_chunks(chunks)
                
                metrics = self.metrics.end_measurement(f"embedding_batch_{batch_size}")
                
                result = {
                    'batch_size': batch_size,
                    'duration': metrics['duration'],
                    'memory_used': metrics['memory_used'],
                    'throughput': batch_size / metrics['duration'] if metrics['duration'] > 0 else 0,
                    'embeddings_per_second': batch_size / metrics['duration'] if metrics['duration'] > 0 else 0
                }
                
                results.append(result)
                
                print(f"🔢 Batch {batch_size}: {metrics['duration']:.3f}s, "
                      f"{result['embeddings_per_second']:.1f} embeddings/s, "
                      f"{metrics['memory_used']:.1f}MB memory")
        
        # Verify that larger batches are more efficient
        if len(results) >= 2:
            small_batch_throughput = results[0]['throughput']
            large_batch_throughput = results[-1]['throughput']
            
            # Large batches should be at least as efficient as small batches
            assert large_batch_throughput >= small_batch_throughput * 0.8, \
                "Large batch processing should be more efficient"
        
        return results
    
    @pytest.mark.asyncio
    async def test_concurrent_embedding_performance(self):
        """Test performance of concurrent embedding generation"""
        
        # Create multiple concurrent requests
        chunk_sets = [
            [
                {
                    'content': f'Concurrent test content set {set_id} chunk {i}',
                    'metadata': {'document_id': f'doc_{set_id}'}
                }
                for i in range(10)
            ]
            for set_id in range(5)
        ]
        
        # Mock embedding generation
        with patch.object(self.service, 'generate_embeddings_batch') as mock_batch:
            async def mock_batch_side_effect(texts):
                # Simulate some processing time
                await asyncio.sleep(0.1)
                return (
                    [[0.1] * 1536 for _ in texts],
                    [TokenUsage(50, 0, 50, 0.01) for _ in texts]
                )
            
            mock_batch.side_effect = mock_batch_side_effect
            
            # Test sequential processing
            self.metrics.start_measurement('sequential_embedding')
            
            sequential_results = []
            for chunk_set in chunk_sets:
                result, usage = await self.service.generate_embeddings_for_chunks(chunk_set)
                sequential_results.append(result)
            
            sequential_metrics = self.metrics.end_measurement('sequential_embedding')
            
            # Test concurrent processing
            self.metrics.start_measurement('concurrent_embedding')
            
            tasks = [
                self.service.generate_embeddings_for_chunks(chunk_set)
                for chunk_set in chunk_sets
            ]
            
            concurrent_results = await asyncio.gather(*tasks)
            
            concurrent_metrics = self.metrics.end_measurement('concurrent_embedding')
            
            # Verify concurrent processing is faster
            speedup = sequential_metrics['duration'] / concurrent_metrics['duration']
            
            print(f"⚡ Sequential: {sequential_metrics['duration']:.2f}s")
            print(f"⚡ Concurrent: {concurrent_metrics['duration']:.2f}s")
            print(f"⚡ Speedup: {speedup:.1f}x")
            
            # Concurrent should be at least 2x faster for this workload
            assert speedup >= 2.0, f"Concurrent processing should be faster, got {speedup:.1f}x speedup"
            
            return {
                'sequential_time': sequential_metrics['duration'],
                'concurrent_time': concurrent_metrics['duration'],
                'speedup': speedup
            }


class TestLLMServicePerformance:
    """Performance tests for LLM service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = LLMService()
        self.metrics = PerformanceMetrics()
    
    @pytest.mark.asyncio
    async def test_query_processing_performance(self):
        """Test LLM query processing performance"""
        
        # Test with different context sizes
        context_sizes = [1, 3, 5, 10, 15]
        results = []
        
        for context_size in context_sizes:
            context_chunks = [
                {
                    'content': f'Context chunk {i} with relevant information for testing performance.',
                    'similarity_score': 0.9 - (i * 0.05),
                    'metadata': {'source': 'test_doc.pdf'}
                }
                for i in range(context_size)
            ]
            
            question = "What information is provided in the context?"
            
            # Mock LLM response
            with patch('openai.ChatCompletion.acreate') as mock_openai, \
                 patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                 patch('app.services.llm_service.cache_service') as mock_cache:
                
                mock_token_monitor.estimate_tokens.return_value = 100 + (context_size * 50)
                mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                mock_token_monitor.record_usage.return_value = None
                
                mock_cache.get_llm_response.return_value = None
                mock_cache.cache_llm_response.return_value = None
                mock_cache.generate_context_hash.return_value = f"context_hash_{context_size}"
                
                # Simulate processing time based on context size
                async def mock_openai_response(*args, **kwargs):
                    await asyncio.sleep(0.1 + (context_size * 0.02))  # Simulate API delay
                    mock_response = Mock()
                    mock_response.choices = [Mock()]
                    mock_response.choices[0].message.content = """ANSWER: Based on the provided context, the information includes relevant details for performance testing.
CONFIDENCE: High
REASONING: The context provides clear information about the testing scenario."""
                    mock_response.usage.prompt_tokens = 100 + (context_size * 50)
                    mock_response.usage.completion_tokens = 75
                    mock_response.usage.total_tokens = 175 + (context_size * 50)
                    return mock_response
                
                mock_openai.side_effect = mock_openai_response
                
                self.metrics.start_measurement(f"llm_query_context_{context_size}")
                
                result = await self.service.process_query(question, context_chunks)
                
                metrics = self.metrics.end_measurement(f"llm_query_context_{context_size}")
                
                perf_result = {
                    'context_size': context_size,
                    'duration': metrics['duration'],
                    'memory_used': metrics['memory_used'],
                    'tokens_estimated': 100 + (context_size * 50),
                    'confidence_score': result['confidence_score']
                }
                
                results.append(perf_result)
                
                print(f"🤖 Context {context_size}: {metrics['duration']:.2f}s, "
                      f"{perf_result['tokens_estimated']} tokens, "
                      f"confidence {result['confidence_score']:.2f}")
        
        # Verify performance scales reasonably with context size
        if len(results) >= 2:
            small_context = results[0]
            large_context = results[-1]
            
            time_ratio = large_context['duration'] / small_context['duration']
            context_ratio = large_context['context_size'] / small_context['context_size']
            
            # Time should scale sub-linearly with context size
            assert time_ratio < context_ratio * 1.5, \
                f"LLM processing time scaling is poor: {context_ratio}x context took {time_ratio:.1f}x time"
        
        return results
    
    @pytest.mark.asyncio
    async def test_cache_performance_impact(self):
        """Test performance impact of caching"""
        
        question = "What is the policy coverage?"
        context_chunks = [
            {
                'content': 'Policy coverage includes comprehensive protection for various scenarios.',
                'similarity_score': 0.9,
                'metadata': {'source': 'policy.pdf'}
            }
        ]
        
        # Test without cache (first call)
        with patch('openai.ChatCompletion.acreate') as mock_openai, \
             patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
             patch('app.services.llm_service.cache_service') as mock_cache:
            
            mock_token_monitor.estimate_tokens.return_value = 150
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.record_usage.return_value = None
            
            # First call - cache miss
            mock_cache.get_llm_response.return_value = None
            mock_cache.cache_llm_response.return_value = None
            mock_cache.generate_context_hash.return_value = "test_hash"
            
            async def mock_openai_response(*args, **kwargs):
                await asyncio.sleep(0.2)  # Simulate API delay
                mock_response = Mock()
                mock_response.choices = [Mock()]
                mock_response.choices[0].message.content = """ANSWER: The policy provides comprehensive coverage.
CONFIDENCE: High
REASONING: Based on policy documentation."""
                mock_response.usage.prompt_tokens = 150
                mock_response.usage.completion_tokens = 50
                mock_response.usage.total_tokens = 200
                return mock_response
            
            mock_openai.side_effect = mock_openai_response
            
            self.metrics.start_measurement('cache_miss')
            result_miss = await self.service.process_query(question, context_chunks)
            miss_metrics = self.metrics.end_measurement('cache_miss')
            
            # Second call - cache hit
            cached_response = {
                'answer': 'The policy provides comprehensive coverage.',
                'confidence_score': 0.9,
                'reasoning': 'Based on policy documentation.',
                'clause_references': [],
                'metadata': {'cached': True},
                'cache_hit': True
            }
            mock_cache.get_llm_response.return_value = cached_response
            
            self.metrics.start_measurement('cache_hit')
            result_hit = await self.service.process_query(question, context_chunks)
            hit_metrics = self.metrics.end_measurement('cache_hit')
            
            # Verify cache performance improvement
            speedup = miss_metrics['duration'] / hit_metrics['duration']
            
            print(f"💾 Cache miss: {miss_metrics['duration']:.3f}s")
            print(f"💾 Cache hit: {hit_metrics['duration']:.3f}s")
            print(f"💾 Cache speedup: {speedup:.1f}x")
            
            # Cache hit should be significantly faster
            assert speedup >= 5.0, f"Cache should provide significant speedup, got {speedup:.1f}x"
            assert result_hit['cache_hit'] is True
            
            return {
                'cache_miss_time': miss_metrics['duration'],
                'cache_hit_time': hit_metrics['duration'],
                'speedup': speedup
            }


class TestVectorDatabasePerformance:
    """Performance tests for vector database operations"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = VectorDatabaseService()
        self.metrics = PerformanceMetrics()
    
    def test_vector_storage_performance(self):
        """Test vector storage performance with different dataset sizes"""
        
        dataset_sizes = [100, 500, 1000, 2000, 5000]
        results = []
        
        for size in dataset_sizes:
            # Create test dataset
            chunks_with_embeddings = [
                {
                    'chunk_id': f'chunk_{i}',
                    'content': f'Test content for chunk {i} with performance testing data.',
                    'embedding': [0.1 + (i * 0.001)] * 1536,
                    'metadata': {'source': f'doc_{i % 100}.pdf'}
                }
                for i in range(size)
            ]
            
            # Mock storage operation
            with patch.object(self.service, 'store_embeddings') as mock_store:
                def mock_store_side_effect(chunks):
                    # Simulate storage time based on dataset size
                    time.sleep(len(chunks) * 0.0001)  # 0.1ms per chunk
                    return {'stored_count': len(chunks), 'method': 'faiss'}
                
                mock_store.side_effect = mock_store_side_effect
                
                self.metrics.start_measurement(f'storage_{size}')
                
                result = self.service.store_embeddings(chunks_with_embeddings)
                
                metrics = self.metrics.end_measurement(f'storage_{size}')
                
                perf_result = {
                    'dataset_size': size,
                    'duration': metrics['duration'],
                    'memory_used': metrics['memory_used'],
                    'throughput': size / metrics['duration'] if metrics['duration'] > 0 else 0,
                    'stored_count': result['stored_count']
                }
                
                results.append(perf_result)
                
                print(f"💾 Storage {size}: {metrics['duration']:.3f}s, "
                      f"{perf_result['throughput']:.0f} vectors/s, "
                      f"{metrics['memory_used']:.1f}MB memory")
        
        # Verify storage performance scales reasonably
        if len(results) >= 2:
            throughputs = [r['throughput'] for r in results]
            # Throughput should be relatively consistent (within 50% variation)
            avg_throughput = statistics.mean(throughputs)
            for throughput in throughputs:
                assert abs(throughput - avg_throughput) / avg_throughput < 0.5, \
                    "Storage throughput should be consistent across dataset sizes"
        
        return results
    
    def test_vector_search_performance(self):
        """Test vector search performance with different parameters"""
        
        # Test with different top_k values
        top_k_values = [1, 5, 10, 25, 50, 100]
        results = []
        
        # Mock dataset size
        dataset_size = 10000
        
        for top_k in top_k_values:
            query_embedding = [0.15] * 1536
            
            # Mock search operation
            with patch.object(self.service, 'search_similar_chunks') as mock_search:
                def mock_search_side_effect(embedding, top_k_param=5):
                    # Simulate search time based on top_k
                    time.sleep(0.001 + (top_k_param * 0.0001))  # Base time + per result time
                    return [
                        {
                            'chunk_id': f'result_{i}',
                            'content': f'Search result {i}',
                            'similarity_score': 0.9 - (i * 0.01),
                            'metadata': {'source': f'doc_{i}.pdf'}
                        }
                        for i in range(top_k_param)
                    ]
                
                mock_search.side_effect = mock_search_side_effect
                
                self.metrics.start_measurement(f'search_top_{top_k}')
                
                search_results = self.service.search_similar_chunks(query_embedding, top_k=top_k)
                
                metrics = self.metrics.end_measurement(f'search_top_{top_k}')
                
                perf_result = {
                    'top_k': top_k,
                    'duration': metrics['duration'],
                    'memory_used': metrics['memory_used'],
                    'results_returned': len(search_results),
                    'search_rate': top_k / metrics['duration'] if metrics['duration'] > 0 else 0
                }
                
                results.append(perf_result)
                
                print(f"🔍 Search top_{top_k}: {metrics['duration']:.4f}s, "
                      f"{len(search_results)} results, "
                      f"{perf_result['search_rate']:.0f} results/s")
        
        # Verify search performance
        for result in results:
            assert result['duration'] < 0.1, f"Search should be fast, took {result['duration']:.3f}s"
            assert result['results_returned'] == result['top_k'], "Should return requested number of results"
        
        return results


class TestSystemIntegrationPerformance:
    """End-to-end system performance tests"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
        self.metrics = PerformanceMetrics()
    
    @pytest.mark.asyncio
    async def test_end_to_end_performance_benchmark(self):
        """Comprehensive end-to-end performance benchmark"""
        
        # Test document
        test_document = """# COMPREHENSIVE INSURANCE POLICY

## COVERAGE OVERVIEW
This policy provides comprehensive coverage for various scenarios including property damage, liability, and personal injury protection.

## SECTION 1: PROPERTY COVERAGE
Property coverage includes protection for your home, personal belongings, and other structures on your property.

### 1.1 Dwelling Coverage
Your dwelling is covered up to $500,000 for damage from covered perils.

### 1.2 Personal Property Coverage
Personal property is covered up to $250,000 with replacement cost coverage.

## SECTION 2: LIABILITY COVERAGE
Liability coverage protects you against claims for bodily injury or property damage.

### 2.1 Personal Liability
Personal liability coverage provides up to $1,000,000 in protection.

### 2.2 Medical Payments
Medical payments coverage provides up to $5,000 per person for medical expenses.

## SECTION 3: ADDITIONAL COVERAGES
Additional coverages include loss of use, debris removal, and emergency repairs.

### 3.1 Loss of Use
If your home becomes uninhabitable, we'll pay additional living expenses up to $100,000.

### 3.2 Debris Removal
We'll pay up to $25,000 for debris removal after a covered loss.

## SECTION 4: DEDUCTIBLES AND LIMITS
Your policy includes various deductibles and coverage limits.

### 4.1 Standard Deductible
The standard deductible for most claims is $1,000.

### 4.2 Hurricane Deductible
For hurricane damage, a separate deductible of $5,000 applies.

## SECTION 5: EXCLUSIONS
Certain perils and situations are excluded from coverage.

### 5.1 Flood Damage
Flood damage is excluded and requires separate flood insurance.

### 5.2 Earthquake Damage
Earthquake damage is excluded unless specifically added to the policy."""
        
        questions = [
            "What is the dwelling coverage limit?",
            "How much personal liability coverage is provided?",
            "What is the standard deductible?",
            "What additional living expenses are covered?",
            "Is flood damage covered under this policy?"
        ]
        
        # Start comprehensive benchmark
        self.metrics.start_measurement('end_to_end_benchmark')
        
        # Step 1: Document Processing
        self.metrics.start_measurement('document_processing')
        
        with patch.object(self.doc_processor, 'extract_text_from_pdf') as mock_extract:
            mock_extract.return_value = (test_document, {
                'document_type': 'pdf',
                'title': 'Insurance Policy',
                'pages': 3,
                'extraction_method': 'PyPDF2'
            })
            
            text, metadata = self.doc_processor.process_document(b"fake pdf", "policy.pdf")
            chunks = self.doc_processor.create_text_chunks(text, metadata)
        
        doc_metrics = self.metrics.end_measurement('document_processing')
        
        # Step 2: Embedding Generation
        self.metrics.start_measurement('embedding_generation')
        
        with patch.object(self.embedding_service, 'generate_embeddings_batch') as mock_batch:
            mock_batch.return_value = (
                [[0.1] * 1536 for _ in chunks],
                [TokenUsage(50, 0, 50, 0.01) for _ in chunks]
            )
            
            chunks_with_embeddings, usage_stats = await self.embedding_service.generate_embeddings_for_chunks(chunks)
        
        embedding_metrics = self.metrics.end_measurement('embedding_generation')
        
        # Step 3: Vector Storage
        self.metrics.start_measurement('vector_storage')
        
        with patch.object(self.vector_service, 'store_embeddings') as mock_store:
            mock_store.return_value = {'stored_count': len(chunks_with_embeddings), 'method': 'faiss'}
            storage_result = self.vector_service.store_embeddings(chunks_with_embeddings)
        
        storage_metrics = self.metrics.end_measurement('vector_storage')
        
        # Step 4: Question Processing
        self.metrics.start_measurement('question_processing')
        
        question_results = []
        
        for i, question in enumerate(questions):
            # Mock search results
            with patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                mock_search.return_value = [
                    {
                        'chunk_id': f'chunk_{j}',
                        'content': chunks[j % len(chunks)]['content'],
                        'similarity_score': 0.9 - (j * 0.1),
                        'metadata': {'source': 'policy.pdf'}
                    }
                    for j in range(min(3, len(chunks)))
                ]
                
                # Mock LLM response
                with patch('openai.ChatCompletion.acreate') as mock_openai, \
                     patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                     patch('app.services.llm_service.cache_service') as mock_cache:
                    
                    mock_token_monitor.estimate_tokens.return_value = 200
                    mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                    mock_token_monitor.record_usage.return_value = None
                    
                    mock_cache.get_llm_response.return_value = None
                    mock_cache.cache_llm_response.return_value = None
                    mock_cache.generate_context_hash.return_value = f"hash_{i}"
                    
                    mock_response = Mock()
                    mock_response.choices = [Mock()]
                    mock_response.choices[0].message.content = f"""ANSWER: Answer to question {i+1} based on the policy document.
CONFIDENCE: High
REASONING: Based on policy analysis and document review."""
                    mock_response.usage.prompt_tokens = 200
                    mock_response.usage.completion_tokens = 100
                    mock_response.usage.total_tokens = 300
                    mock_openai.return_value = mock_response
                    
                    query_embedding = [0.12] * 1536
                    search_results = self.vector_service.search_similar_chunks(query_embedding, top_k=3)
                    llm_result = await self.llm_service.process_query(question, search_results)
                    
                    question_results.append({
                        'question': question,
                        'answer': llm_result['answer'],
                        'confidence': llm_result['confidence_score']
                    })
        
        question_metrics = self.metrics.end_measurement('question_processing')
        
        # End comprehensive benchmark
        total_metrics = self.metrics.end_measurement('end_to_end_benchmark')
        
        # Compile results
        benchmark_results = {
            'total_time': total_metrics['duration'],
            'total_memory': total_metrics['memory_used'],
            'document_processing': {
                'time': doc_metrics['duration'],
                'chunks_created': len(chunks),
                'memory': doc_metrics['memory_used']
            },
            'embedding_generation': {
                'time': embedding_metrics['duration'],
                'embeddings_created': len(chunks_with_embeddings),
                'memory': embedding_metrics['memory_used']
            },
            'vector_storage': {
                'time': storage_metrics['duration'],
                'vectors_stored': storage_result['stored_count'],
                'memory': storage_metrics['memory_used']
            },
            'question_processing': {
                'time': question_metrics['duration'],
                'questions_processed': len(questions),
                'memory': question_metrics['memory_used'],
                'avg_time_per_question': question_metrics['duration'] / len(questions)
            },
            'questions_and_answers': question_results
        }
        
        # Performance assertions
        assert total_metrics['duration'] < 30.0, f"End-to-end processing should complete within 30s, took {total_metrics['duration']:.2f}s"
        assert doc_metrics['duration'] < 5.0, f"Document processing should complete within 5s, took {doc_metrics['duration']:.2f}s"
        assert embedding_metrics['duration'] < 10.0, f"Embedding generation should complete within 10s, took {embedding_metrics['duration']:.2f}s"
        assert storage_metrics['duration'] < 2.0, f"Vector storage should complete within 2s, took {storage_metrics['duration']:.2f}s"
        assert question_metrics['duration'] < 15.0, f"Question processing should complete within 15s, took {question_metrics['duration']:.2f}s"
        
        # Print comprehensive results
        print("\n" + "="*60)
        print("🏆 END-TO-END PERFORMANCE BENCHMARK RESULTS")
        print("="*60)
        print(f"📊 Total Time: {total_metrics['duration']:.2f}s")
        print(f"💾 Total Memory: {total_metrics['memory_used']:.1f}MB")
        print(f"📄 Document Processing: {doc_metrics['duration']:.2f}s ({len(chunks)} chunks)")
        print(f"🔢 Embedding Generation: {embedding_metrics['duration']:.2f}s ({len(chunks_with_embeddings)} embeddings)")
        print(f"💾 Vector Storage: {storage_metrics['duration']:.2f}s ({storage_result['stored_count']} vectors)")
        print(f"❓ Question Processing: {question_metrics['duration']:.2f}s ({len(questions)} questions)")
        print(f"⚡ Avg Time per Question: {benchmark_results['question_processing']['avg_time_per_question']:.2f}s")
        print("="*60)
        
        return benchmark_results


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])