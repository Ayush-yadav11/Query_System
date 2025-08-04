"""
Load testing for concurrent request handling
"""

import pytest
import asyncio
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any, Tuple
import json

from app.services.document_processor import DocumentProcessor
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vector_database import VectorDatabaseService
from app.core.token_monitor import TokenUsage


class LoadTestMetrics:
    """Class to track load testing metrics"""
    
    def __init__(self):
        self.request_times = []
        self.error_count = 0
        self.success_count = 0
        self.start_time = None
        self.end_time = None
    
    def record_request(self, duration: float, success: bool):
        """Record a request result"""
        self.request_times.append(duration)
        if success:
            self.success_count += 1
        else:
            self.error_count += 1
    
    def start_test(self):
        """Start the load test timer"""
        self.start_time = time.time()
    
    def end_test(self):
        """End the load test timer"""
        self.end_time = time.time()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        if not self.request_times:
            return {}
        
        total_requests = len(self.request_times)
        total_time = self.end_time - self.start_time if self.end_time and self.start_time else 0
        
        return {
            'total_requests': total_requests,
            'successful_requests': self.success_count,
            'failed_requests': self.error_count,
            'success_rate': self.success_count / total_requests if total_requests > 0 else 0,
            'total_test_time': total_time,
            'requests_per_second': total_requests / total_time if total_time > 0 else 0,
            'response_times': {
                'min': min(self.request_times),
                'max': max(self.request_times),
                'mean': statistics.mean(self.request_times),
                'median': statistics.median(self.request_times),
                'p95': self._percentile(self.request_times, 95),
                'p99': self._percentile(self.request_times, 99)
            }
        }
    
    def _percentile(self, data: List[float], percentile: int) -> float:
        """Calculate percentile"""
        sorted_data = sorted(data)
        index = int((percentile / 100) * len(sorted_data))
        return sorted_data[min(index, len(sorted_data) - 1)]


class TestConcurrentDocumentProcessing:
    """Test concurrent document processing load"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
        self.metrics = LoadTestMetrics()
    
    @pytest.mark.asyncio
    async def test_concurrent_pdf_processing(self):
        """Test concurrent PDF processing under load"""
        
        # Test parameters
        num_concurrent_requests = 10
        requests_per_worker = 5
        
        # Mock document content
        test_documents = [
            {
                'content': f"""# TEST DOCUMENT {i}
                
## Section 1: Introduction
This is test document {i} for load testing concurrent PDF processing.

## Section 2: Content
Document {i} contains various sections and information for testing purposes.
The content is designed to simulate real-world document processing scenarios.

## Section 3: Conclusion
This concludes test document {i} with sufficient content for chunking and processing.""",
                'filename': f'test_doc_{i}.pdf'
            }
            for i in range(num_concurrent_requests)
        ]
        
        async def process_document_batch(doc_batch: List[Dict], worker_id: int) -> List[Dict]:
            """Process a batch of documents"""
            results = []
            
            for doc in doc_batch:
                start_time = time.time()
                success = True
                
                try:
                    # Mock PDF extraction
                    with patch.object(self.processor, 'extract_text_from_pdf') as mock_extract:
                        mock_extract.return_value = (
                            doc['content'],
                            {
                                'document_type': 'pdf',
                                'title': f'Test Document {worker_id}',
                                'pages': 1,
                                'extraction_method': 'PyPDF2'
                            }
                        )
                        
                        # Process document
                        text, metadata = self.processor.process_document(
                            b"fake pdf content", doc['filename']
                        )
                        chunks = self.processor.create_text_chunks(text, metadata)
                        
                        result = {
                            'worker_id': worker_id,
                            'filename': doc['filename'],
                            'chunks_created': len(chunks),
                            'text_length': len(text),
                            'processing_time': time.time() - start_time
                        }
                        
                except Exception as e:
                    success = False
                    result = {
                        'worker_id': worker_id,
                        'filename': doc['filename'],
                        'error': str(e),
                        'processing_time': time.time() - start_time
                    }
                
                duration = time.time() - start_time
                self.metrics.record_request(duration, success)
                results.append(result)
            
            return results
        
        # Create document batches for each worker
        doc_batches = [
            test_documents[i:i+requests_per_worker] 
            for i in range(0, len(test_documents), requests_per_worker)
        ]
        
        # Start load test
        self.metrics.start_test()
        
        # Run concurrent processing
        tasks = [
            process_document_batch(batch, i) 
            for i, batch in enumerate(doc_batches)
        ]
        
        results = await asyncio.gather(*tasks)
        
        # End load test
        self.metrics.end_test()
        
        # Flatten results
        all_results = [result for batch_results in results for result in batch_results]
        
        # Get statistics
        stats = self.metrics.get_statistics()
        
        # Assertions
        assert stats['success_rate'] >= 0.95, f"Success rate should be >= 95%, got {stats['success_rate']:.2%}"
        assert stats['response_times']['p95'] < 5.0, f"95th percentile response time should be < 5s, got {stats['response_times']['p95']:.2f}s"
        assert stats['requests_per_second'] >= 2.0, f"Should handle >= 2 requests/second, got {stats['requests_per_second']:.2f}"
        
        # Print results
        print(f"\n📊 CONCURRENT DOCUMENT PROCESSING RESULTS")
        print(f"Total Requests: {stats['total_requests']}")
        print(f"Success Rate: {stats['success_rate']:.2%}")
        print(f"Requests/Second: {stats['requests_per_second']:.2f}")
        print(f"Response Times - Mean: {stats['response_times']['mean']:.2f}s, P95: {stats['response_times']['p95']:.2f}s")
        
        return stats


class TestConcurrentEmbeddingGeneration:
    """Test concurrent embedding generation load"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = EmbeddingService()
        self.metrics = LoadTestMetrics()
    
    @pytest.mark.asyncio
    async def test_concurrent_embedding_requests(self):
        """Test concurrent embedding generation under load"""
        
        # Test parameters
        num_concurrent_workers = 8
        chunks_per_request = 10
        requests_per_worker = 3
        
        async def generate_embeddings_batch(chunks: List[Dict], worker_id: int) -> Dict:
            """Generate embeddings for a batch of chunks"""
            start_time = time.time()
            success = True
            
            try:
                # Mock embedding generation
                with patch.object(self.service, 'generate_embeddings_batch') as mock_batch:
                    # Simulate processing time based on batch size
                    await asyncio.sleep(len(chunks) * 0.01)  # 10ms per chunk
                    
                    mock_batch.return_value = (
                        [[0.1] * 1536 for _ in chunks],
                        [TokenUsage(50, 0, 50, 0.01) for _ in chunks]
                    )
                    
                    chunks_with_embeddings, usage_stats = await self.service.generate_embeddings_for_chunks(chunks)
                    
                    result = {
                        'worker_id': worker_id,
                        'chunks_processed': len(chunks_with_embeddings),
                        'total_tokens': sum(usage.total_tokens for usage in usage_stats),
                        'processing_time': time.time() - start_time
                    }
                    
            except Exception as e:
                success = False
                result = {
                    'worker_id': worker_id,
                    'error': str(e),
                    'processing_time': time.time() - start_time
                }
            
            duration = time.time() - start_time
            self.metrics.record_request(duration, success)
            
            return result
        
        async def worker_function(worker_id: int) -> List[Dict]:
            """Worker function to process multiple requests"""
            results = []
            
            for request_id in range(requests_per_worker):
                # Create test chunks
                chunks = [
                    {
                        'content': f'Test chunk {i} for worker {worker_id} request {request_id}',
                        'metadata': {'document_id': f'doc_{worker_id}_{request_id}'}
                    }
                    for i in range(chunks_per_request)
                ]
                
                result = await generate_embeddings_batch(chunks, worker_id)
                results.append(result)
            
            return results
        
        # Start load test
        self.metrics.start_test()
        
        # Run concurrent workers
        tasks = [worker_function(i) for i in range(num_concurrent_workers)]
        results = await asyncio.gather(*tasks)
        
        # End load test
        self.metrics.end_test()
        
        # Flatten results
        all_results = [result for worker_results in results for result in worker_results]
        
        # Get statistics
        stats = self.metrics.get_statistics()
        
        # Calculate additional metrics
        total_chunks = sum(r.get('chunks_processed', 0) for r in all_results if 'chunks_processed' in r)
        total_tokens = sum(r.get('total_tokens', 0) for r in all_results if 'total_tokens' in r)
        
        # Assertions
        assert stats['success_rate'] >= 0.95, f"Success rate should be >= 95%, got {stats['success_rate']:.2%}"
        assert stats['response_times']['p95'] < 3.0, f"95th percentile response time should be < 3s, got {stats['response_times']['p95']:.2f}s"
        assert total_chunks > 0, "Should have processed some chunks"
        
        # Print results
        print(f"\n🔢 CONCURRENT EMBEDDING GENERATION RESULTS")
        print(f"Total Requests: {stats['total_requests']}")
        print(f"Success Rate: {stats['success_rate']:.2%}")
        print(f"Requests/Second: {stats['requests_per_second']:.2f}")
        print(f"Total Chunks Processed: {total_chunks}")
        print(f"Total Tokens Used: {total_tokens}")
        print(f"Response Times - Mean: {stats['response_times']['mean']:.2f}s, P95: {stats['response_times']['p95']:.2f}s")
        
        return stats


class TestConcurrentLLMQueries:
    """Test concurrent LLM query processing load"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = LLMService()
        self.metrics = LoadTestMetrics()
    
    @pytest.mark.asyncio
    async def test_concurrent_llm_queries(self):
        """Test concurrent LLM query processing under load"""
        
        # Test parameters
        num_concurrent_queries = 15
        
        # Test questions
        test_questions = [
            "What is the coverage limit for property damage?",
            "How do I file a claim under this policy?",
            "What are the exclusions in this insurance policy?",
            "What is the deductible amount for collision coverage?",
            "How long is the policy term and when does it expire?",
            "What additional coverages are available?",
            "Are there any discounts available for this policy?",
            "What documentation is required for claims?",
            "How are premiums calculated for this coverage?",
            "What is the process for policy cancellation?",
            "Are there any geographic restrictions on coverage?",
            "What is covered under comprehensive coverage?",
            "How does the claims process work?",
            "What are the payment options for premiums?",
            "Is there a grace period for late payments?"
        ]
        
        # Context chunks for testing
        context_chunks = [
            {
                'content': 'Property damage coverage provides up to $500,000 in protection for covered perils.',
                'similarity_score': 0.9,
                'metadata': {'source': 'policy.pdf', 'section': 'Coverage'}
            },
            {
                'content': 'To file a claim, contact our claims department at 1-800-CLAIMS within 30 days.',
                'similarity_score': 0.85,
                'metadata': {'source': 'policy.pdf', 'section': 'Claims'}
            },
            {
                'content': 'The standard deductible for most claims is $1,000, with a separate hurricane deductible of $5,000.',
                'similarity_score': 0.8,
                'metadata': {'source': 'policy.pdf', 'section': 'Deductibles'}
            }
        ]
        
        async def process_query(question: str, query_id: int) -> Dict:
            """Process a single query"""
            start_time = time.time()
            success = True
            
            try:
                # Mock LLM response
                with patch('openai.ChatCompletion.acreate') as mock_openai, \
                     patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                     patch('app.services.llm_service.cache_service') as mock_cache:
                    
                    # Simulate processing time
                    await asyncio.sleep(0.2 + (query_id % 3) * 0.1)  # Variable processing time
                    
                    mock_token_monitor.estimate_tokens.return_value = 200
                    mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                    mock_token_monitor.record_usage.return_value = None
                    
                    mock_cache.get_llm_response.return_value = None
                    mock_cache.cache_llm_response.return_value = None
                    mock_cache.generate_context_hash.return_value = f"hash_{query_id}"
                    
                    mock_response = Mock()
                    mock_response.choices = [Mock()]
                    mock_response.choices[0].message.content = f"""ANSWER: This is the answer to query {query_id}: {question}
CONFIDENCE: High
REASONING: Based on policy document analysis and relevant context."""
                    mock_response.usage.prompt_tokens = 200
                    mock_response.usage.completion_tokens = 100
                    mock_response.usage.total_tokens = 300
                    mock_openai.return_value = mock_response
                    
                    result_data = await self.service.process_query(question, context_chunks)
                    
                    result = {
                        'query_id': query_id,
                        'question': question,
                        'answer_length': len(result_data['answer']),
                        'confidence_score': result_data['confidence_score'],
                        'processing_time': time.time() - start_time,
                        'tokens_used': 300
                    }
                    
            except Exception as e:
                success = False
                result = {
                    'query_id': query_id,
                    'question': question,
                    'error': str(e),
                    'processing_time': time.time() - start_time
                }
            
            duration = time.time() - start_time
            self.metrics.record_request(duration, success)
            
            return result
        
        # Start load test
        self.metrics.start_test()
        
        # Run concurrent queries
        tasks = [
            process_query(test_questions[i % len(test_questions)], i)
            for i in range(num_concurrent_queries)
        ]
        
        results = await asyncio.gather(*tasks)
        
        # End load test
        self.metrics.end_test()
        
        # Get statistics
        stats = self.metrics.get_statistics()
        
        # Calculate additional metrics
        successful_results = [r for r in results if 'answer_length' in r]
        total_tokens = sum(r.get('tokens_used', 0) for r in successful_results)
        avg_confidence = statistics.mean([r['confidence_score'] for r in successful_results]) if successful_results else 0
        
        # Assertions
        assert stats['success_rate'] >= 0.90, f"Success rate should be >= 90%, got {stats['success_rate']:.2%}"
        assert stats['response_times']['p95'] < 2.0, f"95th percentile response time should be < 2s, got {stats['response_times']['p95']:.2f}s"
        assert avg_confidence >= 0.7, f"Average confidence should be >= 0.7, got {avg_confidence:.2f}"
        
        # Print results
        print(f"\n🤖 CONCURRENT LLM QUERY RESULTS")
        print(f"Total Queries: {stats['total_requests']}")
        print(f"Success Rate: {stats['success_rate']:.2%}")
        print(f"Queries/Second: {stats['requests_per_second']:.2f}")
        print(f"Total Tokens Used: {total_tokens}")
        print(f"Average Confidence: {avg_confidence:.2f}")
        print(f"Response Times - Mean: {stats['response_times']['mean']:.2f}s, P95: {stats['response_times']['p95']:.2f}s")
        
        return stats


class TestConcurrentVectorOperations:
    """Test concurrent vector database operations load"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = VectorDatabaseService()
        self.metrics = LoadTestMetrics()
    
    @pytest.mark.asyncio
    async def test_concurrent_vector_searches(self):
        """Test concurrent vector search operations under load"""
        
        # Test parameters
        num_concurrent_searches = 20
        search_variations = [
            {'top_k': 5, 'query_type': 'standard'},
            {'top_k': 10, 'query_type': 'detailed'},
            {'top_k': 3, 'query_type': 'quick'},
            {'top_k': 15, 'query_type': 'comprehensive'}
        ]
        
        async def perform_search(search_params: Dict, search_id: int) -> Dict:
            """Perform a single vector search"""
            start_time = time.time()
            success = True
            
            try:
                # Mock search operation
                with patch.object(self.service, 'search_similar_chunks') as mock_search:
                    # Simulate search time based on top_k
                    await asyncio.sleep(0.01 + (search_params['top_k'] * 0.002))
                    
                    mock_search.return_value = [
                        {
                            'chunk_id': f'result_{search_id}_{i}',
                            'content': f'Search result {i} for query {search_id}',
                            'similarity_score': 0.95 - (i * 0.05),
                            'metadata': {'source': f'doc_{i}.pdf'}
                        }
                        for i in range(search_params['top_k'])
                    ]
                    
                    query_embedding = [0.1 + (search_id * 0.001)] * 1536
                    search_results = self.service.search_similar_chunks(
                        query_embedding, 
                        top_k=search_params['top_k']
                    )
                    
                    result = {
                        'search_id': search_id,
                        'query_type': search_params['query_type'],
                        'top_k': search_params['top_k'],
                        'results_returned': len(search_results),
                        'avg_similarity': statistics.mean([r['similarity_score'] for r in search_results]),
                        'processing_time': time.time() - start_time
                    }
                    
            except Exception as e:
                success = False
                result = {
                    'search_id': search_id,
                    'query_type': search_params['query_type'],
                    'error': str(e),
                    'processing_time': time.time() - start_time
                }
            
            duration = time.time() - start_time
            self.metrics.record_request(duration, success)
            
            return result
        
        # Start load test
        self.metrics.start_test()
        
        # Run concurrent searches
        tasks = [
            perform_search(
                search_variations[i % len(search_variations)], 
                i
            )
            for i in range(num_concurrent_searches)
        ]
        
        results = await asyncio.gather(*tasks)
        
        # End load test
        self.metrics.end_test()
        
        # Get statistics
        stats = self.metrics.get_statistics()
        
        # Calculate additional metrics
        successful_results = [r for r in results if 'results_returned' in r]
        total_results = sum(r['results_returned'] for r in successful_results)
        avg_similarity = statistics.mean([r['avg_similarity'] for r in successful_results]) if successful_results else 0
        
        # Assertions
        assert stats['success_rate'] >= 0.98, f"Success rate should be >= 98%, got {stats['success_rate']:.2%}"
        assert stats['response_times']['p95'] < 0.5, f"95th percentile response time should be < 0.5s, got {stats['response_times']['p95']:.2f}s"
        assert stats['requests_per_second'] >= 20.0, f"Should handle >= 20 searches/second, got {stats['requests_per_second']:.2f}"
        
        # Print results
        print(f"\n🔍 CONCURRENT VECTOR SEARCH RESULTS")
        print(f"Total Searches: {stats['total_requests']}")
        print(f"Success Rate: {stats['success_rate']:.2%}")
        print(f"Searches/Second: {stats['requests_per_second']:.2f}")
        print(f"Total Results Returned: {total_results}")
        print(f"Average Similarity Score: {avg_similarity:.3f}")
        print(f"Response Times - Mean: {stats['response_times']['mean']:.3f}s, P95: {stats['response_times']['p95']:.3f}s")
        
        return stats


class TestSystemLoadCapacity:
    """Test overall system load capacity"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
        self.metrics = LoadTestMetrics()
    
    @pytest.mark.asyncio
    async def test_mixed_workload_capacity(self):
        """Test system capacity with mixed workload"""
        
        # Test parameters
        num_document_processing = 5
        num_embedding_requests = 8
        num_llm_queries = 12
        num_vector_searches = 15
        
        async def document_processing_workload():
            """Document processing workload"""
            results = []
            for i in range(num_document_processing):
                start_time = time.time()
                try:
                    with patch.object(self.doc_processor, 'extract_text_from_pdf') as mock_extract:
                        mock_extract.return_value = (
                            f"Test document {i} content for load testing",
                            {'document_type': 'pdf', 'pages': 1}
                        )
                        
                        text, metadata = self.doc_processor.process_document(b"fake pdf", f"doc_{i}.pdf")
                        chunks = self.doc_processor.create_text_chunks(text, metadata)
                        
                        results.append({
                            'type': 'document_processing',
                            'doc_id': i,
                            'chunks_created': len(chunks),
                            'duration': time.time() - start_time
                        })
                        
                except Exception as e:
                    results.append({
                        'type': 'document_processing',
                        'doc_id': i,
                        'error': str(e),
                        'duration': time.time() - start_time
                    })
                
                # Small delay between requests
                await asyncio.sleep(0.1)
            
            return results
        
        async def embedding_workload():
            """Embedding generation workload"""
            results = []
            for i in range(num_embedding_requests):
                start_time = time.time()
                try:
                    chunks = [
                        {'content': f'Embedding test chunk {j} for request {i}', 'metadata': {'doc_id': f'emb_{i}'}}
                        for j in range(5)
                    ]
                    
                    with patch.object(self.embedding_service, 'generate_embeddings_batch') as mock_batch:
                        mock_batch.return_value = (
                            [[0.1] * 1536 for _ in chunks],
                            [TokenUsage(50, 0, 50, 0.01) for _ in chunks]
                        )
                        
                        chunks_with_embeddings, usage = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                        
                        results.append({
                            'type': 'embedding_generation',
                            'request_id': i,
                            'embeddings_created': len(chunks_with_embeddings),
                            'duration': time.time() - start_time
                        })
                        
                except Exception as e:
                    results.append({
                        'type': 'embedding_generation',
                        'request_id': i,
                        'error': str(e),
                        'duration': time.time() - start_time
                    })
                
                await asyncio.sleep(0.05)
            
            return results
        
        async def llm_workload():
            """LLM query workload"""
            results = []
            questions = [
                "What is covered under this policy?",
                "How do I file a claim?",
                "What are the exclusions?",
                "What is the deductible amount?"
            ]
            
            for i in range(num_llm_queries):
                start_time = time.time()
                try:
                    question = questions[i % len(questions)]
                    context_chunks = [
                        {
                            'content': f'Context for query {i}',
                            'similarity_score': 0.9,
                            'metadata': {'source': 'policy.pdf'}
                        }
                    ]
                    
                    with patch('openai.ChatCompletion.acreate') as mock_openai, \
                         patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                         patch('app.services.llm_service.cache_service') as mock_cache:
                        
                        mock_token_monitor.estimate_tokens.return_value = 150
                        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                        mock_token_monitor.record_usage.return_value = None
                        
                        mock_cache.get_llm_response.return_value = None
                        mock_cache.cache_llm_response.return_value = None
                        mock_cache.generate_context_hash.return_value = f"hash_{i}"
                        
                        mock_response = Mock()
                        mock_response.choices = [Mock()]
                        mock_response.choices[0].message.content = f"ANSWER: Answer to query {i}"
                        mock_response.usage.prompt_tokens = 150
                        mock_response.usage.completion_tokens = 75
                        mock_response.usage.total_tokens = 225
                        mock_openai.return_value = mock_response
                        
                        result_data = await self.llm_service.process_query(question, context_chunks)
                        
                        results.append({
                            'type': 'llm_query',
                            'query_id': i,
                            'question': question,
                            'confidence': result_data['confidence_score'],
                            'duration': time.time() - start_time
                        })
                        
                except Exception as e:
                    results.append({
                        'type': 'llm_query',
                        'query_id': i,
                        'error': str(e),
                        'duration': time.time() - start_time
                    })
                
                await asyncio.sleep(0.03)
            
            return results
        
        async def vector_search_workload():
            """Vector search workload"""
            results = []
            for i in range(num_vector_searches):
                start_time = time.time()
                try:
                    with patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                        mock_search.return_value = [
                            {
                                'chunk_id': f'search_result_{i}_{j}',
                                'content': f'Result {j} for search {i}',
                                'similarity_score': 0.9 - (j * 0.1),
                                'metadata': {'source': f'doc_{j}.pdf'}
                            }
                            for j in range(5)
                        ]
                        
                        query_embedding = [0.1 + (i * 0.001)] * 1536
                        search_results = self.vector_service.search_similar_chunks(query_embedding, top_k=5)
                        
                        results.append({
                            'type': 'vector_search',
                            'search_id': i,
                            'results_found': len(search_results),
                            'duration': time.time() - start_time
                        })
                        
                except Exception as e:
                    results.append({
                        'type': 'vector_search',
                        'search_id': i,
                        'error': str(e),
                        'duration': time.time() - start_time
                    })
                
                await asyncio.sleep(0.02)
            
            return results
        
        # Start load test
        self.metrics.start_test()
        
        # Run all workloads concurrently
        workload_tasks = [
            document_processing_workload(),
            embedding_workload(),
            llm_workload(),
            vector_search_workload()
        ]
        
        workload_results = await asyncio.gather(*workload_tasks)
        
        # End load test
        self.metrics.end_test()
        
        # Flatten and analyze results
        all_results = [result for workload in workload_results for result in workload]
        
        # Calculate metrics by workload type
        workload_stats = {}
        for workload_type in ['document_processing', 'embedding_generation', 'llm_query', 'vector_search']:
            workload_results_filtered = [r for r in all_results if r['type'] == workload_type]
            if workload_results_filtered:
                durations = [r['duration'] for r in workload_results_filtered]
                errors = [r for r in workload_results_filtered if 'error' in r]
                
                workload_stats[workload_type] = {
                    'total_requests': len(workload_results_filtered),
                    'successful_requests': len(workload_results_filtered) - len(errors),
                    'error_count': len(errors),
                    'success_rate': (len(workload_results_filtered) - len(errors)) / len(workload_results_filtered),
                    'avg_duration': statistics.mean(durations),
                    'max_duration': max(durations),
                    'min_duration': min(durations)
                }
        
        # Overall system metrics
        total_requests = len(all_results)
        total_errors = len([r for r in all_results if 'error' in r])
        overall_success_rate = (total_requests - total_errors) / total_requests if total_requests > 0 else 0
        test_duration = self.metrics.end_time - self.metrics.start_time
        overall_throughput = total_requests / test_duration if test_duration > 0 else 0
        
        # Assertions
        assert overall_success_rate >= 0.90, f"Overall success rate should be >= 90%, got {overall_success_rate:.2%}"
        assert overall_throughput >= 5.0, f"Overall throughput should be >= 5 requests/second, got {overall_throughput:.2f}"
        
        # Print comprehensive results
        print(f"\n🏋️ MIXED WORKLOAD CAPACITY TEST RESULTS")
        print(f"=" * 60)
        print(f"Overall Success Rate: {overall_success_rate:.2%}")
        print(f"Overall Throughput: {overall_throughput:.2f} requests/second")
        print(f"Total Test Duration: {test_duration:.2f}s")
        print(f"Total Requests: {total_requests}")
        print(f"Total Errors: {total_errors}")
        print(f"\nWorkload Breakdown:")
        
        for workload_type, stats in workload_stats.items():
            print(f"  {workload_type.replace('_', ' ').title()}:")
            print(f"    Requests: {stats['total_requests']}")
            print(f"    Success Rate: {stats['success_rate']:.2%}")
            print(f"    Avg Duration: {stats['avg_duration']:.3f}s")
            print(f"    Max Duration: {stats['max_duration']:.3f}s")
        
        return {
            'overall_success_rate': overall_success_rate,
            'overall_throughput': overall_throughput,
            'test_duration': test_duration,
            'workload_stats': workload_stats
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])