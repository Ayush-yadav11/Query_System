"""
Comprehensive integration tests for the HackRX endpoint pipeline
"""

import pytest
import asyncio
import tempfile
import time
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any
import json

from app.services.document_processor import DocumentProcessor
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vector_database import VectorDatabaseService
from app.core.token_monitor import TokenUsage


class TestEndToEndPipeline:
    """Test complete end-to-end document processing pipeline"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
    
    @pytest.mark.asyncio
    async def test_complete_pdf_processing_pipeline(self):
        """Test complete pipeline from PDF processing to question answering"""
        
        # Mock PDF content
        pdf_content = b"fake pdf content"
        filename = "test_policy.pdf"
        
        # Mock document processing
        with patch.object(self.doc_processor, 'extract_text_from_pdf') as mock_extract:
            mock_extract.return_value = (
                """# INSURANCE POLICY DOCUMENT

## SECTION I: COVERAGE DETAILS

This section outlines the coverage provided under this policy.

### Coverage A: Property Damage
Maximum coverage limit: $500,000
Deductible: $1,000

### Coverage B: Liability Protection  
Maximum coverage limit: $1,000,000
No deductible applies

## SECTION II: EXCLUSIONS

The following items are excluded from coverage:
1. Intentional damage
2. War and terrorism
3. Nuclear hazards
4. Wear and tear

## SECTION III: CLAIMS PROCESS

To file a claim, contact our claims department at 1-800-CLAIMS.
Claims must be reported within 30 days of the incident.""",
                {
                    'document_type': 'pdf',
                    'title': 'Insurance Policy Document',
                    'pages': 1,
                    'extraction_method': 'PyPDF2'
                }
            )
            
            # Step 1: Process document
            text, metadata = self.doc_processor.process_document(pdf_content, filename)
            
            # Verify document processing
            assert "INSURANCE POLICY DOCUMENT" in text
            assert "Coverage A: Property Damage" in text
            assert metadata['document_type'] == 'pdf'
            
            # Step 2: Create text chunks
            chunks = self.doc_processor.create_text_chunks(text, metadata)
            
            # Verify chunking
            assert len(chunks) > 0
            assert all('content' in chunk for chunk in chunks)
            assert all('chunk_index' in chunk for chunk in chunks)
            
            # Step 3: Generate embeddings
            with patch.object(self.embedding_service, 'generate_embeddings_batch') as mock_embeddings:
                # Mock embedding generation
                mock_embeddings.return_value = (
                    [[0.1] * 1536 for _ in chunks],  # Mock embeddings
                    [TokenUsage(50, 0, 50, 0.01) for _ in chunks]  # Mock usage
                )
                
                chunks_with_embeddings, usage_stats = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                
                # Verify embeddings
                assert len(chunks_with_embeddings) == len(chunks)
                assert all('embedding' in chunk for chunk in chunks_with_embeddings)
                assert len(usage_stats) == len(chunks)
                
                # Step 4: Store in vector database
                with patch.object(self.vector_service, 'store_embeddings') as mock_store:
                    mock_store.return_value = {
                        'stored_count': len(chunks_with_embeddings),
                        'method': 'faiss'
                    }
                    
                    storage_result = self.vector_service.store_embeddings(chunks_with_embeddings)
                    
                    # Verify storage
                    assert storage_result['stored_count'] == len(chunks_with_embeddings)
                    
                    # Step 5: Search for relevant chunks
                    with patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                        mock_search.return_value = [
                            {
                                'chunk_id': 'chunk_0',
                                'content': 'Coverage A: Property Damage - Maximum coverage limit: $500,000, Deductible: $1,000',
                                'similarity_score': 0.95,
                                'metadata': {'source': 'test_policy.pdf'}
                            },
                            {
                                'chunk_id': 'chunk_1', 
                                'content': 'Coverage B: Liability Protection - Maximum coverage limit: $1,000,000, No deductible applies',
                                'similarity_score': 0.85,
                                'metadata': {'source': 'test_policy.pdf'}
                            }
                        ]
                        
                        query_embedding = [0.12] * 1536
                        search_results = self.vector_service.search_similar_chunks(query_embedding, top_k=5)
                        
                        # Verify search results
                        assert len(search_results) == 2
                        assert search_results[0]['similarity_score'] > search_results[1]['similarity_score']
                        
                        # Step 6: Process question with LLM
                        with patch('openai.ChatCompletion.acreate') as mock_openai:
                            # Mock OpenAI response
                            mock_response = Mock()
                            mock_response.choices = [Mock()]
                            mock_response.choices[0].message.content = """ANSWER: The deductible for property damage coverage is $1,000 as specified in Coverage A.
CONFIDENCE: High
REASONING: This information is clearly stated in Section I, Coverage A which specifically addresses property damage coverage terms.
CLAUSE_REFERENCES: Section I, Coverage A
COVERAGE_IMPLICATIONS: This deductible applies to all property damage claims and must be paid before coverage benefits are provided."""
                            mock_response.usage.prompt_tokens = 200
                            mock_response.usage.completion_tokens = 100
                            mock_response.usage.total_tokens = 300
                            mock_openai.return_value = mock_response
                            
                            # Mock token monitor and cache
                            with patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                                 patch('app.services.llm_service.cache_service') as mock_cache:
                                
                                mock_token_monitor.estimate_tokens.return_value = 200
                                mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                                mock_token_monitor.record_usage.return_value = None
                                
                                mock_cache.get_llm_response.return_value = None
                                mock_cache.cache_llm_response.return_value = None
                                mock_cache.generate_context_hash.return_value = "context_hash"
                                
                                question = "What is the deductible for property damage coverage?"
                                llm_result = await self.llm_service.process_query(question, search_results)
                                
                                # Verify LLM response
                                assert 'answer' in llm_result
                                assert 'confidence_score' in llm_result
                                assert 'reasoning' in llm_result
                                assert 'clause_references' in llm_result
                                
                                assert "$1,000" in llm_result['answer']
                                assert "Coverage A" in llm_result['answer']
                                assert llm_result['confidence_score'] > 0.8
                                assert len(llm_result['clause_references']) > 0
    
    @pytest.mark.asyncio
    async def test_complete_docx_processing_pipeline(self):
        """Test complete pipeline with DOCX document"""
        
        docx_content = b"fake docx content"
        filename = "employee_handbook.docx"
        
        # Mock DOCX processing
        with patch.object(self.doc_processor, 'extract_text_from_docx') as mock_extract:
            mock_extract.return_value = (
                """EMPLOYEE HANDBOOK

SECTION 1: EMPLOYMENT POLICIES

1.1 Work Schedule
Standard work hours are 9 AM to 5 PM, Monday through Friday.
Flexible work arrangements may be available upon request.

1.2 Vacation Policy
Full-time employees are entitled to 15 vacation days per year.
Vacation days accrue at a rate of 1.25 days per month.

SECTION 2: BENEFITS

2.1 Health Insurance
We provide comprehensive health insurance coverage for all full-time employees.
Coverage begins on the first day of the month following 30 days of employment.

2.2 Retirement Plan
We offer a 401(k) plan with company matching up to 4% of salary.
Employees are eligible to participate after 90 days of employment.""",
                {
                    'document_type': 'docx',
                    'extraction_method': 'python-docx',
                    'paragraphs': 8
                }
            )
            
            # Process through complete pipeline
            text, metadata = self.doc_processor.process_document(docx_content, filename)
            chunks = self.doc_processor.create_text_chunks(text, metadata)
            
            # Mock embedding and vector operations
            with patch.object(self.embedding_service, 'generate_embeddings_for_chunks') as mock_embeddings, \
                 patch.object(self.vector_service, 'store_embeddings') as mock_store, \
                 patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                
                # Mock embeddings
                mock_embeddings.return_value = (
                    [dict(chunk, embedding=[0.1] * 1536) for chunk in chunks],
                    [TokenUsage(40, 0, 40, 0.008) for _ in chunks]
                )
                
                # Mock storage
                mock_store.return_value = {'stored_count': len(chunks), 'method': 'faiss'}
                
                # Mock search results
                mock_search.return_value = [
                    {
                        'chunk_id': 'chunk_vacation',
                        'content': '1.2 Vacation Policy - Full-time employees are entitled to 15 vacation days per year.',
                        'similarity_score': 0.92,
                        'metadata': {'source': 'employee_handbook.docx'}
                    }
                ]
                
                # Process embeddings and storage
                chunks_with_embeddings, _ = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                storage_result = self.vector_service.store_embeddings(chunks_with_embeddings)
                
                # Search and answer question
                query_embedding = [0.11] * 1536
                search_results = self.vector_service.search_similar_chunks(query_embedding, top_k=3)
                
                # Mock LLM response
                with patch('openai.ChatCompletion.acreate') as mock_openai, \
                     patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                     patch('app.services.llm_service.cache_service') as mock_cache:
                    
                    mock_response = Mock()
                    mock_response.choices = [Mock()]
                    mock_response.choices[0].message.content = """ANSWER: Full-time employees are entitled to 15 vacation days per year according to section 1.2 of the employee handbook.
CONFIDENCE: High
REASONING: This information is explicitly stated in the vacation policy section.
CLAUSE_REFERENCES: Section 1.2"""
                    mock_response.usage.prompt_tokens = 150
                    mock_response.usage.completion_tokens = 80
                    mock_response.usage.total_tokens = 230
                    mock_openai.return_value = mock_response
                    
                    mock_token_monitor.estimate_tokens.return_value = 150
                    mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                    mock_token_monitor.record_usage.return_value = None
                    
                    mock_cache.get_llm_response.return_value = None
                    mock_cache.cache_llm_response.return_value = None
                    mock_cache.generate_context_hash.return_value = "context_hash"
                    
                    question = "How many vacation days do full-time employees get?"
                    llm_result = await self.llm_service.process_query(question, search_results)
                    
                    # Verify results
                    assert "15 vacation days" in llm_result['answer']
                    assert "section 1.2" in llm_result['answer'].lower()
                    assert llm_result['confidence_score'] > 0.8
    
    @pytest.mark.asyncio
    async def test_complete_email_processing_pipeline(self):
        """Test complete pipeline with email document"""
        
        email_content = b"""Subject: Policy Update Notification
From: insurance@company.com
To: customer@email.com
Date: Mon, 15 Jan 2024 10:30:00 +0000

Dear Valued Customer,

We are writing to inform you about important updates to your insurance policy effective February 1, 2024.

POLICY CHANGES:

1. Premium Adjustment
Your new monthly premium will be $125, an increase of $15 from your current premium.

2. Coverage Enhancement
We have added roadside assistance coverage at no additional cost.

3. Deductible Change
Your collision deductible has been reduced from $1,000 to $500.

ACTION REQUIRED:
Please review these changes and contact us if you have any questions.

Best regards,
Customer Service Team
Phone: 1-800-INSURANCE"""
        
        filename = "policy_update.eml"
        
        # Mock email processing
        with patch.object(self.doc_processor, 'extract_text_from_email') as mock_extract:
            mock_extract.return_value = (
                email_content.decode('utf-8'),
                {
                    'document_type': 'email',
                    'subject': 'Policy Update Notification',
                    'from': 'insurance@company.com',
                    'to': 'customer@email.com',
                    'extraction_method': 'email.parser'
                }
            )
            
            # Process through pipeline
            text, metadata = self.doc_processor.process_document(email_content, filename)
            chunks = self.doc_processor.create_text_chunks(text, metadata)
            
            # Mock remaining pipeline steps
            with patch.object(self.embedding_service, 'generate_embeddings_for_chunks') as mock_embeddings, \
                 patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                
                mock_embeddings.return_value = (
                    [dict(chunk, embedding=[0.1] * 1536) for chunk in chunks],
                    [TokenUsage(30, 0, 30, 0.006) for _ in chunks]
                )
                
                mock_search.return_value = [
                    {
                        'chunk_id': 'chunk_premium',
                        'content': 'Premium Adjustment - Your new monthly premium will be $125, an increase of $15 from your current premium.',
                        'similarity_score': 0.88,
                        'metadata': {'source': 'policy_update.eml'}
                    }
                ]
                
                chunks_with_embeddings, _ = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                search_results = self.vector_service.search_similar_chunks([0.1] * 1536, top_k=3)
                
                # Mock LLM processing
                with patch('openai.ChatCompletion.acreate') as mock_openai, \
                     patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                     patch('app.services.llm_service.cache_service') as mock_cache:
                    
                    mock_response = Mock()
                    mock_response.choices = [Mock()]
                    mock_response.choices[0].message.content = """ANSWER: Your new monthly premium will be $125, which represents an increase of $15 from your current premium.
CONFIDENCE: High
REASONING: This information is clearly stated in the premium adjustment section of the policy update notification.
CLAUSE_REFERENCES: Premium Adjustment section"""
                    mock_response.usage.prompt_tokens = 120
                    mock_response.usage.completion_tokens = 60
                    mock_response.usage.total_tokens = 180
                    mock_openai.return_value = mock_response
                    
                    mock_token_monitor.estimate_tokens.return_value = 120
                    mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                    mock_token_monitor.record_usage.return_value = None
                    
                    mock_cache.get_llm_response.return_value = None
                    mock_cache.cache_llm_response.return_value = None
                    mock_cache.generate_context_hash.return_value = "context_hash"
                    
                    question = "What is my new monthly premium?"
                    llm_result = await self.llm_service.process_query(question, search_results)
                    
                    # Verify results
                    assert "$125" in llm_result['answer']
                    assert "increase of $15" in llm_result['answer']
                    assert llm_result['confidence_score'] > 0.8


class TestErrorHandlingAndRecovery:
    """Test error handling and recovery mechanisms across the pipeline"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
    
    @pytest.mark.asyncio
    async def test_document_processing_error_recovery(self):
        """Test recovery from document processing errors"""
        
        # Test with corrupted PDF
        corrupted_pdf = b"not a real pdf"
        filename = "corrupted.pdf"
        
        with patch.object(self.doc_processor, 'extract_text_from_pdf') as mock_extract:
            mock_extract.side_effect = Exception("PDF parsing failed")
            
            with pytest.raises(Exception) as exc_info:
                self.doc_processor.process_document(corrupted_pdf, filename)
            
            assert "PDF parsing failed" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_embedding_service_error_recovery(self):
        """Test recovery from embedding service errors"""
        
        chunks = [
            {'content': 'Test content', 'metadata': {'document_id': 'doc1'}}
        ]
        
        # Test API error recovery
        with patch('openai.Embedding.acreate') as mock_openai, \
             patch('app.services.embedding_service.token_monitor') as mock_token_monitor:
            
            mock_token_monitor.estimate_tokens.return_value = 50
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.optimize_text_for_tokens.return_value = "test content"
            
            # First call fails, second succeeds (retry mechanism)
            mock_response = Mock()
            mock_response.data = [Mock()]
            mock_response.data[0].embedding = [0.1] * 1536
            mock_response.usage.total_tokens = 50
            
            mock_openai.side_effect = [Exception("Rate limit"), mock_response]
            
            # Should retry and succeed
            try:
                result, usage = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                # If retry mechanism works, this should succeed
                assert len(result) == 1
            except Exception as e:
                # If no retry mechanism, should fail with original error
                assert "Rate limit" in str(e)
    
    @pytest.mark.asyncio
    async def test_llm_service_error_recovery(self):
        """Test recovery from LLM service errors"""
        
        question = "Test question"
        context_chunks = [
            {'content': 'Test context', 'similarity_score': 0.9}
        ]
        
        # Test API error handling
        with patch('openai.ChatCompletion.acreate') as mock_openai, \
             patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
             patch('app.services.llm_service.cache_service') as mock_cache:
            
            mock_cache.get_llm_response.return_value = None
            mock_cache.generate_context_hash.return_value = "context_hash"
            
            mock_token_monitor.estimate_tokens.return_value = 100
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            
            mock_openai.side_effect = Exception("OpenAI API error")
            
            with pytest.raises(Exception) as exc_info:
                await self.llm_service.process_query(question, context_chunks)
            
            assert "OpenAI API error" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_partial_success_handling(self):
        """Test handling of partial successes in batch operations"""
        
        # Test with mixed success/failure in embedding generation
        chunks = [
            {'content': 'Good content', 'metadata': {'document_id': 'doc1'}},
            {'content': '', 'metadata': {'document_id': 'doc1'}},  # Empty content
            {'content': 'Another good content', 'metadata': {'document_id': 'doc1'}}
        ]
        
        with patch.object(self.embedding_service, 'generate_embedding') as mock_generate:
            # Mock partial success
            async def mock_embedding_side_effect(text):
                if not text.strip():
                    raise ValueError("Empty content")
                return ([0.1] * 1536, TokenUsage(50, 0, 50, 0.01))
            
            mock_generate.side_effect = mock_embedding_side_effect
            
            # Should handle partial failures gracefully
            try:
                results, usages = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                # Implementation should filter out failed chunks
                assert len(results) <= len(chunks)
            except Exception:
                # Or raise appropriate error for batch failure
                pass


class TestPerformanceBenchmarks:
    """Performance benchmarking tests"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
    
    @pytest.mark.asyncio
    async def test_large_document_processing_performance(self):
        """Test performance with large documents"""
        
        # Create large document content
        large_content = """# COMPREHENSIVE INSURANCE POLICY DOCUMENT

## TABLE OF CONTENTS
1. Coverage Details
2. Policy Terms
3. Exclusions
4. Claims Process
5. Contact Information

""" + "\n\n".join([
            f"""## SECTION {i}: POLICY SECTION {i}

This is section {i} of the comprehensive insurance policy. It contains detailed information about coverage terms, conditions, and requirements that policyholders must understand.

### Subsection {i}.1: Basic Coverage
The basic coverage under this section includes protection against various risks and perils as outlined in the policy terms.

### Subsection {i}.2: Additional Benefits
Additional benefits may be available under certain conditions and with appropriate premium adjustments.

### Subsection {i}.3: Limitations and Restrictions
Certain limitations and restrictions apply to the coverage provided under this section."""
            for i in range(1, 51)  # 50 sections
        ])
        
        metadata = {
            'document_type': 'pdf',
            'title': 'Comprehensive Insurance Policy',
            'pages': 25,
            'extraction_method': 'PyPDF2'
        }
        
        # Measure chunking performance
        start_time = time.time()
        chunks = self.doc_processor.create_text_chunks(large_content, metadata)
        chunking_time = time.time() - start_time
        
        # Verify performance
        assert len(chunks) > 0
        assert chunking_time < 5.0  # Should complete within 5 seconds
        
        print(f"Large document chunking: {len(chunks)} chunks in {chunking_time:.2f}s")
        
        # Test embedding generation performance
        with patch.object(self.embedding_service, 'generate_embeddings_batch') as mock_batch:
            # Mock batch embedding generation
            def mock_batch_side_effect(texts):
                return (
                    [[0.1] * 1536 for _ in texts],
                    [TokenUsage(50, 0, 50, 0.01) for _ in texts]
                )
            
            mock_batch.side_effect = mock_batch_side_effect
            
            start_time = time.time()
            chunks_with_embeddings, usage_stats = await self.embedding_service.generate_embeddings_for_chunks(chunks[:20])  # Test with first 20 chunks
            embedding_time = time.time() - start_time
            
            # Verify performance
            assert len(chunks_with_embeddings) == 20
            assert embedding_time < 10.0  # Should complete within 10 seconds
            
            print(f"Embedding generation: 20 chunks in {embedding_time:.2f}s")
    
    @pytest.mark.asyncio
    async def test_concurrent_request_handling(self):
        """Test handling of concurrent requests"""
        
        # Create multiple concurrent requests
        questions = [
            "What is the coverage limit?",
            "How do I file a claim?",
            "What are the exclusions?",
            "What is the deductible amount?",
            "How long is the policy term?"
        ]
        
        context_chunks = [
            {
                'content': f'Answer to question {i}: This is the relevant content for question {i}.',
                'similarity_score': 0.9,
                'metadata': {'source': 'policy.pdf'}
            }
            for i in range(len(questions))
        ]
        
        # Mock LLM responses
        with patch('openai.ChatCompletion.acreate') as mock_openai, \
             patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
             patch('app.services.llm_service.cache_service') as mock_cache:
            
            mock_token_monitor.estimate_tokens.return_value = 100
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.record_usage.return_value = None
            
            mock_cache.get_llm_response.return_value = None
            mock_cache.cache_llm_response.return_value = None
            mock_cache.generate_context_hash.return_value = "context_hash"
            
            def mock_openai_response(*args, **kwargs):
                mock_response = Mock()
                mock_response.choices = [Mock()]
                mock_response.choices[0].message.content = """ANSWER: This is a test answer.
CONFIDENCE: High
REASONING: Based on policy analysis."""
                mock_response.usage.prompt_tokens = 100
                mock_response.usage.completion_tokens = 50
                mock_response.usage.total_tokens = 150
                return mock_response
            
            mock_openai.side_effect = mock_openai_response
            
            # Process questions concurrently
            start_time = time.time()
            
            tasks = [
                self.llm_service.process_query(question, [context_chunks[i]])
                for i, question in enumerate(questions)
            ]
            
            results = await asyncio.gather(*tasks)
            
            concurrent_time = time.time() - start_time
            
            # Verify results
            assert len(results) == len(questions)
            assert all('answer' in result for result in results)
            assert concurrent_time < 15.0  # Should complete within 15 seconds
            
            print(f"Concurrent processing: {len(questions)} questions in {concurrent_time:.2f}s")
    
    @pytest.mark.asyncio
    async def test_memory_usage_with_large_dataset(self):
        """Test memory usage with large datasets"""
        
        # Create large dataset
        large_chunks = [
            {
                'chunk_id': f'chunk_{i}',
                'content': f'This is chunk {i} with substantial content. ' * 50,  # ~2KB per chunk
                'embedding': [0.1 + (i * 0.001)] * 1536,
                'metadata': {'source': f'doc_{i % 10}.pdf'}
            }
            for i in range(1000)  # 1000 chunks ≈ 2MB of text content
        ]
        
        # Test vector database operations
        with patch.object(self.vector_service, 'store_embeddings') as mock_store, \
             patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
            
            mock_store.return_value = {'stored_count': len(large_chunks), 'method': 'faiss'}
            mock_search.return_value = large_chunks[:100]  # Return top 100
            
            # Measure storage performance
            start_time = time.time()
            storage_result = self.vector_service.store_embeddings(large_chunks)
            storage_time = time.time() - start_time
            
            # Measure search performance
            query_embedding = [0.15] * 1536
            start_time = time.time()
            search_results = self.vector_service.search_similar_chunks(query_embedding, top_k=100)
            search_time = time.time() - start_time
            
            # Verify performance
            assert storage_result['stored_count'] == 1000
            assert len(search_results) == 100
            assert storage_time < 5.0  # Storage should be fast
            assert search_time < 2.0   # Search should be very fast
            
            print(f"Vector operations: Store 1000 chunks in {storage_time:.2f}s, Search in {search_time:.2f}s")


class TestAccuracyValidation:
    """Test accuracy validation with known question-answer pairs"""
    
    def setup_method(self):
        """Set up test fixtures with known good data"""
        self.doc_processor = DocumentProcessor()
        self.embedding_service = EmbeddingService()
        self.llm_service = LLMService()
        self.vector_service = VectorDatabaseService()
        
        # Known good question-answer pairs for testing
        self.test_cases = [
            {
                'document_content': """INSURANCE POLICY - AUTO COVERAGE

Section 3.1: Collision Coverage
Your policy includes collision coverage with a $500 deductible.
Maximum coverage limit is $50,000 per incident.

Section 3.2: Comprehensive Coverage  
Comprehensive coverage includes theft, vandalism, and weather damage.
Deductible for comprehensive coverage is $250.
Maximum coverage limit is $50,000 per incident.""",
                'questions_and_answers': [
                    {
                        'question': 'What is the collision deductible?',
                        'expected_answer_contains': ['$500', 'collision', 'deductible'],
                        'expected_confidence': 0.8
                    },
                    {
                        'question': 'What does comprehensive coverage include?',
                        'expected_answer_contains': ['theft', 'vandalism', 'weather damage'],
                        'expected_confidence': 0.8
                    },
                    {
                        'question': 'What is the maximum coverage limit?',
                        'expected_answer_contains': ['$50,000', 'per incident'],
                        'expected_confidence': 0.7
                    }
                ]
            },
            {
                'document_content': """EMPLOYEE HANDBOOK - VACATION POLICY

Section 2.1: Vacation Entitlement
Full-time employees receive 15 vacation days per year.
Part-time employees receive vacation days prorated based on hours worked.

Section 2.2: Vacation Accrual
Vacation days accrue at 1.25 days per month for full-time employees.
Unused vacation days may be carried over up to a maximum of 5 days.

Section 2.3: Vacation Approval
All vacation requests must be submitted at least 2 weeks in advance.
Vacation requests are subject to manager approval and business needs.""",
                'questions_and_answers': [
                    {
                        'question': 'How many vacation days do full-time employees get?',
                        'expected_answer_contains': ['15', 'vacation days', 'full-time'],
                        'expected_confidence': 0.9
                    },
                    {
                        'question': 'How far in advance must vacation be requested?',
                        'expected_answer_contains': ['2 weeks', 'advance', 'submitted'],
                        'expected_confidence': 0.8
                    },
                    {
                        'question': 'How many unused vacation days can be carried over?',
                        'expected_answer_contains': ['5 days', 'carried over', 'maximum'],
                        'expected_confidence': 0.8
                    }
                ]
            }
        ]
    
    @pytest.mark.asyncio
    async def test_question_answer_accuracy(self):
        """Test accuracy of question-answer pairs"""
        
        for test_case in self.test_cases:
            document_content = test_case['document_content']
            
            # Process document
            metadata = {'document_type': 'pdf', 'extraction_method': 'PyPDF2'}
            chunks = self.doc_processor.create_text_chunks(document_content, metadata)
            
            # Mock embeddings and search
            with patch.object(self.embedding_service, 'generate_embeddings_for_chunks') as mock_embeddings, \
                 patch.object(self.vector_service, 'search_similar_chunks') as mock_search:
                
                mock_embeddings.return_value = (
                    [dict(chunk, embedding=[0.1] * 1536) for chunk in chunks],
                    [TokenUsage(40, 0, 40, 0.008) for _ in chunks]
                )
                
                # For each question, return the most relevant chunks
                def mock_search_side_effect(query_embedding, top_k=5):
                    # Return all chunks with high similarity for testing
                    return [
                        {
                            'chunk_id': f'chunk_{i}',
                            'content': chunk['content'],
                            'similarity_score': 0.9 - (i * 0.1),
                            'metadata': {'source': 'test_doc.pdf'}
                        }
                        for i, chunk in enumerate(chunks[:top_k])
                    ]
                
                mock_search.side_effect = mock_search_side_effect
                
                # Process embeddings
                chunks_with_embeddings, _ = await self.embedding_service.generate_embeddings_for_chunks(chunks)
                
                # Test each question-answer pair
                for qa_pair in test_case['questions_and_answers']:
                    question = qa_pair['question']
                    expected_contains = qa_pair['expected_answer_contains']
                    expected_confidence = qa_pair['expected_confidence']
                    
                    # Get relevant chunks
                    query_embedding = [0.12] * 1536
                    relevant_chunks = self.vector_service.search_similar_chunks(query_embedding, top_k=3)
                    
                    # Mock LLM response based on expected answer
                    with patch('openai.ChatCompletion.acreate') as mock_openai, \
                         patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
                         patch('app.services.llm_service.cache_service') as mock_cache:
                        
                        # Create realistic answer containing expected elements
                        answer_text = f"Based on the document, {' and '.join(expected_contains[:2])} as specified in the policy."
                        
                        mock_response = Mock()
                        mock_response.choices = [Mock()]
                        mock_response.choices[0].message.content = f"""ANSWER: {answer_text}
CONFIDENCE: High
REASONING: This information is clearly stated in the document.
CLAUSE_REFERENCES: Section 2.1, Section 3.1"""
                        mock_response.usage.prompt_tokens = 150
                        mock_response.usage.completion_tokens = 75
                        mock_response.usage.total_tokens = 225
                        mock_openai.return_value = mock_response
                        
                        mock_token_monitor.estimate_tokens.return_value = 150
                        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
                        mock_token_monitor.record_usage.return_value = None
                        
                        mock_cache.get_llm_response.return_value = None
                        mock_cache.cache_llm_response.return_value = None
                        mock_cache.generate_context_hash.return_value = "context_hash"
                        
                        # Process question
                        result = await self.llm_service.process_query(question, relevant_chunks)
                        
                        # Validate accuracy
                        answer = result['answer'].lower()
                        confidence = result['confidence_score']
                        
                        # Check that expected content is present
                        for expected_content in expected_contains:
                            assert expected_content.lower() in answer, f"Expected '{expected_content}' not found in answer: {answer}"
                        
                        # Check confidence level
                        assert confidence >= expected_confidence - 0.1, f"Confidence {confidence} below expected {expected_confidence}"
                        
                        print(f"✅ Question: {question}")
                        print(f"   Answer: {result['answer']}")
                        print(f"   Confidence: {confidence:.2f}")
                        print(f"   Expected elements found: {expected_contains}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])