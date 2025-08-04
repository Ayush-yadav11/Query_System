"""
Comprehensive unit tests for LLM service
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import List, Dict, Any

from app.services.llm_service import (
    LLMService, DocumentDomain, QuestionType, PromptTemplate
)
from app.core.token_monitor import TokenUsage


class TestLLMService:
    """Comprehensive tests for LLMService class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = LLMService()
    
    def test_initialization(self):
        """Test LLMService initialization"""
        assert self.service is not None
        assert hasattr(self.service, 'prompt_templates')
        assert hasattr(self.service, 'question_patterns')
        assert len(self.service.prompt_templates) == 5  # 5 domains
        assert len(self.service.question_patterns) == 7  # 7 question types
    
    def test_document_domain_detection(self):
        """Test document domain detection"""
        test_cases = [
            (
                [{'content': 'This insurance policy covers damage. Premium calculation.', 'metadata': {}}],
                DocumentDomain.INSURANCE
            ),
            (
                [{'content': 'Legal contract terms and conditions. Court proceedings.', 'metadata': {}}],
                DocumentDomain.LEGAL
            ),
            (
                [{'content': 'Employee handbook. HR policies and procedures.', 'metadata': {}}],
                DocumentDomain.HR
            ),
            (
                [{'content': 'Compliance requirements. Regulatory standards.', 'metadata': {}}],
                DocumentDomain.COMPLIANCE
            ),
            (
                [{'content': 'General information about various topics.', 'metadata': {}}],
                DocumentDomain.GENERAL
            )
        ]
        
        for chunks, expected_domain in test_cases:
            domain = self.service.detect_document_domain(chunks)
            assert domain == expected_domain
    
    def test_question_type_classification(self):
        """Test question type classification"""
        test_cases = [
            ("What is the deductible amount?", QuestionType.FACTUAL),
            ("How do I file a claim?", QuestionType.PROCEDURAL),
            ("What does the policy say about coverage?", QuestionType.POLICY),
            ("Are we compliant with regulations?", QuestionType.COMPLIANCE),
            ("How does Plan A compare to Plan B?", QuestionType.COMPARISON),
            ("What is the definition of liability?", QuestionType.DEFINITION),
            ("Calculate the premium for this coverage", QuestionType.CALCULATION),
            ("Tell me about this document", QuestionType.GENERAL)
        ]
        
        for question, expected_type in test_cases:
            question_type = self.service.classify_question_type(question)
            assert question_type == expected_type
    
    def test_system_prompt_creation(self):
        """Test system prompt creation for different domains"""
        for domain in DocumentDomain:
            system_prompt = self.service._create_system_prompt(domain)
            
            assert isinstance(system_prompt, str)
            assert len(system_prompt) > 0
            assert domain.value.lower() in system_prompt.lower()
    
    def test_query_prompt_creation(self):
        """Test query prompt creation"""
        chunks = [
            {
                'content': 'Section 3.1 covers collision damage with $500 deductible',
                'metadata': {'source': 'policy.pdf'},
                'similarity_score': 0.9
            },
            {
                'content': 'Coverage applies to vehicles under 10 years old',
                'metadata': {'source': 'policy.pdf'},
                'similarity_score': 0.8
            }
        ]
        
        question = "What is the deductible for collision coverage?"
        domain = DocumentDomain.INSURANCE
        question_type = QuestionType.FACTUAL
        
        query_prompt = self.service._create_query_prompt(question, chunks, domain, question_type)
        
        # Verify prompt structure
        assert "DOCUMENT DOMAIN: Insurance" in query_prompt
        assert "QUESTION TYPE: Factual" in query_prompt
        assert question in query_prompt
        assert "Section 3.1 covers collision damage" in query_prompt
        assert "Relevance: 0.900" in query_prompt
        assert "Relevance: 0.800" in query_prompt
    
    def test_llm_response_parsing(self):
        """Test LLM response parsing"""
        test_cases = [
            {
                'response': """ANSWER: Section 3.1 covers collision damage with $500 deductible.
CONFIDENCE: High
REASONING: Based on policy document analysis and specific clause references.
CLAUSE_REFERENCES: Section 3.1, Article 2.5
COVERAGE_IMPLICATIONS: Full coverage applies with deductible""",
                'expected_answer': "Section 3.1 covers collision damage with $500 deductible.",
                'expected_confidence': "High",
                'expected_clause_refs': ['Section 3.1', 'Article 2.5']
            },
            {
                'response': """ANSWER: Employee vacation policy allows 15 days per year.
CONFIDENCE: Medium
REASONING: Information found in HR handbook section 4.2.
CLAUSE_REFERENCES: Section 4.2
POLICY_DETAILS: Accrual starts after 90 days""",
                'expected_answer': "Employee vacation policy allows 15 days per year.",
                'expected_confidence': "Medium",
                'expected_clause_refs': ['Section 4.2']
            }
        ]
        
        for test_case in test_cases:
            parsed = self.service._parse_llm_response(test_case['response'], DocumentDomain.INSURANCE)
            
            assert parsed['answer'] == test_case['expected_answer']
            assert parsed['confidence'] == test_case['expected_confidence']
            for ref in test_case['expected_clause_refs']:
                assert ref in parsed['clause_references']
    
    def test_clause_reference_extraction(self):
        """Test clause reference extraction and validation"""
        test_cases = [
            {
                'text': "Based on Section 3.1 and Article 2.5, coverage applies. See page 15.",
                'expected_refs': [
                    {'type': 'section', 'number': '3.1'},
                    {'type': 'article', 'number': '2.5'},
                    {'type': 'page', 'number': '15'}
                ]
            },
            {
                'text': "Paragraph 4.2.1 and Clause 5(a) provide details.",
                'expected_refs': [
                    {'type': 'paragraph', 'number': '4.2.1'},
                    {'type': 'clause', 'number': '5(a)'}
                ]
            }
        ]
        
        for test_case in test_cases:
            references = self.service.extract_clause_references(test_case['text'])
            
            assert len(references) == len(test_case['expected_refs'])
            for i, expected_ref in enumerate(test_case['expected_refs']):
                assert references[i]['type'] == expected_ref['type']
                assert references[i]['number'] == expected_ref['number']
    
    def test_confidence_calculation(self):
        """Test confidence score calculation"""
        parsed_response = {
            'answer': 'Detailed answer with specific information about policy coverage.',
            'reasoning': 'Based on document analysis, according to policy terms, evidence suggests coverage applies.',
            'clause_references': ['Section 3.1', 'Article 2.5'],
            'additional_fields': {'coverage_implications': 'Full coverage applies'}
        }
        
        chunks = [
            {'content': 'Section 3.1 covers collision damage', 'metadata': {}},
            {'content': 'Article 2.5 provides coverage details', 'metadata': {}}
        ]
        
        factors = self.service.calculate_response_confidence_factors(
            parsed_response, chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL
        )
        
        # Verify all confidence factors are present
        expected_factors = [
            'answer_completeness', 'reasoning_quality', 'clause_reference_validity',
            'domain_relevance', 'question_type_alignment', 'context_utilization'
        ]
        
        for factor in expected_factors:
            assert factor in factors
            assert 0.0 <= factors[factor] <= 1.0
    
    def test_enhanced_response_metadata_generation(self):
        """Test enhanced response metadata generation"""
        parsed_response = {
            'answer': 'Section 3.1 covers collision damage with $500 deductible.',
            'reasoning': 'Based on policy analysis and document terms.',
            'clause_references': ['Section 3.1'],
            'additional_fields': {'coverage_implications': 'Full coverage applies'}
        }
        
        chunks = [
            {'content': 'Section 3.1 covers collision damage', 'metadata': {}}
        ]
        
        metadata = self.service.generate_enhanced_response_metadata(
            parsed_response, chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL, 5.0
        )
        
        # Check all required metadata sections
        required_sections = [
            'confidence_factors', 'overall_confidence', 'clause_references',
            'quality_assessment', 'response_analysis', 'validation_flags'
        ]
        
        for section in required_sections:
            assert section in metadata
        
        # Check clause references processing
        clause_refs = metadata['clause_references']
        assert 'total_found' in clause_refs
        assert 'total_validated' in clause_refs
        assert clause_refs['total_found'] >= 1
        
        # Check quality assessment
        quality = metadata['quality_assessment']
        assert 'grade' in quality
        assert 'score' in quality
        assert quality['grade'] in ['A', 'B', 'C', 'D', 'F']
        assert 0 <= quality['score'] <= 1
        
        # Check validation flags
        flags = metadata['validation_flags']
        assert isinstance(flags['has_reasoning'], bool)
        assert isinstance(flags['has_clause_references'], bool)
        assert isinstance(flags['adequate_length'], bool)
    
    @pytest.mark.asyncio
    @patch('openai.ChatCompletion.acreate')
    @patch('app.services.llm_service.token_monitor')
    @patch('app.services.llm_service.cache_service')
    async def test_process_query_success(self, mock_cache, mock_token_monitor, mock_openai):
        """Test successful query processing"""
        # Mock cache miss
        mock_cache.get_llm_response.return_value = None
        mock_cache.cache_llm_response.return_value = None
        mock_cache.generate_context_hash.return_value = "context_hash"
        
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 100
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        mock_token_monitor.record_usage.return_value = None
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = """ANSWER: Section 3.1 covers collision damage with $500 deductible.
CONFIDENCE: High
REASONING: Based on policy document analysis.
CLAUSE_REFERENCES: Section 3.1"""
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_response.usage.total_tokens = 150
        mock_openai.return_value = mock_response
        
        question = "What is the deductible for collision coverage?"
        context_chunks = [
            {
                'content': 'Section 3.1 covers collision damage with $500 deductible',
                'metadata': {'source': 'policy.pdf'},
                'similarity_score': 0.9
            }
        ]
        
        result = await self.service.process_query(question, context_chunks)
        
        # Verify result structure
        assert 'answer' in result
        assert 'confidence_score' in result
        assert 'reasoning' in result
        assert 'clause_references' in result
        assert 'metadata' in result
        assert 'cache_hit' in result
        
        # Verify content
        assert result['answer'] == "Section 3.1 covers collision damage with $500 deductible."
        assert result['cache_hit'] is False
        assert len(result['clause_references']) > 0
        
        # Verify API was called
        mock_openai.assert_called_once()
    
    @pytest.mark.asyncio
    @patch('app.services.llm_service.cache_service')
    async def test_process_query_cache_hit(self, mock_cache):
        """Test query processing with cache hit"""
        # Mock cache hit
        cached_response = {
            'answer': 'Cached answer',
            'confidence_score': 0.9,
            'reasoning': 'Cached reasoning',
            'clause_references': ['Section 1.1'],
            'metadata': {'cached': True}
        }
        mock_cache.get_llm_response.return_value = cached_response
        mock_cache.generate_context_hash.return_value = "context_hash"
        
        question = "What is the policy?"
        context_chunks = [
            {'content': 'Policy content', 'similarity_score': 0.9}
        ]
        
        result = await self.service.process_query(question, context_chunks)
        
        # Verify cached result
        assert result['answer'] == 'Cached answer'
        assert result['cache_hit'] is True
        assert result['metadata']['cached'] is True
    
    @pytest.mark.asyncio
    @patch('app.services.llm_service.token_monitor')
    async def test_process_query_budget_exceeded(self, mock_token_monitor):
        """Test query processing when budget is exceeded"""
        # Mock budget exceeded
        mock_token_monitor.estimate_tokens.return_value = 10000
        mock_token_monitor.check_budget.return_value = (False, "Budget exceeded")
        
        question = "What is the policy?"
        context_chunks = [{'content': 'Policy content', 'similarity_score': 0.9}]
        
        with pytest.raises(ValueError) as exc_info:
            await self.service.process_query(question, context_chunks)
        
        assert "Token budget exceeded" in str(exc_info.value)
    
    @pytest.mark.asyncio
    @patch('openai.ChatCompletion.acreate')
    @patch('app.services.llm_service.token_monitor')
    @patch('app.services.llm_service.cache_service')
    async def test_process_query_api_error(self, mock_cache, mock_token_monitor, mock_openai):
        """Test query processing with API error"""
        # Mock cache miss
        mock_cache.get_llm_response.return_value = None
        mock_cache.generate_context_hash.return_value = "context_hash"
        
        # Mock token monitor
        mock_token_monitor.estimate_tokens.return_value = 100
        mock_token_monitor.check_budget.return_value = (True, "Budget OK")
        
        # Mock OpenAI error
        mock_openai.side_effect = Exception("API Error")
        
        question = "What is the policy?"
        context_chunks = [{'content': 'Policy content', 'similarity_score': 0.9}]
        
        with pytest.raises(Exception) as exc_info:
            await self.service.process_query(question, context_chunks)
        
        assert "API Error" in str(exc_info.value)
    
    @pytest.mark.asyncio
    @patch('app.services.llm_service.parallel_processor')
    async def test_process_multiple_queries_parallel(self, mock_parallel):
        """Test parallel processing of multiple queries"""
        # Mock parallel processor
        async def mock_process_batch(queries, func):
            results = []
            for query in queries:
                result = {
                    'answer': f'Answer for {query["question"]}',
                    'confidence_score': 0.8,
                    'reasoning': 'Mock reasoning',
                    'clause_references': [],
                    'metadata': {},
                    'cache_hit': False
                }
                results.append(result)
            return results
        
        mock_parallel.process_batch_parallel.side_effect = mock_process_batch
        
        queries = [
            {
                'question': 'Question 1',
                'context_chunks': [{'content': 'Content 1', 'similarity_score': 0.9}]
            },
            {
                'question': 'Question 2',
                'context_chunks': [{'content': 'Content 2', 'similarity_score': 0.8}]
            }
        ]
        
        results = await self.service.process_multiple_queries_parallel(queries)
        
        # Verify results
        assert len(results) == 2
        assert results[0]['answer'] == 'Answer for Question 1'
        assert results[1]['answer'] == 'Answer for Question 2'
        
        # Verify parallel processing was used
        mock_parallel.process_batch_parallel.assert_called_once()
    
    def test_prompt_template_management(self):
        """Test prompt template management"""
        # Test getting template
        template = self.service.get_prompt_template(DocumentDomain.INSURANCE)
        assert isinstance(template, PromptTemplate)
        assert template.domain == DocumentDomain.INSURANCE
        
        # Test updating template
        new_template = PromptTemplate(
            domain=DocumentDomain.INSURANCE,
            system_prompt="Updated system prompt",
            reasoning_instructions="Updated reasoning",
            output_format="Updated format"
        )
        
        self.service.update_prompt_template(DocumentDomain.INSURANCE, new_template)
        updated_template = self.service.get_prompt_template(DocumentDomain.INSURANCE)
        
        assert updated_template.system_prompt == "Updated system prompt"
        assert updated_template.reasoning_instructions == "Updated reasoning"
        assert updated_template.output_format == "Updated format"
    
    def test_question_pattern_management(self):
        """Test question pattern management"""
        # Test adding new pattern
        new_pattern = r"calculate|compute|determine"
        self.service.add_question_pattern(QuestionType.CALCULATION, new_pattern)
        
        # Test pattern matching
        question_type = self.service.classify_question_type("Calculate the premium")
        assert question_type == QuestionType.CALCULATION
    
    def test_response_quality_assessment(self):
        """Test response quality assessment"""
        # High quality response
        high_quality_response = {
            'answer': 'Detailed answer with specific information and proper structure.',
            'reasoning': 'Comprehensive reasoning based on multiple sources and logical analysis.',
            'clause_references': ['Section 3.1', 'Article 2.5', 'Paragraph 4.2'],
            'additional_fields': {'coverage_implications': 'Detailed implications'}
        }
        
        quality = self.service._assess_response_quality(high_quality_response)
        assert quality['grade'] in ['A', 'B']
        assert quality['score'] >= 0.7
        
        # Low quality response
        low_quality_response = {
            'answer': 'Short answer.',
            'reasoning': 'Brief reasoning.',
            'clause_references': [],
            'additional_fields': {}
        }
        
        quality = self.service._assess_response_quality(low_quality_response)
        assert quality['grade'] in ['C', 'D', 'F']
        assert quality['score'] <= 0.5
    
    def test_context_optimization(self):
        """Test context optimization for token efficiency"""
        # Create large context
        large_context = [
            {
                'content': f'This is chunk {i} with content. ' * 50,
                'similarity_score': 0.9 - (i * 0.1),
                'metadata': {'source': f'doc{i}.pdf'}
            }
            for i in range(20)
        ]
        
        # Optimize context
        optimized_context = self.service._optimize_context_for_tokens(
            large_context, max_tokens=2000
        )
        
        # Should reduce context size while preserving most relevant chunks
        assert len(optimized_context) < len(large_context)
        assert len(optimized_context) > 0
        
        # Should preserve highest similarity scores
        optimized_scores = [chunk['similarity_score'] for chunk in optimized_context]
        assert max(optimized_scores) >= 0.9
    
    def test_get_llm_stats(self):
        """Test LLM statistics retrieval"""
        stats = self.service.get_llm_stats()
        
        # Verify stats structure
        expected_keys = [
            'total_queries_processed', 'total_tokens_used', 'total_cost',
            'average_tokens_per_query', 'cache_hit_rate', 'average_confidence_score',
            'domain_distribution', 'question_type_distribution'
        ]
        
        for key in expected_keys:
            assert key in stats
        
        # Verify domain and question type distributions
        assert isinstance(stats['domain_distribution'], dict)
        assert isinstance(stats['question_type_distribution'], dict)


class TestLLMServiceIntegration:
    """Integration tests for LLM service"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.service = LLMService()
    
    @pytest.mark.asyncio
    async def test_end_to_end_query_processing(self):
        """Test complete query processing workflow"""
        with patch('openai.ChatCompletion.acreate') as mock_openai, \
             patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
             patch('app.services.llm_service.cache_service') as mock_cache:
            
            # Mock dependencies
            mock_cache.get_llm_response.return_value = None
            mock_cache.cache_llm_response.return_value = None
            mock_cache.generate_context_hash.return_value = "context_hash"
            
            mock_token_monitor.estimate_tokens.return_value = 100
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.record_usage.return_value = None
            
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = """ANSWER: The deductible for collision coverage is $500 as specified in Section 3.1.
CONFIDENCE: High
REASONING: This information is clearly stated in Section 3.1 of the policy document which specifically addresses collision coverage terms.
CLAUSE_REFERENCES: Section 3.1
COVERAGE_IMPLICATIONS: This deductible applies to all collision claims and must be paid before coverage benefits are provided."""
            mock_response.usage.prompt_tokens = 150
            mock_response.usage.completion_tokens = 75
            mock_response.usage.total_tokens = 225
            mock_openai.return_value = mock_response
            
            # Test data
            question = "What is the deductible for collision coverage?"
            context_chunks = [
                {
                    'content': 'Section 3.1: Collision Coverage - This policy covers collision damage to your vehicle. The deductible for collision coverage is $500.',
                    'metadata': {'source': 'policy.pdf', 'page': 3},
                    'similarity_score': 0.95
                },
                {
                    'content': 'Section 3.2: Comprehensive Coverage - This section covers non-collision damage with a $250 deductible.',
                    'metadata': {'source': 'policy.pdf', 'page': 3},
                    'similarity_score': 0.75
                }
            ]
            
            # Process query
            result = await self.service.process_query(question, context_chunks)
            
            # Verify comprehensive result
            assert result['answer'] == "The deductible for collision coverage is $500 as specified in Section 3.1."
            assert result['confidence_score'] > 0.8
            assert 'Section 3.1' in result['clause_references']
            assert result['cache_hit'] is False
            
            # Verify metadata completeness
            metadata = result['metadata']
            assert 'confidence_factors' in metadata
            assert 'quality_assessment' in metadata
            assert 'response_analysis' in metadata
            assert 'validation_flags' in metadata
            
            # Verify quality assessment
            quality = metadata['quality_assessment']
            assert quality['grade'] in ['A', 'B']  # Should be high quality
            assert quality['score'] > 0.7
    
    @pytest.mark.asyncio
    async def test_domain_specific_processing(self):
        """Test domain-specific processing for different document types"""
        test_cases = [
            {
                'domain': DocumentDomain.INSURANCE,
                'chunks': [
                    {
                        'content': 'Premium calculation is based on risk assessment and coverage limits.',
                        'similarity_score': 0.9
                    }
                ],
                'question': 'How is the premium calculated?',
                'expected_domain_keywords': ['premium', 'coverage', 'risk']
            },
            {
                'domain': DocumentDomain.LEGAL,
                'chunks': [
                    {
                        'content': 'Contract terms specify obligations and remedies for breach.',
                        'similarity_score': 0.9
                    }
                ],
                'question': 'What are the contract obligations?',
                'expected_domain_keywords': ['contract', 'obligations', 'terms']
            },
            {
                'domain': DocumentDomain.HR,
                'chunks': [
                    {
                        'content': 'Employee benefits include health insurance and retirement plans.',
                        'similarity_score': 0.9
                    }
                ],
                'question': 'What benefits are available?',
                'expected_domain_keywords': ['employee', 'benefits', 'health']
            }
        ]
        
        for test_case in test_cases:
            # Mock domain detection to return specific domain
            with patch.object(self.service, 'detect_document_domain') as mock_detect:
                mock_detect.return_value = test_case['domain']
                
                # Test domain-specific prompt generation
                system_prompt = self.service._create_system_prompt(test_case['domain'])
                query_prompt = self.service._create_query_prompt(
                    test_case['question'],
                    test_case['chunks'],
                    test_case['domain'],
                    QuestionType.FACTUAL
                )
                
                # Verify domain-specific content
                for keyword in test_case['expected_domain_keywords']:
                    assert keyword.lower() in system_prompt.lower() or keyword.lower() in query_prompt.lower()
    
    @pytest.mark.asyncio
    async def test_performance_with_large_context(self):
        """Test performance with large context"""
        # Create large context
        large_context = [
            {
                'content': f'This is chunk {i} with substantial content about policy terms and conditions. ' * 20,
                'metadata': {'source': f'doc{i}.pdf', 'page': i % 10 + 1},
                'similarity_score': 0.9 - (i * 0.01)
            }
            for i in range(100)
        ]
        
        question = "What are the main policy terms?"
        
        with patch('openai.ChatCompletion.acreate') as mock_openai, \
             patch('app.services.llm_service.token_monitor') as mock_token_monitor, \
             patch('app.services.llm_service.cache_service') as mock_cache:
            
            # Mock dependencies
            mock_cache.get_llm_response.return_value = None
            mock_cache.generate_context_hash.return_value = "context_hash"
            
            mock_token_monitor.estimate_tokens.return_value = 2000
            mock_token_monitor.check_budget.return_value = (True, "Budget OK")
            mock_token_monitor.record_usage.return_value = None
            
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = """ANSWER: The main policy terms include coverage limits, deductibles, and exclusions.
CONFIDENCE: Medium
REASONING: Based on analysis of multiple policy sections."""
            mock_response.usage.prompt_tokens = 2000
            mock_response.usage.completion_tokens = 100
            mock_response.usage.total_tokens = 2100
            mock_openai.return_value = mock_response
            
            import time
            start_time = time.time()
            result = await self.service.process_query(question, large_context)
            end_time = time.time()
            
            processing_time = end_time - start_time
            
            # Verify processing completed efficiently
            assert processing_time < 10.0  # Should complete within 10 seconds
            assert result['answer'] is not None
            assert len(result['answer']) > 0
            
            # Verify context was optimized (should not use all 100 chunks)
            call_args = mock_openai.call_args
            prompt_content = call_args[1]['messages'][-1]['content']
            chunk_count = prompt_content.count('Chunk ')
            assert chunk_count < 100  # Should have optimized context


if __name__ == "__main__":
    pytest.main([__file__, "-v"])