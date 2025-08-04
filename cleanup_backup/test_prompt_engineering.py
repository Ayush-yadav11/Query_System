"""
Tests for enhanced prompt engineering functionality in LLM service
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from app.services.llm_service import LLMService, DocumentDomain, QuestionType


class TestPromptEngineering:
    """Test cases for prompt engineering enhancements"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.llm_service = LLMService()
        
        # Sample context chunks for testing
        self.sample_chunks = [
            {
                'content': 'This insurance policy covers damage to your vehicle in case of collision.',
                'metadata': {'source': 'policy.pdf', 'page': 1},
                'similarity_score': 0.9
            },
            {
                'content': 'The deductible amount is $500 for comprehensive coverage.',
                'metadata': {'source': 'policy.pdf', 'page': 2},
                'similarity_score': 0.8
            }
        ]
    
    def test_domain_detection_insurance(self):
        """Test domain detection for insurance documents"""
        insurance_chunks = [
            {
                'content': 'This insurance policy provides coverage for liability and collision damage. The premium is calculated based on risk assessment.',
                'metadata': {'source': 'insurance_policy.pdf'}
            }
        ]
        
        domain = self.llm_service.detect_document_domain(insurance_chunks)
        assert domain == DocumentDomain.INSURANCE
    
    def test_domain_detection_legal(self):
        """Test domain detection for legal documents"""
        legal_chunks = [
            {
                'content': 'This contract establishes the legal obligations of both parties. Any breach of contract will result in liability.',
                'metadata': {'source': 'contract.pdf'}
            }
        ]
        
        domain = self.llm_service.detect_document_domain(legal_chunks)
        assert domain == DocumentDomain.LEGAL
    
    def test_domain_detection_hr(self):
        """Test domain detection for HR documents"""
        hr_chunks = [
            {
                'content': 'Employee benefits include health insurance, vacation leave, and performance bonuses. All staff must complete training.',
                'metadata': {'source': 'employee_handbook.pdf'}
            }
        ]
        
        domain = self.llm_service.detect_document_domain(hr_chunks)
        assert domain == DocumentDomain.HR
    
    def test_domain_detection_compliance(self):
        """Test domain detection for compliance documents"""
        compliance_chunks = [
            {
                'content': 'Regulatory compliance requires adherence to audit standards and reporting requirements. Violations will result in enforcement action.',
                'metadata': {'source': 'compliance_manual.pdf'}
            }
        ]
        
        domain = self.llm_service.detect_document_domain(compliance_chunks)
        assert domain == DocumentDomain.COMPLIANCE
    
    def test_domain_detection_general(self):
        """Test domain detection fallback to general"""
        general_chunks = [
            {
                'content': 'This document contains general information about various topics.',
                'metadata': {'source': 'general_doc.pdf'}
            }
        ]
        
        domain = self.llm_service.detect_document_domain(general_chunks)
        assert domain == DocumentDomain.GENERAL
    
    def test_question_type_classification_factual(self):
        """Test question type classification for factual questions"""
        questions = [
            "What is the deductible amount?",
            "When does the policy expire?",
            "Who is the beneficiary?",
            "Where is the coverage valid?"
        ]
        
        for question in questions:
            question_type = self.llm_service.classify_question_type(question)
            assert question_type == QuestionType.FACTUAL
    
    def test_question_type_classification_procedural(self):
        """Test question type classification for procedural questions"""
        questions = [
            "How do I file a claim?",
            "What are the steps to cancel my policy?",
            "How can I update my information?"
        ]
        
        for question in questions:
            question_type = self.llm_service.classify_question_type(question)
            assert question_type == QuestionType.PROCEDURAL
    
    def test_question_type_classification_policy(self):
        """Test question type classification for policy questions"""
        questions = [
            "What is the policy regarding late payments?",
            "What are the restrictions on coverage?",
            "What rules for claim processing apply?"
        ]
        
        for question in questions:
            question_type = self.llm_service.classify_question_type(question)
            assert question_type == QuestionType.POLICY
    
    def test_question_type_classification_definition(self):
        """Test question type classification for definition questions"""
        questions = [
            "What does comprehensive coverage mean?",
            "Define deductible",
            "Explain what liability insurance is"
        ]
        
        for question in questions:
            question_type = self.llm_service.classify_question_type(question)
            assert question_type == QuestionType.DEFINITION
    
    def test_question_type_classification_calculation(self):
        """Test question type classification for calculation questions"""
        questions = [
            "How much will my premium cost?",
            "Calculate the total coverage amount",
            "How much is the fee for processing?"
        ]
        
        for question in questions:
            question_type = self.llm_service.classify_question_type(question)
            assert question_type == QuestionType.CALCULATION
    
    def test_system_prompt_generation_insurance(self):
        """Test system prompt generation for insurance domain"""
        prompt = self.llm_service._create_system_prompt(DocumentDomain.INSURANCE)
        
        assert "insurance" in prompt.lower()
        assert "policy" in prompt.lower()
        assert "coverage" in prompt.lower()
        assert "claims" in prompt.lower()
    
    def test_system_prompt_generation_legal(self):
        """Test system prompt generation for legal domain"""
        prompt = self.llm_service._create_system_prompt(DocumentDomain.LEGAL)
        
        assert "legal" in prompt.lower()
        assert "contract" in prompt.lower()
        assert "law" in prompt.lower()
        assert "obligation" in prompt.lower()
    
    def test_query_prompt_generation_with_domain(self):
        """Test query prompt generation with domain-specific formatting"""
        question = "What is covered under this policy?"
        
        prompt = self.llm_service._create_query_prompt(
            question, 
            self.sample_chunks, 
            DocumentDomain.INSURANCE, 
            QuestionType.FACTUAL
        )
        
        assert question in prompt
        assert "DOCUMENT DOMAIN: Insurance" in prompt
        assert "QUESTION TYPE: Factual" in prompt
        assert "Context Chunk 1" in prompt
        assert "Relevance:" in prompt
    
    def test_response_parsing_basic_fields(self):
        """Test response parsing for basic fields"""
        response = """ANSWER: This policy covers collision damage.
CONFIDENCE: High
REASONING: Based on the policy document section 3.1.
CLAUSE_REFERENCES: Section 3.1, Article 2"""
        
        parsed = self.llm_service._parse_llm_response(response, DocumentDomain.INSURANCE)
        
        assert parsed['answer'] == "This policy covers collision damage."
        assert parsed['confidence'] == "High"
        assert parsed['reasoning'] == "Based on the policy document section 3.1."
        assert "Section 3.1" in parsed['clause_references']
        assert "Article 2" in parsed['clause_references']
    
    def test_response_parsing_domain_specific_fields(self):
        """Test response parsing for domain-specific fields"""
        response = """ANSWER: Coverage applies to collision damage.
CONFIDENCE: High
REASONING: Policy clearly states coverage terms.
CLAUSE_REFERENCES: Section 3.1
COVERAGE_IMPLICATIONS: Full coverage with $500 deductible
REGULATORY_NOTES: Complies with state insurance requirements"""
        
        parsed = self.llm_service._parse_llm_response(response, DocumentDomain.INSURANCE)
        
        assert parsed['answer'] == "Coverage applies to collision damage."
        assert 'coverage_implications' in parsed['additional_fields']
        assert 'regulatory_notes' in parsed['additional_fields']
        assert parsed['additional_fields']['coverage_implications'] == "Full coverage with $500 deductible"
    
    def test_confidence_calculation_enhanced(self):
        """Test enhanced confidence calculation"""
        parsed_answer = {
            'answer': 'Detailed answer with specific information',
            'reasoning': 'Comprehensive reasoning with multiple factors considered and detailed analysis provided',
            'clause_references': ['Section 3.1', 'Article 2.5'],
            'additional_fields': {
                'coverage_implications': 'Full coverage applies',
                'regulatory_notes': 'Complies with regulations'
            }
        }
        
        confidence = self.llm_service._calculate_confidence_score_enhanced(
            'High', 3, 5.0, DocumentDomain.INSURANCE, QuestionType.FACTUAL, parsed_answer
        )
        
        assert 0.8 <= confidence <= 1.0  # Should be high confidence
    
    def test_confidence_factors_context_quality(self):
        """Test context quality factor calculation"""
        # Test with different numbers of chunks
        assert self.llm_service._calculate_context_quality_factor(5) == 1.0
        assert self.llm_service._calculate_context_quality_factor(3) == 0.9
        assert self.llm_service._calculate_context_quality_factor(1) == 0.7
        assert self.llm_service._calculate_context_quality_factor(0) == 0.3
    
    def test_confidence_factors_domain_specific(self):
        """Test domain-specific confidence factors"""
        parsed_answer = {
            'clause_references': ['Section 1', 'Section 2'],
            'additional_fields': {
                'coverage_implications': 'Test implications',
                'regulatory_notes': 'Test notes'
            }
        }
        
        factor = self.llm_service._calculate_domain_confidence_factor(
            DocumentDomain.INSURANCE, parsed_answer
        )
        
        assert factor > 0.8  # Should be boosted by domain-specific fields and clause references
    
    def test_confidence_factors_question_type(self):
        """Test question type confidence factors"""
        # Test factual question with numerical data
        parsed_answer = {
            'answer': 'The premium is $500 per year, effective from 2024.',
            'reasoning': 'Based on policy terms'
        }
        
        factor = self.llm_service._calculate_question_type_confidence_factor(
            QuestionType.FACTUAL, parsed_answer
        )
        
        assert factor > 0.8  # Should be boosted by presence of specific facts
    
    def test_confidence_factors_response_completeness(self):
        """Test response completeness factor calculation"""
        # Complete response
        complete_answer = {
            'answer': 'Detailed answer',
            'reasoning': 'Comprehensive reasoning with detailed analysis and multiple considerations that demonstrate thorough understanding',
            'clause_references': ['Section 1']
        }
        
        factor = self.llm_service._calculate_response_completeness_factor(complete_answer)
        assert factor >= 0.9
        
        # Incomplete response
        incomplete_answer = {
            'answer': 'Brief answer'
        }
        
        factor = self.llm_service._calculate_response_completeness_factor(incomplete_answer)
        assert factor < 0.8
    
    def test_confidence_factors_processing_time(self):
        """Test processing time factor calculation"""
        # Optimal time
        assert self.llm_service._calculate_processing_time_factor(5.0) == 1.0
        
        # Too quick
        assert self.llm_service._calculate_processing_time_factor(1.5) == 0.8
        
        # Too slow
        assert self.llm_service._calculate_processing_time_factor(25.0) == 0.7
        
        # Very quick
        assert self.llm_service._calculate_processing_time_factor(0.5) == 0.6
    
    def test_question_type_instructions_generation(self):
        """Test question type specific instructions"""
        factual_instructions = self.llm_service._get_question_type_instructions(QuestionType.FACTUAL)
        assert "factual" in factual_instructions.lower()
        assert "facts" in factual_instructions.lower()
        
        procedural_instructions = self.llm_service._get_question_type_instructions(QuestionType.PROCEDURAL)
        assert "steps" in procedural_instructions.lower()
        assert "process" in procedural_instructions.lower()
    
    @patch('openai.ChatCompletion.acreate')
    async def test_process_query_with_enhanced_prompting(self, mock_openai):
        """Test process_query with enhanced prompting features"""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = """ANSWER: This policy covers collision damage.
CONFIDENCE: High
REASONING: Based on policy section 3.1 which clearly states coverage terms.
CLAUSE_REFERENCES: Section 3.1, Article 2.5
COVERAGE_IMPLICATIONS: Full coverage with $500 deductible"""
        
        mock_response.usage.prompt_tokens = 100
        mock_response.usage.completion_tokens = 50
        mock_openai.return_value = mock_response
        
        # Test the enhanced process_query method
        result = await self.llm_service.process_query(
            "What is covered under this policy?",
            self.sample_chunks,
            DocumentDomain.INSURANCE,
            QuestionType.FACTUAL
        )
        
        # Verify enhanced features are included
        assert result['domain_detected'] == 'insurance'
        assert result['question_type_detected'] == 'factual'
        assert result['prompt_optimization']['domain_specific_prompt'] is True
        assert result['prompt_optimization']['question_type_adaptation'] is True
        assert 'additional_fields' in result
        assert 'coverage_implications' in result['additional_fields']


if __name__ == "__main__":
    pytest.main([__file__])