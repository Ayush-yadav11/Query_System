"""
Integration test for enhanced LLM service functionality
"""

import pytest
from app.services.llm_service import LLMService, DocumentDomain, QuestionType


def test_llm_service_initialization():
    """Test that LLM service initializes correctly with enhanced features"""
    llm_service = LLMService()
    
    # Check that prompt templates are initialized
    assert hasattr(llm_service, 'prompt_templates')
    assert len(llm_service.prompt_templates) == 5  # 5 domains
    
    # Check that question patterns are initialized
    assert hasattr(llm_service, 'question_patterns')
    assert len(llm_service.question_patterns) == 7  # 7 question types
    
    # Test domain detection
    chunks = [{'content': 'This insurance policy covers damage. The premium is calculated based on risk assessment and coverage terms.', 'metadata': {}}]
    domain = llm_service.detect_document_domain(chunks)
    assert domain == DocumentDomain.INSURANCE
    
    # Test question classification
    question_type = llm_service.classify_question_type("What is the deductible amount?")
    assert question_type == QuestionType.FACTUAL


def test_prompt_generation():
    """Test enhanced prompt generation"""
    llm_service = LLMService()
    
    chunks = [
        {
            'content': 'Section 3.1 covers collision damage with $500 deductible',
            'metadata': {'source': 'policy.pdf'},
            'similarity_score': 0.9
        }
    ]
    
    # Test system prompt generation
    system_prompt = llm_service._create_system_prompt(DocumentDomain.INSURANCE)
    assert 'insurance' in system_prompt.lower()
    assert 'policy' in system_prompt.lower()
    
    # Test query prompt generation
    query_prompt = llm_service._create_query_prompt(
        "What is covered?", chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL
    )
    assert "DOCUMENT DOMAIN: Insurance" in query_prompt
    assert "QUESTION TYPE: Factual" in query_prompt
    assert "Relevance: 0.900" in query_prompt


def test_response_parsing():
    """Test enhanced response parsing"""
    llm_service = LLMService()
    
    response = """ANSWER: Section 3.1 covers collision damage with $500 deductible.
CONFIDENCE: High
REASONING: Based on policy document analysis and specific clause references.
CLAUSE_REFERENCES: Section 3.1, Article 2.5
COVERAGE_IMPLICATIONS: Full coverage applies with deductible"""
    
    parsed = llm_service._parse_llm_response(response, DocumentDomain.INSURANCE)
    
    assert parsed['answer'] == "Section 3.1 covers collision damage with $500 deductible."
    assert parsed['confidence'] == "High"
    assert 'Section 3.1' in parsed['clause_references']
    assert 'Article 2.5' in parsed['clause_references']
    assert 'coverage_implications' in parsed['additional_fields']


def test_clause_reference_extraction():
    """Test clause reference extraction and validation"""
    llm_service = LLMService()
    
    text = "Based on Section 3.1 and Article 2.5, coverage applies. See page 15."
    references = llm_service.extract_clause_references(text)
    
    assert len(references) == 3
    assert references[0]['type'] == 'section'
    assert references[0]['number'] == '3.1'
    assert references[1]['type'] == 'article'
    assert references[1]['number'] == '2.5'
    assert references[2]['type'] == 'page'
    assert references[2]['number'] == '15'


def test_confidence_calculation():
    """Test enhanced confidence calculation"""
    llm_service = LLMService()
    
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
    
    factors = llm_service.calculate_response_confidence_factors(
        parsed_response, chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL
    )
    
    assert 'answer_completeness' in factors
    assert 'reasoning_quality' in factors
    assert 'clause_reference_validity' in factors
    assert 'domain_relevance' in factors
    assert 'question_type_alignment' in factors
    assert 'context_utilization' in factors
    
    # Should have good scores for complete response
    assert factors['answer_completeness'] >= 0.7
    assert factors['reasoning_quality'] >= 0.7


def test_metadata_generation():
    """Test enhanced metadata generation"""
    llm_service = LLMService()
    
    parsed_response = {
        'answer': 'Section 3.1 covers collision damage with $500 deductible.',
        'reasoning': 'Based on policy analysis and document terms.',
        'clause_references': ['Section 3.1'],
        'additional_fields': {'coverage_implications': 'Full coverage applies'}
    }
    
    chunks = [
        {'content': 'Section 3.1 covers collision damage', 'metadata': {}}
    ]
    
    metadata = llm_service.generate_enhanced_response_metadata(
        parsed_response, chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL, 5.0
    )
    
    # Check all required metadata sections
    assert 'confidence_factors' in metadata
    assert 'overall_confidence' in metadata
    assert 'clause_references' in metadata
    assert 'quality_assessment' in metadata
    assert 'response_analysis' in metadata
    assert 'validation_flags' in metadata
    
    # Check clause references processing
    clause_refs = metadata['clause_references']
    assert clause_refs['total_found'] >= 1
    assert clause_refs['total_validated'] >= 1
    
    # Check quality assessment
    quality = metadata['quality_assessment']
    assert quality['grade'] in ['A', 'B', 'C', 'D', 'F']
    assert 0 <= quality['score'] <= 1
    
    # Check validation flags
    flags = metadata['validation_flags']
    assert isinstance(flags['has_reasoning'], bool)
    assert isinstance(flags['has_clause_references'], bool)
    assert isinstance(flags['adequate_length'], bool)


if __name__ == "__main__":
    pytest.main([__file__])