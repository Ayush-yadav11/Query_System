"""
Tests for enhanced response parsing functionality in LLM service
"""

import pytest
from app.services.llm_service import LLMService, DocumentDomain, QuestionType


class TestEnhancedResponseParsing:
    """Test cases for enhanced response parsing"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.llm_service = LLMService()
        
        # Sample context chunks for testing
        self.sample_chunks = [
            {
                'content': 'Section 3.1 of this insurance policy covers collision damage. The deductible is $500.',
                'metadata': {'source': 'policy.pdf', 'page': 1},
                'similarity_score': 0.9
            },
            {
                'content': 'Article 2.5 states that coverage applies to comprehensive damage with certain exclusions.',
                'metadata': {'source': 'policy.pdf', 'page': 2},
                'similarity_score': 0.8
            }
        ]
    
    def test_extract_clause_references_sections(self):
        """Test extraction of section references"""
        text = "Based on Section 3.1 and sec. 4.2, the policy covers damage."
        
        references = self.llm_service.extract_clause_references(text)
        
        assert len(references) == 2
        assert references[0]['type'] == 'section'
        assert references[0]['number'] == '3.1'
        assert references[1]['type'] == 'section'
        assert references[1]['number'] == '4.2'
    
    def test_extract_clause_references_articles(self):
        """Test extraction of article references"""
        text = "Article 2.5 and art. 3.1 provide coverage details."
        
        references = self.llm_service.extract_clause_references(text)
        
        assert len(references) == 2
        assert references[0]['type'] == 'article'
        assert references[0]['number'] == '2.5'
        assert references[1]['type'] == 'article'
        assert references[1]['number'] == '3.1'
    
    def test_extract_clause_references_mixed(self):
        """Test extraction of mixed reference types"""
        text = "Section 3.1, Article 2.5, and Clause 4.3 all apply. See page 15."
        
        references = self.llm_service.extract_clause_references(text)
        
        assert len(references) == 4
        types = [ref['type'] for ref in references]
        assert 'section' in types
        assert 'article' in types
        assert 'clause' in types
        assert 'page' in types
    
    def test_extract_clause_references_no_duplicates(self):
        """Test that duplicate references are not included"""
        text = "Section 3.1 applies here. As mentioned, Section 3.1 is relevant."
        
        references = self.llm_service.extract_clause_references(text)
        
        assert len(references) == 1
        assert references[0]['type'] == 'section'
        assert references[0]['number'] == '3.1'
    
    def test_validate_clause_references_found_in_context(self):
        """Test validation of clause references found in context"""
        references = [
            {'type': 'section', 'number': '3.1', 'full_text': 'section 3.1', 'start_pos': 0, 'end_pos': 11}
        ]
        
        validated = self.llm_service.validate_clause_references(references, self.sample_chunks)
        
        assert len(validated) == 1
        assert validated[0]['found_in_context'] is True
        assert validated[0]['confidence'] > 0.5
    
    def test_validate_clause_references_not_found(self):
        """Test validation of clause references not found in context"""
        references = [
            {'type': 'section', 'number': '99.9', 'full_text': 'section 99.9', 'start_pos': 0, 'end_pos': 12}
        ]
        
        validated = self.llm_service.validate_clause_references(references, self.sample_chunks)
        
        assert len(validated) == 1
        assert validated[0]['found_in_context'] is False
        assert validated[0]['confidence'] < 0.5
    
    def test_calculate_response_confidence_factors_complete_response(self):
        """Test confidence factor calculation for complete response"""
        parsed_response = {
            'answer': 'This is a detailed answer with comprehensive information about the policy coverage.',
            'reasoning': 'Based on the document analysis, according to the policy terms, evidence suggests coverage applies.',
            'clause_references': ['Section 3.1', 'Article 2.5'],
            'additional_fields': {'coverage_implications': 'Full coverage applies'}
        }
        
        factors = self.llm_service.calculate_response_confidence_factors(
            parsed_response, self.sample_chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL
        )
        
        assert 'answer_completeness' in factors
        assert 'reasoning_quality' in factors
        assert 'clause_reference_validity' in factors
        assert 'domain_relevance' in factors
        assert 'question_type_alignment' in factors
        assert 'context_utilization' in factors
        
        # Should have high scores for complete response
        assert factors['answer_completeness'] >= 0.7
        assert factors['reasoning_quality'] >= 0.7
    
    def test_calculate_response_confidence_factors_incomplete_response(self):
        """Test confidence factor calculation for incomplete response"""
        parsed_response = {
            'answer': 'Brief answer',
            'reasoning': '',
            'clause_references': [],
            'additional_fields': {}
        }
        
        factors = self.llm_service.calculate_response_confidence_factors(
            parsed_response, self.sample_chunks, DocumentDomain.INSURANCE, QuestionType.FACTUAL
        )
        
        # Should have lower scores for incomplete response
        assert factors['answer_completeness'] < 0.7
        assert factors['reasoning_quality'] <= 0.5
    
    def test_domain_keywords_insurance(self):
        """Test domain keyword extraction for insurance"""
        keywords = self.llm_service._get_domain_keywords(DocumentDomain.INSURANCE)
        
        assert 'policy' in keywords
        assert 'coverage' in keywords
        assert 'premium' in keywords
        assert 'deductible' in keywords
    
    def test_domain_keywords_legal(self):
        """Test domain keyword extraction for legal"""
        keywords = self.llm_service._get_domain_keywords(DocumentDomain.LEGAL)
        
        assert 'contract' in keywords
        assert 'agreement' in keywords
        assert 'clause' in keywords
        assert 'liability' in keywords
    
    def test_question_type_alignment_factual(self):
        """Test question type alignment assessment for factual questions"""
        parsed_response = {
            'answer': 'The premium is $500 per year, effective from 2024.',
            'reasoning': 'Based on policy terms'
        }
        
        alignment = self.llm_service._assess_question_type_alignment(
            QuestionType.FACTUAL, parsed_response
        )
        
        assert alignment > 0.7  # Should be boosted by specific facts
    
    def test_question_type_alignment_procedural(self):
        """Test question type alignment assessment for procedural questions"""
        parsed_response = {
            'answer': 'First, complete the form. Then, submit the documents. Next, wait for processing.',
            'reasoning': 'The process involves multiple steps'
        }
        
        alignment = self.llm_service._assess_question_type_alignment(
            QuestionType.PROCEDURAL, parsed_response
        )
        
        assert alignment > 0.7  # Should be boosted by step-by-step language
    
    def test_question_type_alignment_definition(self):
        """Test question type alignment assessment for definition questions"""
        parsed_response = {
            'answer': 'Comprehensive coverage is defined as protection against various types of damage.',
            'reasoning': 'The term refers to broad protection'
        }
        
        alignment = self.llm_service._assess_question_type_alignment(
            QuestionType.DEFINITION, parsed_response
        )
        
        assert alignment > 0.7  # Should be boosted by definitional language
    
    def test_context_utilization_high(self):
        """Test context utilization assessment with high utilization"""
        parsed_response = {
            'answer': 'Section 3.1 of this insurance policy covers collision damage with $500 deductible.',
            'reasoning': 'Article 2.5 states coverage applies to comprehensive damage with exclusions.'
        }
        
        utilization = self.llm_service._assess_context_utilization(
            parsed_response, self.sample_chunks
        )
        
        assert utilization >= 0.7  # Should be high due to content overlap
    
    def test_context_utilization_low(self):
        """Test context utilization assessment with low utilization"""
        parsed_response = {
            'answer': 'This is a generic answer with no specific references.',
            'reasoning': 'General reasoning without context.'
        }
        
        utilization = self.llm_service._assess_context_utilization(
            parsed_response, self.sample_chunks
        )
        
        assert utilization < 0.7  # Should be low due to no content overlap
    
    def test_generate_enhanced_response_metadata(self):
        """Test generation of enhanced response metadata"""
        parsed_response = {
            'answer': 'Section 3.1 covers collision damage with $500 deductible.',
            'reasoning': 'Based on policy analysis, according to the document terms.',
            'clause_references': ['Section 3.1'],
            'additional_fields': {'coverage_implications': 'Full coverage applies'}
        }
        
        metadata = self.llm_service.generate_enhanced_response_metadata(
            parsed_response, self.sample_chunks, DocumentDomain.INSURANCE, 
            QuestionType.FACTUAL, 5.0
        )
        
        # Check all required metadata sections
        assert 'confidence_factors' in metadata
        assert 'overall_confidence' in metadata
        assert 'clause_references' in metadata
        assert 'quality_assessment' in metadata
        assert 'response_analysis' in metadata
        assert 'validation_flags' in metadata
        
        # Check clause references section
        clause_refs = metadata['clause_references']
        assert 'extracted' in clause_refs
        assert 'validated' in clause_refs
        assert 'total_found' in clause_refs
        assert 'total_validated' in clause_refs
        
        # Check quality assessment
        quality = metadata['quality_assessment']
        assert 'grade' in quality
        assert 'score' in quality
        assert 'strengths' in quality
        assert 'weaknesses' in quality
        assert 'recommendations' in quality
        
        # Check validation flags
        flags = metadata['validation_flags']
        assert 'has_reasoning' in flags
        assert 'has_clause_references' in flags
        assert 'adequate_length' in flags
        assert 'domain_specific' in flags
        assert 'context_utilized' in flags
        assert 'needs_review' in flags
    
    def test_response_quality_assessment_high_quality(self):
        """Test response quality assessment for high quality response"""
        parsed_response = {
            'answer': 'Comprehensive answer with detailed information and specific references.',
            'reasoning': 'Thorough reasoning based on document analysis with multiple factors considered.',
            'clause_references': ['Section 3.1', 'Article 2.5']
        }
        
        confidence_factors = {
            'answer_completeness': 0.9,
            'reasoning_quality': 0.9,
            'clause_reference_validity': 0.8,
            'domain_relevance': 0.8,
            'question_type_alignment': 0.8,
            'context_utilization': 0.9
        }
        
        overall_confidence = sum(confidence_factors.values()) / len(confidence_factors)
        
        quality = self.llm_service._assess_response_quality(
            parsed_response, confidence_factors, overall_confidence
        )
        
        assert quality['grade'] in ['A', 'B']
        assert quality['score'] >= 0.8
        assert len(quality['strengths']) > len(quality['weaknesses'])
    
    def test_response_quality_assessment_low_quality(self):
        """Test response quality assessment for low quality response"""
        parsed_response = {
            'answer': 'Brief answer',
            'reasoning': '',
            'clause_references': []
        }
        
        confidence_factors = {
            'answer_completeness': 0.4,
            'reasoning_quality': 0.3,
            'clause_reference_validity': 0.3,
            'domain_relevance': 0.4,
            'question_type_alignment': 0.5,
            'context_utilization': 0.3
        }
        
        overall_confidence = sum(confidence_factors.values()) / len(confidence_factors)
        
        quality = self.llm_service._assess_response_quality(
            parsed_response, confidence_factors, overall_confidence
        )
        
        assert quality['grade'] in ['D', 'F']
        assert quality['score'] < 0.6
        assert len(quality['weaknesses']) > len(quality['strengths'])
        assert len(quality['recommendations']) > 0
    
    def test_validation_flags_generation(self):
        """Test generation of validation flags"""
        parsed_response = {
            'answer': 'Detailed answer with comprehensive information.',
            'reasoning': 'Thorough reasoning provided.',
            'clause_references': ['Section 3.1'],
            'additional_fields': {'coverage_implications': 'Test'}
        }
        
        confidence_factors = {
            'overall_confidence': 0.85,
            'context_utilization': 0.7
        }
        
        flags = self.llm_service._generate_validation_flags(
            parsed_response, confidence_factors
        )
        
        assert flags['high_confidence'] is True
        assert flags['has_reasoning'] is True
        assert flags['has_clause_references'] is True
        assert flags['adequate_length'] is True
        assert flags['domain_specific'] is True
        assert flags['context_utilized'] is True
        assert flags['needs_review'] is False
    
    def test_quality_recommendations_generation(self):
        """Test generation of quality recommendations"""
        weaknesses = ['answer_completeness', 'reasoning_quality', 'clause_reference_validity']
        
        recommendations = self.llm_service._generate_quality_recommendations(weaknesses)
        
        assert len(recommendations) == 3
        assert any('detailed answers' in rec for rec in recommendations)
        assert any('reasoning explanation' in rec for rec in recommendations)
        assert any('clause references' in rec for rec in recommendations)


if __name__ == "__main__":
    pytest.main([__file__])