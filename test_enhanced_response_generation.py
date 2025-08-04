"""
Tests for enhanced response generation functionality
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any

from app.services.response_formatter import response_formatter, ResponseFormatter
from app.services.response_optimizer import response_optimizer, ResponseOptimizer, OptimizationStrategy
from app.services.llm_service import llm_service, DocumentDomain, QuestionType
from app.models.schemas import (
    EnhancedAnswer,
    SourceAttribution,
    ClauseReference,
    ConfidenceIndicators,
    ReasoningExplanation,
    TokenUsageInfo
)

class TestResponseFormatter:
    """Test cases for response formatter"""
    
    @pytest.fixture
    def sample_context_chunks(self):
        """Sample context chunks for testing"""
        return [
            {
                "chunk_id": "chunk_1",
                "content": "Section 3.1: The policy covers medical expenses up to $50,000 per incident. This includes emergency room visits, hospital stays, and prescription medications.",
                "similarity_score": 0.95,
                "metadata": {
                    "page": 5,
                    "section": "3.1",
                    "document_type": "insurance_policy"
                }
            },
            {
                "chunk_id": "chunk_2", 
                "content": "Article 4.2: Deductibles apply to all claims. The standard deductible is $500 for in-network providers and $1,000 for out-of-network providers.",
                "similarity_score": 0.87,
                "metadata": {
                    "page": 7,
                    "section": "4.2",
                    "document_type": "insurance_policy"
                }
            }
        ]
    
    @pytest.fixture
    def sample_llm_response(self):
        """Sample structured LLM response"""
        return """ANSWER: The policy covers medical expenses up to $50,000 per incident, including emergency room visits, hospital stays, and prescription medications. A deductible applies to all claims.

CONFIDENCE: High

REASONING: Based on Section 3.1 of the policy document, the coverage limit is clearly stated as $50,000 per incident. The coverage includes the specific medical services mentioned in the question. Section 4.2 provides information about deductibles that apply to claims.

CLAUSE_REFERENCES: Section 3.1 (coverage limits), Article 4.2 (deductible requirements)

COVERAGE_IMPLICATIONS: This coverage provides comprehensive medical expense protection with reasonable limits for most medical emergencies and treatments."""
    
    @pytest.fixture
    def sample_token_usage(self):
        """Sample token usage information"""
        return TokenUsageInfo(
            prompt_tokens=150,
            completion_tokens=75,
            total_tokens=225,
            estimated_cost=0.0045,
            model="gpt-4-turbo",
            operation_type="chat_completion"
        )
    
    @pytest.mark.asyncio
    async def test_format_enhanced_answer_basic(self, sample_context_chunks, sample_llm_response, sample_token_usage):
        """Test basic enhanced answer formatting"""
        question = "What medical expenses are covered by the policy?"
        processing_metadata = {"processing_time": 1.5, "domain": "insurance"}
        
        enhanced_answer = await response_formatter.format_enhanced_answer(
            question=question,
            raw_llm_response=sample_llm_response,
            context_chunks=sample_context_chunks,
            processing_metadata=processing_metadata,
            token_usage=sample_token_usage
        )
        
        # Verify basic structure
        assert isinstance(enhanced_answer, EnhancedAnswer)
        assert enhanced_answer.question == question
        assert len(enhanced_answer.answer) > 0
        assert enhanced_answer.token_usage == sample_token_usage
        
        # Verify confidence indicators
        assert isinstance(enhanced_answer.confidence_indicators, ConfidenceIndicators)
        assert 0.0 <= enhanced_answer.confidence_indicators.overall_confidence <= 1.0
        assert len(enhanced_answer.confidence_indicators.confidence_explanation) > 0
        
        # Verify source attribution
        assert len(enhanced_answer.source_attribution) > 0
        for attribution in enhanced_answer.source_attribution:
            assert isinstance(attribution, SourceAttribution)
            assert len(attribution.content_excerpt) > 0
            assert 0.0 <= attribution.relevance_score <= 1.0
        
        # Verify reasoning explanation
        assert isinstance(enhanced_answer.reasoning_explanation, ReasoningExplanation)
        assert len(enhanced_answer.reasoning_explanation.analysis_steps) > 0
        
        # Verify clause references
        assert len(enhanced_answer.clause_references) > 0
        for clause_ref in enhanced_answer.clause_references:
            assert isinstance(clause_ref, ClauseReference)
            assert len(clause_ref.clause_id) > 0
        
        # Verify quality score
        assert 0.0 <= enhanced_answer.answer_quality_score <= 1.0
    
    @pytest.mark.asyncio
    async def test_parse_structured_response(self, sample_llm_response):
        """Test parsing of structured LLM response"""
        formatter = ResponseFormatter()
        parsed = formatter._parse_structured_response(sample_llm_response)
        
        assert "answer" in parsed
        assert "confidence" in parsed
        assert "reasoning" in parsed
        assert "clause_references" in parsed
        
        assert "medical expenses up to $50,000" in parsed["answer"]
        assert parsed["confidence"].lower() == "high"
        assert "Section 3.1" in parsed["reasoning"]
        assert "Section 3.1" in parsed["clause_references"]
    
    def test_confidence_mapping(self):
        """Test confidence text to score mapping"""
        formatter = ResponseFormatter()
        
        # Test high confidence
        assert formatter._map_confidence_text_to_score("high confidence") == 0.9
        assert formatter._map_confidence_text_to_score("very confident") == 0.9
        
        # Test medium confidence
        assert formatter._map_confidence_text_to_score("medium confidence") == 0.7
        assert formatter._map_confidence_text_to_score("moderately confident") == 0.7
        
        # Test low confidence
        assert formatter._map_confidence_text_to_score("low confidence") == 0.4
        assert formatter._map_confidence_text_to_score("uncertain") == 0.4
        
        # Test default
        assert formatter._map_confidence_text_to_score("unknown") == 0.7
    
    def test_extract_clause_references(self, sample_context_chunks):
        """Test clause reference extraction"""
        formatter = ResponseFormatter()
        
        parsed_response = {
            "clause_references": "Section 3.1, Article 4.2, Paragraph 5.3"
        }
        answer = "According to Section 3.1 and Article 4.2, the policy provides coverage."
        
        clause_refs = formatter._extract_clause_references(
            parsed_response, answer, sample_context_chunks
        )
        
        assert len(clause_refs) > 0
        
        # Check for section references
        section_refs = [ref for ref in clause_refs if ref.clause_type == "section"]
        assert len(section_refs) > 0
        
        # Check for article references
        article_refs = [ref for ref in clause_refs if ref.clause_type == "article"]
        assert len(article_refs) > 0
    
    @pytest.mark.asyncio
    async def test_fallback_enhanced_answer(self, sample_context_chunks, sample_token_usage):
        """Test fallback enhanced answer creation"""
        formatter = ResponseFormatter()
        
        question = "Test question"
        raw_response = "Test answer"
        processing_metadata = {"processing_time": 1.0}
        
        fallback_answer = formatter._create_fallback_enhanced_answer(
            question, raw_response, sample_context_chunks, processing_metadata, sample_token_usage
        )
        
        assert isinstance(fallback_answer, EnhancedAnswer)
        assert fallback_answer.question == question
        assert fallback_answer.answer == raw_response
        assert fallback_answer.processing_metadata["fallback_used"] == True
        assert len(fallback_answer.source_attribution) <= 3  # Limited to top 3

class TestResponseOptimizer:
    """Test cases for response optimizer"""
    
    @pytest.fixture
    def sample_enhanced_answer(self):
        """Sample enhanced answer for testing"""
        return EnhancedAnswer(
            question="What is the coverage limit for medical expenses?",
            answer="The policy covers medical expenses up to $50,000 per incident. This includes emergency room visits, hospital stays, and prescription medications. A deductible applies to all claims.",
            confidence_indicators=ConfidenceIndicators(
                overall_confidence=0.9,
                source_quality=0.85,
                answer_completeness=0.8,
                reasoning_clarity=0.9,
                factual_consistency=0.85,
                confidence_explanation="High confidence based on clear policy language"
            ),
            source_attribution=[
                SourceAttribution(
                    chunk_id="chunk_1",
                    content_excerpt="The policy covers medical expenses up to $50,000 per incident",
                    document_section="Section 3.1",
                    relevance_score=0.95,
                    metadata={"page": 5}
                )
            ],
            reasoning_explanation=ReasoningExplanation(
                analysis_steps=["Identified coverage limit", "Confirmed included services"],
                key_factors=["Policy language", "Coverage scope"],
                assumptions_made=[],
                alternative_interpretations=[],
                limitations=[]
            ),
            clause_references=[
                ClauseReference(
                    clause_id="section_3.1",
                    clause_text="The policy covers medical expenses up to $50,000 per incident",
                    clause_type="section",
                    section_reference="Section 3.1",
                    relevance_explanation="Defines coverage limit"
                )
            ],
            answer_quality_score=0.85,
            processing_metadata={"processing_time": 1.5}
        )
    
    def test_assess_question_complexity(self):
        """Test question complexity assessment"""
        optimizer = ResponseOptimizer()
        
        # Simple questions
        simple_q = "What is the deductible?"
        assert optimizer._assess_question_complexity(simple_q) in ["simple", "moderate"]
        
        # Complex questions
        complex_q = "Compare the coverage options and analyze the cost-benefit implications"
        complexity = optimizer._assess_question_complexity(complex_q)
        assert complexity in ["complex", "very_complex"]
        
        # Procedural questions
        procedural_q = "How to file a claim for medical expenses?"
        assert optimizer._assess_question_complexity(procedural_q) in ["moderate", "complex"]
    
    @pytest.mark.asyncio
    async def test_optimize_response_length(self, sample_enhanced_answer):
        """Test response length optimization"""
        # Test length-based optimization
        optimized = await response_optimizer.optimize_response_length(
            sample_enhanced_answer,
            OptimizationStrategy.LENGTH_BASED
        )
        
        assert isinstance(optimized, EnhancedAnswer)
        assert "optimization" in optimized.processing_metadata
        
        optimization_metadata = optimized.processing_metadata["optimization"]
        assert "original_length" in optimization_metadata
        assert "optimized_length" in optimization_metadata
        assert "complexity_level" in optimization_metadata
    
    @pytest.mark.asyncio
    async def test_validate_answer_quality(self, sample_enhanced_answer):
        """Test answer quality validation"""
        context_chunks = [
            {
                "chunk_id": "chunk_1",
                "content": "The policy covers medical expenses up to $50,000 per incident",
                "similarity_score": 0.95
            }
        ]
        
        quality_metrics = await response_optimizer.validate_answer_quality(
            sample_enhanced_answer,
            context_chunks
        )
        
        assert 0.0 <= quality_metrics.accuracy_score <= 1.0
        assert 0.0 <= quality_metrics.completeness_score <= 1.0
        assert 0.0 <= quality_metrics.clarity_score <= 1.0
        assert 0.0 <= quality_metrics.relevance_score <= 1.0
        assert 0.0 <= quality_metrics.consistency_score <= 1.0
        assert 0.0 <= quality_metrics.overall_score <= 1.0
        assert len(quality_metrics.improvement_suggestions) > 0
    
    @pytest.mark.asyncio
    async def test_check_answer_consistency(self, sample_enhanced_answer):
        """Test answer consistency checking"""
        # Create similar answers
        answer1 = sample_enhanced_answer
        answer2 = EnhancedAnswer(
            question="What are the medical expense coverage limits?",  # Similar question
            answer="Medical expenses are covered up to $50,000 per incident",  # Similar answer
            confidence_indicators=answer1.confidence_indicators,
            source_attribution=answer1.source_attribution,
            reasoning_explanation=answer1.reasoning_explanation,
            clause_references=answer1.clause_references,
            answer_quality_score=0.8,
            processing_metadata={}
        )
        
        consistency_check = await response_optimizer.check_answer_consistency([answer1, answer2])
        
        assert hasattr(consistency_check, 'is_consistent')
        assert hasattr(consistency_check, 'consistency_score')
        assert hasattr(consistency_check, 'conflicting_answers')
        assert hasattr(consistency_check, 'consistency_explanation')
        assert 0.0 <= consistency_check.consistency_score <= 1.0
    
    def test_optimize_by_length(self):
        """Test length-based optimization"""
        optimizer = ResponseOptimizer()
        
        # Test truncation of long answer
        long_answer = "This is a very long answer that exceeds the target length. " * 20
        target_range = (50, 200)
        
        optimized = optimizer._optimize_by_length(long_answer, target_range)
        assert len(optimized) <= target_range[1]
        
        # Test short answer (should remain unchanged)
        short_answer = "Short answer."
        optimized_short = optimizer._optimize_by_length(short_answer, target_range)
        assert optimized_short == short_answer
    
    def test_assess_accuracy(self):
        """Test accuracy assessment"""
        optimizer = ResponseOptimizer()
        
        answer = "The policy covers medical expenses up to $50,000"
        context_chunks = [
            {
                "content": "The policy covers medical expenses up to $50,000 per incident",
                "similarity_score": 0.9
            }
        ]
        
        accuracy = optimizer._assess_accuracy(answer, context_chunks)
        assert 0.0 <= accuracy <= 1.0
        assert accuracy > 0.5  # Should be reasonably high due to overlap

class TestLLMServiceEnhanced:
    """Test cases for enhanced LLM service functionality"""
    
    @pytest.fixture
    def sample_context_chunks(self):
        """Sample context chunks for testing"""
        return [
            {
                "chunk_id": "chunk_1",
                "content": "The insurance policy provides coverage for medical expenses",
                "similarity_score": 0.9,
                "metadata": {"page": 1, "section": "Coverage"}
            }
        ]
    
    @pytest.mark.asyncio
    async def test_process_query_with_enhanced_formatting(self, sample_context_chunks):
        """Test enhanced query processing"""
        question = "What does the policy cover?"
        
        # Mock the basic process_query method
        with patch.object(llm_service, 'process_query') as mock_process:
            mock_process.return_value = {
                "question": question,
                "answer": "The policy covers medical expenses",
                "confidence_score": 0.8,
                "processing_time": 1.0,
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                    "estimated_cost": 0.003,
                    "model": "gpt-4-turbo",
                    "operation_type": "chat_completion"
                },
                "raw_llm_response": "ANSWER: The policy covers medical expenses\nCONFIDENCE: High",
                "domain": "insurance",
                "question_type": "factual"
            }
            
            result = await llm_service.process_query_with_enhanced_formatting(
                question, sample_context_chunks
            )
            
            assert "enhanced_answer" in result
            assert "quality_metrics" in result
            assert "processing_time" in result
            assert "basic_result" in result
            
            if result["enhanced_answer"]:
                assert isinstance(result["enhanced_answer"], EnhancedAnswer)
    
    @pytest.mark.asyncio
    async def test_process_multiple_queries_with_consistency_check(self, sample_context_chunks):
        """Test multiple query processing with consistency check"""
        questions = [
            "What does the policy cover?",
            "What is covered by the insurance policy?"
        ]
        
        # Mock the enhanced formatting method
        with patch.object(llm_service, 'process_query_with_enhanced_formatting') as mock_enhanced:
            mock_enhanced.return_value = {
                "enhanced_answer": EnhancedAnswer(
                    question="Test question",
                    answer="Test answer",
                    confidence_indicators=ConfidenceIndicators(
                        overall_confidence=0.8,
                        source_quality=0.7,
                        answer_completeness=0.8,
                        reasoning_clarity=0.9,
                        factual_consistency=0.8,
                        confidence_explanation="Test explanation"
                    ),
                    source_attribution=[],
                    reasoning_explanation=ReasoningExplanation(
                        analysis_steps=["Step 1"],
                        key_factors=["Factor 1"],
                        assumptions_made=[],
                        alternative_interpretations=[],
                        limitations=[]
                    ),
                    clause_references=[],
                    answer_quality_score=0.8,
                    processing_metadata={}
                )
            }
            
            result = await llm_service.process_multiple_queries_with_consistency_check(
                questions, sample_context_chunks
            )
            
            assert "questions" in result
            assert "enhanced_answers" in result
            assert "consistency_check" in result
            assert "overall_quality" in result
            assert "processing_errors" in result
            assert "total_processing_time" in result
            assert "successful_answers" in result
            assert "failed_answers" in result
    
    def test_calculate_variance(self):
        """Test variance calculation"""
        values = [0.8, 0.9, 0.7, 0.85, 0.75]
        variance = llm_service._calculate_variance(values)
        
        assert variance >= 0.0
        assert isinstance(variance, float)
        
        # Test empty list
        empty_variance = llm_service._calculate_variance([])
        assert empty_variance == 0.0

class TestIntegration:
    """Integration tests for enhanced response generation"""
    
    @pytest.mark.asyncio
    async def test_end_to_end_enhanced_response(self):
        """Test end-to-end enhanced response generation"""
        question = "What is the coverage limit?"
        context_chunks = [
            {
                "chunk_id": "test_chunk",
                "content": "The policy provides coverage up to $100,000 per year for medical expenses.",
                "similarity_score": 0.95,
                "metadata": {"page": 1, "section": "Coverage Limits"}
            }
        ]
        
        # Mock external dependencies
        with patch('openai.ChatCompletion.acreate') as mock_openai:
            mock_openai.return_value = Mock(
                choices=[Mock(message=Mock(content="ANSWER: Coverage is up to $100,000 per year\nCONFIDENCE: High"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50, total_tokens=150)
            )
            
            # Test the complete flow
            result = await llm_service.process_query_with_enhanced_formatting(
                question, context_chunks
            )
            
            # Verify the result structure
            assert isinstance(result, dict)
            assert "enhanced_answer" in result or "error" in result
    
    @pytest.mark.asyncio
    async def test_error_handling_in_enhanced_processing(self):
        """Test error handling in enhanced processing"""
        question = "Test question"
        context_chunks = []
        
        # Mock a failure in basic processing
        with patch.object(llm_service, 'process_query') as mock_process:
            mock_process.side_effect = Exception("Test error")
            
            result = await llm_service.process_query_with_enhanced_formatting(
                question, context_chunks
            )
            
            # Should handle error gracefully
            assert "error" in result
            assert result["enhanced_answer"] is None

if __name__ == "__main__":
    # Run specific test
    pytest.main([__file__, "-v"])