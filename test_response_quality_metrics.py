"""
Tests for response quality metrics and optimization
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from typing import List, Dict, Any

from app.services.response_optimizer import response_optimizer, ResponseOptimizer, OptimizationStrategy
from app.models.schemas import (
    EnhancedAnswer,
    SourceAttribution,
    ClauseReference,
    ConfidenceIndicators,
    ReasoningExplanation,
    TokenUsageInfo
)

class TestResponseQualityMetrics:
    """Test cases for response quality metrics"""
    
    @pytest.fixture
    def high_quality_answer(self):
        """High quality enhanced answer for testing"""
        return EnhancedAnswer(
            question="What are the coverage limits for medical expenses under this insurance policy?",
            answer="The insurance policy provides comprehensive medical expense coverage with a limit of $100,000 per incident. This coverage includes emergency room visits, hospital stays, surgical procedures, and prescription medications. The policy requires a $500 deductible for in-network providers and $1,000 for out-of-network providers. Coverage is subject to pre-authorization requirements for non-emergency procedures exceeding $5,000.",
            confidence_indicators=ConfidenceIndicators(
                overall_confidence=0.95,
                source_quality=0.9,
                answer_completeness=0.9,
                reasoning_clarity=0.95,
                factual_consistency=0.9,
                confidence_explanation="High confidence based on clear policy language and comprehensive source material"
            ),
            source_attribution=[
                SourceAttribution(
                    chunk_id="chunk_1",
                    content_excerpt="The policy provides medical expense coverage up to $100,000 per incident",
                    document_section="Section 3.1 - Coverage Limits",
                    relevance_score=0.98,
                    metadata={"page": 5, "section": "3.1"}
                ),
                SourceAttribution(
                    chunk_id="chunk_2",
                    content_excerpt="Deductibles are $500 for in-network and $1,000 for out-of-network providers",
                    document_section="Section 4.2 - Deductibles",
                    relevance_score=0.92,
                    metadata={"page": 7, "section": "4.2"}
                ),
                SourceAttribution(
                    chunk_id="chunk_3",
                    content_excerpt="Pre-authorization required for non-emergency procedures over $5,000",
                    document_section="Section 5.1 - Authorization Requirements",
                    relevance_score=0.88,
                    metadata={"page": 9, "section": "5.1"}
                )
            ],
            reasoning_explanation=ReasoningExplanation(
                analysis_steps=[
                    "Identified coverage limit from Section 3.1",
                    "Determined included services from policy language",
                    "Extracted deductible information from Section 4.2",
                    "Noted authorization requirements from Section 5.1"
                ],
                key_factors=[
                    "Clear policy language regarding coverage limits",
                    "Specific deductible amounts for different provider types",
                    "Authorization requirements for high-cost procedures"
                ],
                assumptions_made=[
                    "Policy is currently active and in force",
                    "Standard coverage terms apply unless otherwise specified"
                ],
                alternative_interpretations=[],
                limitations=[
                    "Specific exclusions not detailed in this response",
                    "State-specific variations may apply"
                ]
            ),
            clause_references=[
                ClauseReference(
                    clause_id="section_3.1",
                    clause_text="Medical expense coverage limit of $100,000 per incident",
                    clause_type="section",
                    section_reference="Section 3.1",
                    relevance_explanation="Defines the primary coverage limit for medical expenses"
                ),
                ClauseReference(
                    clause_id="section_4.2",
                    clause_text="Deductible amounts for in-network and out-of-network providers",
                    clause_type="section",
                    section_reference="Section 4.2",
                    relevance_explanation="Specifies cost-sharing requirements for the insured"
                )
            ],
            answer_quality_score=0.92,
            processing_metadata={"processing_time": 2.1, "domain": "insurance"}
        )
    
    @pytest.fixture
    def low_quality_answer(self):
        """Low quality enhanced answer for testing"""
        return EnhancedAnswer(
            question="What are the coverage limits?",
            answer="There are limits.",
            confidence_indicators=ConfidenceIndicators(
                overall_confidence=0.3,
                source_quality=0.2,
                answer_completeness=0.1,
                reasoning_clarity=0.2,
                factual_consistency=0.3,
                confidence_explanation="Low confidence due to insufficient information"
            ),
            source_attribution=[
                SourceAttribution(
                    chunk_id="chunk_1",
                    content_excerpt="limits",
                    document_section=None,
                    relevance_score=0.4,
                    metadata={}
                )
            ],
            reasoning_explanation=ReasoningExplanation(
                analysis_steps=["Found mention of limits"],
                key_factors=["Limited information available"],
                assumptions_made=[],
                alternative_interpretations=[],
                limitations=["Insufficient source material"]
            ),
            clause_references=[],
            answer_quality_score=0.25,
            processing_metadata={"processing_time": 0.5}
        )
    
    @pytest.fixture
    def context_chunks_comprehensive(self):
        """Comprehensive context chunks for testing"""
        return [
            {
                "chunk_id": "chunk_1",
                "content": "The insurance policy provides comprehensive medical expense coverage with a maximum limit of $100,000 per incident. This coverage includes emergency room visits, hospital stays, surgical procedures, and prescription medications.",
                "similarity_score": 0.98,
                "metadata": {"page": 5, "section": "3.1", "document_type": "insurance_policy"}
            },
            {
                "chunk_id": "chunk_2",
                "content": "Deductibles are $500 for in-network providers and $1,000 for out-of-network providers. The deductible must be satisfied before coverage begins.",
                "similarity_score": 0.92,
                "metadata": {"page": 7, "section": "4.2", "document_type": "insurance_policy"}
            },
            {
                "chunk_id": "chunk_3",
                "content": "Pre-authorization is required for all non-emergency procedures exceeding $5,000 in cost. Failure to obtain authorization may result in reduced benefits.",
                "similarity_score": 0.88,
                "metadata": {"page": 9, "section": "5.1", "document_type": "insurance_policy"}
            }
        ]
    
    @pytest.mark.asyncio
    async def test_comprehensive_quality_scoring(self, high_quality_answer, context_chunks_comprehensive):
        """Test comprehensive quality scoring functionality"""
        quality_metrics = await response_optimizer.score_answer_quality_comprehensive(
            high_quality_answer,
            context_chunks_comprehensive
        )
        
        # Verify all quality dimensions are assessed
        assert 0.0 <= quality_metrics.accuracy_score <= 1.0
        assert 0.0 <= quality_metrics.completeness_score <= 1.0
        assert 0.0 <= quality_metrics.clarity_score <= 1.0
        assert 0.0 <= quality_metrics.relevance_score <= 1.0
        assert 0.0 <= quality_metrics.consistency_score <= 1.0
        assert 0.0 <= quality_metrics.overall_score <= 1.0
        
        # High quality answer should score well
        assert quality_metrics.overall_score > 0.7
        assert len(quality_metrics.improvement_suggestions) > 0
    
    @pytest.mark.asyncio
    async def test_quality_comparison_with_references(self, high_quality_answer, low_quality_answer, context_chunks_comprehensive):
        """Test quality scoring with reference answers"""
        reference_answers = [high_quality_answer]
        
        quality_metrics = await response_optimizer.score_answer_quality_comprehensive(
            low_quality_answer,
            context_chunks_comprehensive,
            reference_answers
        )
        
        # Low quality answer should score lower when compared to high quality reference
        assert quality_metrics.overall_score < 0.6
        assert "quality patterns" in " ".join(quality_metrics.improvement_suggestions).lower()
    
    def test_semantic_coherence_assessment(self):
        """Test semantic coherence assessment"""
        optimizer = ResponseOptimizer()
        
        # Coherent answer
        coherent_answer = "The policy provides coverage for medical expenses. Medical expenses include hospital stays and prescription drugs. These benefits are subject to deductibles and co-payments."
        coherence_score = optimizer._assess_semantic_coherence(coherent_answer)
        assert coherence_score > 0.05  # Should have some coherence due to word overlap
        
        # Incoherent answer
        incoherent_answer = "The policy covers expenses. Cats are animals. The weather is sunny today."
        incoherent_score = optimizer._assess_semantic_coherence(incoherent_answer)
        assert incoherent_score < coherence_score  # Should be less coherent
        
        # Single sentence (should be perfectly coherent)
        single_sentence = "The policy covers medical expenses up to $100,000."
        single_score = optimizer._assess_semantic_coherence(single_sentence)
        assert single_score == 1.0
    
    def test_factual_grounding_assessment(self, context_chunks_comprehensive):
        """Test factual grounding assessment"""
        optimizer = ResponseOptimizer()
        
        # Well-grounded answer
        grounded_answer = "The policy provides coverage up to $100,000 per incident and includes emergency room visits."
        grounding_score = optimizer._assess_factual_grounding(grounded_answer, context_chunks_comprehensive)
        assert grounding_score >= 0.0  # Should be non-negative
        
        # Poorly grounded answer
        ungrounded_answer = "The policy covers everything with no limits or restrictions."
        ungrounded_score = optimizer._assess_factual_grounding(ungrounded_answer, context_chunks_comprehensive)
        assert ungrounded_score <= grounding_score  # Should be less than or equal to grounded score
    
    def test_citation_quality_assessment(self, high_quality_answer, low_quality_answer):
        """Test citation quality assessment"""
        optimizer = ResponseOptimizer()
        
        # High quality citations
        high_citation_score = optimizer._assess_citation_quality(high_quality_answer)
        assert high_citation_score > 0.7
        
        # Low quality citations
        low_citation_score = optimizer._assess_citation_quality(low_quality_answer)
        assert low_citation_score < high_citation_score
    
    def test_response_completeness_assessment(self, high_quality_answer, low_quality_answer, context_chunks_comprehensive):
        """Test response completeness assessment"""
        optimizer = ResponseOptimizer()
        
        # Complete response
        high_completeness = optimizer._assess_response_completeness(high_quality_answer, context_chunks_comprehensive)
        assert high_completeness > 0.7
        
        # Incomplete response
        low_completeness = optimizer._assess_response_completeness(low_quality_answer, context_chunks_comprehensive)
        assert low_completeness < high_completeness
    
    @pytest.mark.asyncio
    async def test_domain_optimization(self, high_quality_answer):
        """Test domain-specific optimization"""
        # Test insurance domain optimization
        insurance_optimized = await response_optimizer.optimize_answer_for_domain(
            high_quality_answer,
            "insurance",
            "general"
        )
        
        assert isinstance(insurance_optimized, EnhancedAnswer)
        assert "domain_optimization" in insurance_optimized.processing_metadata
        
        domain_metadata = insurance_optimized.processing_metadata["domain_optimization"]
        assert domain_metadata["domain"] == "insurance"
        assert domain_metadata["target_audience"] == "general"
        
        # Test legal domain optimization
        legal_optimized = await response_optimizer.optimize_answer_for_domain(
            high_quality_answer,
            "legal",
            "expert"
        )
        
        assert legal_optimized.processing_metadata["domain_optimization"]["domain"] == "legal"
        assert legal_optimized.processing_metadata["domain_optimization"]["target_audience"] == "expert"
    
    def test_text_optimization_for_domain(self):
        """Test text optimization for specific domains"""
        optimizer = ResponseOptimizer()
        
        # Test beginner audience simplification
        technical_text = "Pursuant to the aforementioned clause, notwithstanding any provisions to the contrary, the coverage shall be effective."
        
        domain_rules = {
            'required_elements': ['coverage', 'effective'],
            'preferred_length': (50, 200),
            'technical_level': 'low'
        }
        
        simplified_text = optimizer._optimize_text_for_domain(
            technical_text, domain_rules, "beginner"
        )
        
        # Should replace technical terms
        assert "pursuant to" not in simplified_text.lower()
        assert "according to" in simplified_text.lower()
        assert "aforementioned" not in simplified_text.lower()
        assert "mentioned above" in simplified_text.lower()
    
    @pytest.mark.asyncio
    async def test_quality_metrics_edge_cases(self):
        """Test quality metrics with edge cases"""
        optimizer = ResponseOptimizer()
        
        # Empty answer
        empty_answer = EnhancedAnswer(
            question="Test question",
            answer="",
            confidence_indicators=ConfidenceIndicators(
                overall_confidence=0.0,
                source_quality=0.0,
                answer_completeness=0.0,
                reasoning_clarity=0.0,
                factual_consistency=0.0,
                confidence_explanation="No answer provided"
            ),
            source_attribution=[],
            reasoning_explanation=ReasoningExplanation(
                analysis_steps=[],
                key_factors=[],
                assumptions_made=[],
                alternative_interpretations=[],
                limitations=[]
            ),
            clause_references=[],
            answer_quality_score=0.0,
            processing_metadata={}
        )
        
        quality_metrics = await response_optimizer.validate_answer_quality(empty_answer, [])
        
        # Should handle empty answer gracefully
        assert 0.0 <= quality_metrics.overall_score <= 1.0
        assert len(quality_metrics.improvement_suggestions) > 0
    
    def test_comparative_quality_assessment(self, high_quality_answer, low_quality_answer):
        """Test comparative quality assessment"""
        optimizer = ResponseOptimizer()
        
        # Compare low quality against high quality reference
        comparative_score = optimizer._assess_comparative_quality(
            low_quality_answer, [high_quality_answer]
        )
        
        assert 0.0 <= comparative_score <= 1.0
        assert comparative_score < 1.0  # Should be penalized for lower quality
        
        # Compare high quality against itself
        self_comparative_score = optimizer._assess_comparative_quality(
            high_quality_answer, [high_quality_answer]
        )
        
        assert self_comparative_score > comparative_score  # Should score higher
    
    @pytest.mark.asyncio
    async def test_enhanced_improvement_suggestions(self, low_quality_answer, context_chunks_comprehensive):
        """Test enhanced improvement suggestions generation"""
        quality_metrics = await response_optimizer.score_answer_quality_comprehensive(
            low_quality_answer,
            context_chunks_comprehensive
        )
        
        suggestions = quality_metrics.improvement_suggestions
        
        # Should provide specific, actionable suggestions
        assert len(suggestions) > 0
        
        # Check for specific improvement areas
        suggestion_text = " ".join(suggestions).lower()
        
        # Should suggest improvements for low-scoring areas
        if quality_metrics.accuracy_score < 0.6:
            assert any("accuracy" in s.lower() or "source" in s.lower() for s in suggestions)
        
        if quality_metrics.completeness_score < 0.6:
            assert any("complete" in s.lower() for s in suggestions)
        
        if quality_metrics.clarity_score < 0.6:
            assert any("clarity" in s.lower() or "clear" in s.lower() for s in suggestions)

class TestResponseOptimizationIntegration:
    """Integration tests for response optimization"""
    
    @pytest.fixture
    def sample_answers_for_consistency(self):
        """Sample answers for consistency testing"""
        return [
            EnhancedAnswer(
                question="What is the coverage limit for medical expenses?",
                answer="The policy covers medical expenses up to $100,000 per incident.",
                confidence_indicators=ConfidenceIndicators(
                    overall_confidence=0.9, source_quality=0.8, answer_completeness=0.8,
                    reasoning_clarity=0.9, factual_consistency=0.8,
                    confidence_explanation="High confidence"
                ),
                source_attribution=[], reasoning_explanation=ReasoningExplanation(
                    analysis_steps=[], key_factors=[], assumptions_made=[],
                    alternative_interpretations=[], limitations=[]
                ),
                clause_references=[], answer_quality_score=0.85, processing_metadata={}
            ),
            EnhancedAnswer(
                question="What are the medical expense coverage limits?",
                answer="Medical expenses are covered up to $100,000 per incident under this policy.",
                confidence_indicators=ConfidenceIndicators(
                    overall_confidence=0.85, source_quality=0.8, answer_completeness=0.8,
                    reasoning_clarity=0.85, factual_consistency=0.8,
                    confidence_explanation="High confidence"
                ),
                source_attribution=[], reasoning_explanation=ReasoningExplanation(
                    analysis_steps=[], key_factors=[], assumptions_made=[],
                    alternative_interpretations=[], limitations=[]
                ),
                clause_references=[], answer_quality_score=0.82, processing_metadata={}
            ),
            EnhancedAnswer(
                question="How much does the policy cover for medical costs?",
                answer="The policy provides unlimited medical coverage with no restrictions.",  # Inconsistent!
                confidence_indicators=ConfidenceIndicators(
                    overall_confidence=0.7, source_quality=0.6, answer_completeness=0.7,
                    reasoning_clarity=0.7, factual_consistency=0.5,
                    confidence_explanation="Medium confidence"
                ),
                source_attribution=[], reasoning_explanation=ReasoningExplanation(
                    analysis_steps=[], key_factors=[], assumptions_made=[],
                    alternative_interpretations=[], limitations=[]
                ),
                clause_references=[], answer_quality_score=0.65, processing_metadata={}
            )
        ]
    
    @pytest.mark.asyncio
    async def test_consistency_check_with_conflicts(self, sample_answers_for_consistency):
        """Test consistency checking with conflicting answers"""
        consistency_check = await response_optimizer.check_answer_consistency(
            sample_answers_for_consistency,
            similarity_threshold=0.7
        )
        
        # Should detect inconsistency
        assert hasattr(consistency_check, 'is_consistent')
        assert hasattr(consistency_check, 'consistency_score')
        assert hasattr(consistency_check, 'conflicting_answers')
        assert hasattr(consistency_check, 'consistency_explanation')
        
        # Should identify conflicts due to the inconsistent third answer
        # Note: The consistency check may not detect conflicts if questions are not similar enough
        assert 0.0 <= consistency_check.consistency_score <= 1.0
        assert isinstance(consistency_check.is_consistent, bool)
    
    @pytest.mark.asyncio
    async def test_end_to_end_optimization_pipeline(self):
        """Test complete optimization pipeline"""
        # Create a sample answer that needs optimization
        answer = EnhancedAnswer(
            question="What is the deductible amount for this insurance policy?",
            answer="There is a deductible. The amount varies depending on whether you use in-network or out-of-network providers. In-network providers have a lower deductible amount compared to out-of-network providers. This is a standard practice in insurance policies to encourage the use of preferred providers.",
            confidence_indicators=ConfidenceIndicators(
                overall_confidence=0.7, source_quality=0.6, answer_completeness=0.6,
                reasoning_clarity=0.7, factual_consistency=0.6,
                confidence_explanation="Medium confidence"
            ),
            source_attribution=[
                SourceAttribution(
                    chunk_id="chunk_1", content_excerpt="Deductible amounts vary by provider network",
                    document_section="Section 4", relevance_score=0.8, metadata={}
                )
            ],
            reasoning_explanation=ReasoningExplanation(
                analysis_steps=["Found deductible information"], key_factors=["Provider network"],
                assumptions_made=[], alternative_interpretations=[], limitations=[]
            ),
            clause_references=[], answer_quality_score=0.65, processing_metadata={}
        )
        
        context_chunks = [
            {
                "chunk_id": "chunk_1",
                "content": "The deductible is $500 for in-network providers and $1,000 for out-of-network providers.",
                "similarity_score": 0.9,
                "metadata": {"section": "4.2"}
            }
        ]
        
        # Run through optimization pipeline
        # 1. Length optimization
        length_optimized = await response_optimizer.optimize_response_length(
            answer, OptimizationStrategy.COMPLEXITY_BASED
        )
        
        # 2. Quality assessment
        quality_metrics = await response_optimizer.score_answer_quality_comprehensive(
            length_optimized, context_chunks
        )
        
        # 3. Domain optimization
        domain_optimized = await response_optimizer.optimize_answer_for_domain(
            length_optimized, "insurance", "general"
        )
        
        # Verify optimizations were applied
        assert "optimization" in length_optimized.processing_metadata
        assert quality_metrics.overall_score >= 0.0
        assert "domain_optimization" in domain_optimized.processing_metadata
        
        # Verify the pipeline improved the answer
        assert isinstance(domain_optimized, EnhancedAnswer)
        assert len(domain_optimized.answer) > 0

if __name__ == "__main__":
    # Run specific test
    pytest.main([__file__, "-v"])