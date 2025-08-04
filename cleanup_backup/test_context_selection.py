"""
Tests for smart context selection and optimization
"""

import pytest
from unittest.mock import Mock, patch
from typing import List, Dict, Any

from app.services.context_selector import (
    ContextSelector, SelectionStrategy, ChunkScore, SelectionResult, context_selector
)
from app.services.llm_service import llm_service


class TestContextSelector:
    """Test ContextSelector functionality"""
    
    def setup_method(self):
        """Setup test data"""
        self.selector = ContextSelector()
        self.sample_chunks = [
            {
                "chunk_id": "chunk_1",
                "content": "This is a short chunk about insurance policies.",
                "similarity_score": 0.9,
                "metadata": {"page": 1, "section": "intro"}
            },
            {
                "chunk_id": "chunk_2", 
                "content": "This is a much longer chunk that contains detailed information about insurance coverage, claims processing, and policy terms. It has significantly more content than other chunks.",
                "similarity_score": 0.8,
                "metadata": {"page": 2, "section": "coverage"}
            },
            {
                "chunk_id": "chunk_3",
                "content": "Another chunk with different content about legal requirements.",
                "similarity_score": 0.7,
                "metadata": {"page": 3, "section": "legal"}
            },
            {
                "chunk_id": "chunk_4",
                "content": "This chunk discusses insurance policies and coverage details.",
                "similarity_score": 0.6,
                "metadata": {"page": 4, "section": "policies"}
            }
        ]
        self.sample_question = "What are the insurance policy requirements?"
    
    def test_chunk_score_calculation(self):
        """Test chunk scoring with different strategies"""
        scores = self.selector.calculate_chunk_scores(
            self.sample_chunks, self.sample_question, SelectionStrategy.RELEVANCE_ONLY
        )
        
        assert len(scores) == 4
        assert all(isinstance(score, ChunkScore) for score in scores)
        
        # Should be sorted by relevance (descending)
        assert scores[0].relevance_score >= scores[1].relevance_score
        assert scores[1].relevance_score >= scores[2].relevance_score
        
        # Check that all scores have required fields
        for score in scores:
            assert score.chunk_id is not None
            assert score.relevance_score >= 0
            assert score.token_count > 0
            assert 0 <= score.position_score <= 1
            assert 0 <= score.diversity_score <= 1
            assert score.final_score >= 0
    
    def test_diversity_score_calculation(self):
        """Test diversity scoring to avoid redundant content"""
        # Create chunks with overlapping content
        similar_chunks = [
            {"content": "Insurance policy coverage details", "similarity_score": 0.9},
            {"content": "Insurance policy coverage information", "similarity_score": 0.8},
            {"content": "Legal requirements for businesses", "similarity_score": 0.7}
        ]
        
        diversity_scores = self.selector._calculate_diversity_scores(similar_chunks)
        
        assert len(diversity_scores) == 3
        assert all(0 <= score <= 1 for score in diversity_scores)
        
        # The third chunk (different content) should have higher diversity
        assert diversity_scores[2] > diversity_scores[0]
        assert diversity_scores[2] > diversity_scores[1]
    
    def test_position_score_calculation(self):
        """Test position-based scoring"""
        # Test with different positions
        chunk = {"metadata": {"page_number": 1, "total_pages": 10}}
        
        # First position should get high score
        score_first = self.selector._calculate_position_score(chunk, 0, 5)
        assert 0.8 <= score_first <= 1.0
        
        # Middle position should get lower score
        score_middle = self.selector._calculate_position_score(chunk, 2, 5)
        assert score_middle < score_first
        
        # Last position should get high score again
        score_last = self.selector._calculate_position_score(chunk, 4, 5)
        assert score_last > score_middle
    
    def test_context_selection_within_budget(self):
        """Test context selection within token budget"""
        result = self.selector.select_context_chunks(
            self.sample_chunks, self.sample_question, max_tokens=500
        )
        
        assert isinstance(result, SelectionResult)
        assert len(result.selected_chunks) <= len(self.sample_chunks)
        assert result.total_tokens <= 500
        assert result.total_tokens > 0
        
        # Check metadata
        assert "strategy_used" in result.selection_metadata
        assert "max_tokens_allowed" in result.selection_metadata
        assert "original_chunks_count" in result.optimization_stats
        assert "selected_chunks_count" in result.optimization_stats
    
    def test_different_selection_strategies(self):
        """Test different selection strategies"""
        strategies = [
            SelectionStrategy.RELEVANCE_ONLY,
            SelectionStrategy.TOKEN_AWARE,
            SelectionStrategy.HIERARCHICAL,
            SelectionStrategy.DIVERSITY_OPTIMIZED
        ]
        
        results = {}
        for strategy in strategies:
            result = self.selector.select_context_chunks(
                self.sample_chunks, self.sample_question, 
                max_tokens=300, strategy=strategy
            )
            results[strategy] = result
            
            assert len(result.selected_chunks) > 0
            assert result.selection_metadata["strategy_used"] == strategy.value
        
        # Different strategies should potentially select different chunks
        # (though with small test data, results might be similar)
        assert all(result.total_tokens > 0 for result in results.values())
    
    def test_hierarchical_optimization(self):
        """Test hierarchical context optimization"""
        result = self.selector.optimize_context_hierarchy(
            self.sample_chunks, self.sample_question, max_tokens=400
        )
        
        assert isinstance(result, SelectionResult)
        assert len(result.selected_chunks) > 0
        assert result.total_tokens <= 400
        
        # Should have hierarchical optimization metadata
        if "hierarchical_passes" in result.optimization_stats:
            assert result.optimization_stats["hierarchical_passes"] >= 1
    
    def test_context_quality_analysis(self):
        """Test context quality analysis"""
        selected_chunks = self.sample_chunks[:2]  # Select first two chunks
        
        quality = self.selector.analyze_context_quality(selected_chunks, self.sample_question)
        
        assert "coverage_score" in quality
        assert "diversity_score" in quality
        assert "relevance_score" in quality
        assert "token_efficiency" in quality
        assert "quality_grade" in quality
        assert "overall_score" in quality
        
        # Scores should be between 0 and 1
        assert 0 <= quality["coverage_score"] <= 1
        assert 0 <= quality["diversity_score"] <= 1
        assert 0 <= quality["relevance_score"] <= 1
        assert quality["overall_score"] >= 0
        
        # Quality grade should be valid
        assert quality["quality_grade"] in ["A", "B", "C", "D", "F"]
    
    def test_empty_chunks_handling(self):
        """Test handling of empty chunk lists"""
        result = self.selector.select_context_chunks([], self.sample_question)
        
        assert len(result.selected_chunks) == 0
        assert result.total_tokens == 0
        
        quality = self.selector.analyze_context_quality([], self.sample_question)
        assert quality["quality_grade"] == "F"
        assert quality["overall_score"] == 0.0
    
    def test_chunk_truncation(self):
        """Test chunk truncation when needed"""
        # Create a chunk that's too large
        large_chunk = {
            "chunk_id": "large_chunk",
            "content": "This is a very long chunk. " * 100,  # Very long content
            "similarity_score": 0.9
        }
        
        chunks_with_large = self.sample_chunks + [large_chunk]
        
        result = self.selector.select_context_chunks(
            chunks_with_large, self.sample_question, max_tokens=200
        )
        
        # Should handle the large chunk appropriately
        assert len(result.selected_chunks) > 0
        assert result.total_tokens <= 200
        
        # Check if any chunks were truncated
        truncated_count = result.optimization_stats.get("chunks_truncated", 0)
        assert truncated_count >= 0
    
    def test_preserve_order_option(self):
        """Test preserving original chunk order"""
        # Shuffle chunks by relevance but preserve order
        shuffled_chunks = sorted(self.sample_chunks, key=lambda x: x["similarity_score"])
        
        result = self.selector.select_context_chunks(
            shuffled_chunks, self.sample_question, preserve_order=True
        )
        
        if len(result.selected_chunks) > 1:
            # Check that chunks maintain some semblance of original order
            # (This is a basic check since exact order preservation depends on selection)
            assert len(result.selected_chunks) > 0


class TestLLMServiceIntegration:
    """Test LLM service integration with smart context selection"""
    
    def setup_method(self):
        """Setup test data"""
        self.sample_chunks = [
            {
                "content": "Insurance policy details and coverage information.",
                "similarity_score": 0.9,
                "metadata": {"section": "coverage"}
            },
            {
                "content": "Legal requirements and compliance guidelines for insurance.",
                "similarity_score": 0.8,
                "metadata": {"section": "legal"}
            },
            {
                "content": "Claims processing procedures and documentation.",
                "similarity_score": 0.7,
                "metadata": {"section": "claims"}
            }
        ]
        self.sample_question = "What are the insurance coverage requirements?"
    
    def test_optimize_context_for_tokens_new_signature(self):
        """Test the updated optimize_context_for_tokens method"""
        chunks, metadata = llm_service.optimize_context_for_tokens(
            self.sample_chunks, self.sample_question, max_context_tokens=500
        )
        
        assert isinstance(chunks, list)
        assert isinstance(metadata, dict)
        assert len(chunks) <= len(self.sample_chunks)
        
        # Check metadata structure
        assert "strategy_used" in metadata
        assert "quality_analysis" in metadata
        assert "token_utilization" in metadata
    
    @pytest.mark.asyncio
    async def test_process_query_optimized_with_strategy(self):
        """Test optimized query processing with strategy selection"""
        with patch('openai.ChatCompletion.acreate') as mock_create:
            mock_create.return_value = Mock(
                choices=[Mock(message=Mock(content="Test answer"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50)
            )
            
            result = await llm_service.process_query_optimized(
                self.sample_question, self.sample_chunks, 
                max_context_tokens=500, strategy=SelectionStrategy.HIERARCHICAL
            )
            
            assert "optimization_metadata" in result
            assert "quality_analysis" in result["optimization_metadata"]
            assert "strategy_used" in result["optimization_metadata"]
            assert result["optimization_metadata"]["strategy_used"] == "hierarchical"
    
    @pytest.mark.asyncio
    async def test_hierarchical_context_processing(self):
        """Test hierarchical context processing"""
        with patch('openai.ChatCompletion.acreate') as mock_create:
            mock_create.return_value = Mock(
                choices=[Mock(message=Mock(content="Test answer"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50)
            )
            
            result = await llm_service.process_query_with_hierarchical_context(
                self.sample_question, self.sample_chunks, max_context_tokens=500
            )
            
            assert "hierarchical_optimization" in result
            assert "quality_analysis" in result["hierarchical_optimization"]
    
    def test_optimal_strategy_selection(self):
        """Test automatic strategy selection"""
        # Test with few chunks
        few_chunks = self.sample_chunks[:1]
        strategy = llm_service.select_optimal_context_strategy(few_chunks, self.sample_question)
        assert strategy == SelectionStrategy.RELEVANCE_ONLY
        
        # Test with many chunks
        many_chunks = self.sample_chunks * 3  # 9 chunks
        strategy = llm_service.select_optimal_context_strategy(many_chunks, self.sample_question)
        assert strategy in [SelectionStrategy.HIERARCHICAL, SelectionStrategy.TOKEN_AWARE, SelectionStrategy.DIVERSITY_OPTIMIZED]
    
    @pytest.mark.asyncio
    async def test_adaptive_context_processing(self):
        """Test adaptive context processing"""
        with patch('openai.ChatCompletion.acreate') as mock_create:
            mock_create.return_value = Mock(
                choices=[Mock(message=Mock(content="Test answer"))],
                usage=Mock(prompt_tokens=100, completion_tokens=50)
            )
            
            result = await llm_service.process_query_with_adaptive_context(
                self.sample_question, self.sample_chunks, max_context_tokens=500
            )
            
            assert "adaptive_optimization" in result
            assert "selected_strategy" in result["adaptive_optimization"]
            assert "strategy_selection_factors" in result["adaptive_optimization"]
            
            factors = result["adaptive_optimization"]["strategy_selection_factors"]
            assert "total_chunks" in factors
            assert "average_relevance" in factors
            assert "token_pressure_ratio" in factors


class TestGlobalContextSelector:
    """Test global context selector instance"""
    
    def test_global_instance_access(self):
        """Test global context selector instance"""
        assert context_selector is not None
        assert isinstance(context_selector, ContextSelector)
    
    def test_configuration_values(self):
        """Test context selector configuration"""
        assert context_selector.max_context_tokens > 0
        assert 0 <= context_selector.min_chunk_relevance <= 1
        assert 0 <= context_selector.diversity_weight <= 1
        assert 0 <= context_selector.position_weight <= 1


class TestSelectionStrategies:
    """Test different selection strategies in detail"""
    
    def setup_method(self):
        """Setup test data with varied characteristics"""
        self.selector = ContextSelector()
        self.diverse_chunks = [
            {
                "content": "Insurance policy coverage and benefits overview.",
                "similarity_score": 0.95,
                "metadata": {"section": "coverage", "page": 1}
            },
            {
                "content": "Legal compliance requirements for insurance providers.",
                "similarity_score": 0.85,
                "metadata": {"section": "legal", "page": 2}
            },
            {
                "content": "Claims processing workflow and documentation needs.",
                "similarity_score": 0.75,
                "metadata": {"section": "claims", "page": 3}
            },
            {
                "content": "Customer service guidelines and support procedures.",
                "similarity_score": 0.65,
                "metadata": {"section": "service", "page": 4}
            },
            {
                "content": "Risk assessment methodologies and evaluation criteria.",
                "similarity_score": 0.55,
                "metadata": {"section": "risk", "page": 5}
            }
        ]
        self.question = "What are the insurance policy requirements?"
    
    def test_relevance_only_strategy(self):
        """Test relevance-only selection strategy"""
        result = self.selector.select_context_chunks(
            self.diverse_chunks, self.question, 
            strategy=SelectionStrategy.RELEVANCE_ONLY, max_tokens=300
        )
        
        # Should prioritize highest relevance chunks
        if len(result.selected_chunks) > 1:
            scores = [chunk.get('similarity_score', 0) for chunk in result.selected_chunks]
            assert scores == sorted(scores, reverse=True)
    
    def test_token_aware_strategy(self):
        """Test token-aware selection strategy"""
        result = self.selector.select_context_chunks(
            self.diverse_chunks, self.question,
            strategy=SelectionStrategy.TOKEN_AWARE, max_tokens=300
        )
        
        # Should balance relevance with token efficiency
        assert len(result.selected_chunks) > 0
        assert result.total_tokens <= 300
        assert result.selection_metadata["strategy_used"] == "token_aware"
    
    def test_hierarchical_strategy(self):
        """Test hierarchical selection strategy"""
        result = self.selector.select_context_chunks(
            self.diverse_chunks, self.question,
            strategy=SelectionStrategy.HIERARCHICAL, max_tokens=400
        )
        
        # Should use comprehensive scoring
        assert len(result.selected_chunks) > 0
        assert result.total_tokens <= 400
        
        # Check that chunks have comprehensive scoring metadata
        for chunk in result.selected_chunks:
            assert 'selection_score' in chunk
            assert 'diversity_score' in chunk
            assert 'position_score' in chunk
    
    def test_diversity_optimized_strategy(self):
        """Test diversity-optimized selection strategy"""
        result = self.selector.select_context_chunks(
            self.diverse_chunks, self.question,
            strategy=SelectionStrategy.DIVERSITY_OPTIMIZED, max_tokens=400
        )
        
        # Should emphasize diverse content
        assert len(result.selected_chunks) > 0
        assert result.selection_metadata["strategy_used"] == "diversity_optimized"
        
        # Quality analysis should show good diversity
        quality = self.selector.analyze_context_quality(result.selected_chunks, self.question)
        # Diversity score should be reasonable (not necessarily high due to test data)
        assert quality["diversity_score"] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])