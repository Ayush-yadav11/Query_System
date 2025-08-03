"""
Smart context selection service for token-aware optimization
"""

import math
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from ..core.config import settings
from ..core.logging import logger
from ..core.token_monitor import token_monitor


class SelectionStrategy(Enum):
    """Context selection strategies"""
    RELEVANCE_ONLY = "relevance_only"
    TOKEN_AWARE = "token_aware"
    HIERARCHICAL = "hierarchical"
    DIVERSITY_OPTIMIZED = "diversity_optimized"


@dataclass
class ChunkScore:
    """Comprehensive scoring for document chunks"""
    chunk_id: str
    relevance_score: float
    token_count: int
    position_score: float
    diversity_score: float
    final_score: float
    metadata: Dict[str, Any]


@dataclass
class SelectionResult:
    """Result of context selection process"""
    selected_chunks: List[Dict[str, Any]]
    total_tokens: int
    selection_metadata: Dict[str, Any]
    optimization_stats: Dict[str, Any]


class ContextSelector:
    """Smart context selection with token optimization"""
    
    def __init__(self):
        self.model = settings.OPENAI_MODEL
        self.max_context_tokens = 4000  # Conservative limit for context
        self.min_chunk_relevance = 0.3  # Minimum relevance threshold
        self.diversity_weight = 0.2  # Weight for diversity scoring
        self.position_weight = 0.1  # Weight for document position
        
    def calculate_chunk_scores(self, chunks: List[Dict[str, Any]], 
                             question: str, strategy: SelectionStrategy = SelectionStrategy.HIERARCHICAL) -> List[ChunkScore]:
        """
        Calculate comprehensive scores for chunks based on multiple factors
        
        Args:
            chunks: List of document chunks with metadata
            question: The question being asked
            strategy: Selection strategy to use
            
        Returns:
            List of scored chunks
        """
        if not chunks:
            return []
        
        scored_chunks = []
        question_tokens = token_monitor.estimate_tokens(question, self.model)
        
        # Calculate diversity scores if needed
        diversity_scores = self._calculate_diversity_scores(chunks) if strategy in [
            SelectionStrategy.DIVERSITY_OPTIMIZED, SelectionStrategy.HIERARCHICAL
        ] else [0.0] * len(chunks)
        
        for i, chunk in enumerate(chunks):
            content = chunk.get('content', '')
            token_count = token_monitor.estimate_tokens(content, self.model)
            
            # Base relevance score
            relevance_score = chunk.get('similarity_score', 0.0)
            
            # Position score (earlier chunks might be more important)
            position_score = self._calculate_position_score(chunk, i, len(chunks))
            
            # Calculate final score based on strategy
            final_score = self._calculate_final_score(
                relevance_score, token_count, position_score, 
                diversity_scores[i], strategy, question_tokens
            )
            
            scored_chunk = ChunkScore(
                chunk_id=chunk.get('chunk_id', f'chunk_{i}'),
                relevance_score=relevance_score,
                token_count=token_count,
                position_score=position_score,
                diversity_score=diversity_scores[i],
                final_score=final_score,
                metadata=chunk.get('metadata', {})
            )
            
            scored_chunks.append(scored_chunk)
        
        # Sort by final score (descending)
        scored_chunks.sort(key=lambda x: x.final_score, reverse=True)
        
        logger.debug(f"Calculated scores for {len(scored_chunks)} chunks using {strategy.value} strategy")
        return scored_chunks
    
    def _calculate_diversity_scores(self, chunks: List[Dict[str, Any]]) -> List[float]:
        """
        Calculate diversity scores to avoid redundant information
        
        Args:
            chunks: List of document chunks
            
        Returns:
            List of diversity scores (0-1)
        """
        if len(chunks) <= 1:
            return [1.0] * len(chunks)
        
        diversity_scores = []
        
        for i, chunk in enumerate(chunks):
            content = chunk.get('content', '').lower()
            words = set(content.split())
            
            # Calculate similarity with other chunks
            max_similarity = 0.0
            for j, other_chunk in enumerate(chunks):
                if i == j:
                    continue
                
                other_content = other_chunk.get('content', '').lower()
                other_words = set(other_content.split())
                
                if not words or not other_words:
                    continue
                
                # Jaccard similarity
                intersection = len(words.intersection(other_words))
                union = len(words.union(other_words))
                similarity = intersection / union if union > 0 else 0.0
                max_similarity = max(max_similarity, similarity)
            
            # Diversity score is inverse of maximum similarity
            diversity_score = 1.0 - max_similarity
            diversity_scores.append(diversity_score)
        
        return diversity_scores
    
    def _calculate_position_score(self, chunk: Dict[str, Any], index: int, total_chunks: int) -> float:
        """
        Calculate position-based score for chunk
        
        Args:
            chunk: Document chunk
            index: Chunk index in list
            total_chunks: Total number of chunks
            
        Returns:
            Position score (0-1)
        """
        # Prefer chunks from the beginning and end of documents
        # Middle chunks get lower scores
        if total_chunks == 1:
            return 1.0
        
        # Normalize position (0-1)
        normalized_pos = index / (total_chunks - 1)
        
        # U-shaped curve: higher scores for beginning and end
        position_score = 1.0 - (4 * (normalized_pos - 0.5) ** 2)
        
        # Also consider document-level position if available
        metadata = chunk.get('metadata', {})
        if 'page_number' in metadata and 'total_pages' in metadata:
            page_pos = metadata['page_number'] / metadata['total_pages']
            # Slight preference for earlier pages
            page_score = 1.0 - (page_pos * 0.2)
            position_score = (position_score + page_score) / 2
        
        return max(0.0, min(1.0, position_score))
    
    def _calculate_final_score(self, relevance: float, token_count: int, position: float,
                             diversity: float, strategy: SelectionStrategy, question_tokens: int) -> float:
        """
        Calculate final score based on strategy
        
        Args:
            relevance: Relevance score
            token_count: Token count for chunk
            position: Position score
            diversity: Diversity score
            strategy: Selection strategy
            question_tokens: Number of tokens in question
            
        Returns:
            Final score
        """
        if strategy == SelectionStrategy.RELEVANCE_ONLY:
            return relevance
        
        elif strategy == SelectionStrategy.TOKEN_AWARE:
            # Balance relevance with token efficiency
            token_efficiency = 1.0 / (1.0 + token_count / 100)  # Prefer shorter chunks
            return (relevance * 0.8) + (token_efficiency * 0.2)
        
        elif strategy == SelectionStrategy.HIERARCHICAL:
            # Comprehensive scoring with all factors
            score = (
                relevance * 0.6 +
                diversity * self.diversity_weight +
                position * self.position_weight +
                (1.0 / (1.0 + token_count / 200)) * 0.1  # Token efficiency
            )
            return score
        
        elif strategy == SelectionStrategy.DIVERSITY_OPTIMIZED:
            # Emphasize diversity to avoid redundant information
            return (relevance * 0.5) + (diversity * 0.4) + (position * 0.1)
        
        else:
            return relevance
    
    def select_context_chunks(self, chunks: List[Dict[str, Any]], question: str,
                            max_tokens: int = None, strategy: SelectionStrategy = SelectionStrategy.HIERARCHICAL,
                            preserve_order: bool = False) -> SelectionResult:
        """
        Select optimal context chunks within token budget
        
        Args:
            chunks: List of document chunks
            question: The question being asked
            max_tokens: Maximum tokens for selected context
            strategy: Selection strategy
            preserve_order: Whether to preserve original chunk order
            
        Returns:
            Selection result with chosen chunks and metadata
        """
        if not chunks:
            return SelectionResult(
                selected_chunks=[],
                total_tokens=0,
                selection_metadata={},
                optimization_stats={}
            )
        
        max_tokens = max_tokens or self.max_context_tokens
        
        # Calculate scores for all chunks
        scored_chunks = self.calculate_chunk_scores(chunks, question, strategy)
        
        # Filter by minimum relevance
        filtered_chunks = [
            sc for sc in scored_chunks 
            if sc.relevance_score >= self.min_chunk_relevance
        ]
        
        if not filtered_chunks:
            logger.warning(f"No chunks meet minimum relevance threshold {self.min_chunk_relevance}")
            filtered_chunks = scored_chunks[:1]  # Take at least one chunk
        
        # Select chunks within token budget
        selected_chunks = []
        total_tokens = 0
        
        # Reserve tokens for question and system prompt
        question_tokens = token_monitor.estimate_tokens(question, self.model)
        system_tokens = 200  # Estimated system prompt tokens
        available_tokens = max(50, max_tokens - question_tokens - system_tokens)  # Ensure minimum available tokens
        
        for scored_chunk in filtered_chunks:
            if total_tokens + scored_chunk.token_count <= available_tokens:
                # Find original chunk
                original_chunk = next(
                    (chunk for chunk in chunks 
                     if chunk.get('chunk_id', '') == scored_chunk.chunk_id or
                     chunk.get('content', '') == next(
                         (c.get('content', '') for c in chunks 
                          if token_monitor.estimate_tokens(c.get('content', ''), self.model) == scored_chunk.token_count),
                         ''
                     )),
                    None
                )
                
                if original_chunk:
                    # Add scoring metadata to chunk
                    enhanced_chunk = original_chunk.copy()
                    enhanced_chunk['selection_score'] = scored_chunk.final_score
                    enhanced_chunk['relevance_score'] = scored_chunk.relevance_score
                    enhanced_chunk['token_count'] = scored_chunk.token_count
                    enhanced_chunk['diversity_score'] = scored_chunk.diversity_score
                    enhanced_chunk['position_score'] = scored_chunk.position_score
                    
                    selected_chunks.append(enhanced_chunk)
                    total_tokens += scored_chunk.token_count
            else:
                # Try to fit a truncated version
                remaining_tokens = available_tokens - total_tokens
                if remaining_tokens > 50:  # Only if meaningful space remains
                    original_chunk = next(
                        (chunk for chunk in chunks 
                         if token_monitor.estimate_tokens(chunk.get('content', ''), self.model) == scored_chunk.token_count),
                        None
                    )
                    
                    if original_chunk:
                        truncated_content = token_monitor.optimize_text_for_tokens(
                            original_chunk.get('content', ''), remaining_tokens, self.model
                        )
                        
                        if truncated_content and len(truncated_content) > 50:
                            truncated_chunk = original_chunk.copy()
                            truncated_chunk['content'] = truncated_content
                            truncated_chunk['truncated'] = True
                            truncated_chunk['original_tokens'] = scored_chunk.token_count
                            truncated_chunk['truncated_tokens'] = token_monitor.estimate_tokens(truncated_content, self.model)
                            truncated_chunk['selection_score'] = scored_chunk.final_score
                            
                            selected_chunks.append(truncated_chunk)
                            total_tokens += truncated_chunk['truncated_tokens']
                
                break
        
        # Preserve original order if requested
        if preserve_order and selected_chunks:
            original_indices = {}
            for i, chunk in enumerate(chunks):
                chunk_id = chunk.get('chunk_id', f'chunk_{i}')
                original_indices[chunk_id] = i
            
            selected_chunks.sort(key=lambda x: original_indices.get(
                x.get('chunk_id', ''), float('inf')
            ))
        
        # Compile metadata
        selection_metadata = {
            "strategy_used": strategy.value,
            "max_tokens_allowed": max_tokens,
            "available_tokens": available_tokens,
            "question_tokens": question_tokens,
            "system_tokens": system_tokens,
            "preserve_order": preserve_order,
            "min_relevance_threshold": self.min_chunk_relevance
        }
        
        optimization_stats = {
            "original_chunks_count": len(chunks),
            "scored_chunks_count": len(scored_chunks),
            "filtered_chunks_count": len(filtered_chunks),
            "selected_chunks_count": len(selected_chunks),
            "total_tokens_used": total_tokens,
            "token_utilization": total_tokens / available_tokens if available_tokens > 0 else 0,
            "chunks_truncated": sum(1 for chunk in selected_chunks if chunk.get('truncated', False)),
            "average_relevance": sum(chunk.get('relevance_score', 0) for chunk in selected_chunks) / len(selected_chunks) if selected_chunks else 0,
            "average_selection_score": sum(chunk.get('selection_score', 0) for chunk in selected_chunks) / len(selected_chunks) if selected_chunks else 0
        }
        
        logger.info(f"Selected {len(selected_chunks)} chunks using {strategy.value} strategy, "
                   f"tokens: {total_tokens}/{available_tokens}, "
                   f"utilization: {optimization_stats['token_utilization']:.2%}")
        
        return SelectionResult(
            selected_chunks=selected_chunks,
            total_tokens=total_tokens,
            selection_metadata=selection_metadata,
            optimization_stats=optimization_stats
        )
    
    def optimize_context_hierarchy(self, chunks: List[Dict[str, Any]], question: str,
                                 max_tokens: int = None) -> SelectionResult:
        """
        Hierarchical context optimization with multiple passes
        
        Args:
            chunks: List of document chunks
            question: The question being asked
            max_tokens: Maximum tokens for context
            
        Returns:
            Optimized selection result
        """
        max_tokens = max_tokens or self.max_context_tokens
        
        # First pass: Select high-relevance chunks
        high_relevance_chunks = [
            chunk for chunk in chunks 
            if chunk.get('similarity_score', 0) >= 0.8
        ]
        
        if high_relevance_chunks:
            result = self.select_context_chunks(
                high_relevance_chunks, question, max_tokens, 
                SelectionStrategy.RELEVANCE_ONLY
            )
            
            # If we have remaining token budget, add diverse chunks
            if result.total_tokens < max_tokens * 0.8:
                remaining_chunks = [
                    chunk for chunk in chunks 
                    if chunk not in high_relevance_chunks and
                    chunk.get('similarity_score', 0) >= self.min_chunk_relevance
                ]
                
                if remaining_chunks:
                    remaining_tokens = max_tokens - result.total_tokens
                    additional_result = self.select_context_chunks(
                        remaining_chunks, question, remaining_tokens,
                        SelectionStrategy.DIVERSITY_OPTIMIZED
                    )
                    
                    # Combine results
                    result.selected_chunks.extend(additional_result.selected_chunks)
                    result.total_tokens += additional_result.total_tokens
                    result.optimization_stats["hierarchical_passes"] = 2
                    result.optimization_stats["high_relevance_chunks"] = len(high_relevance_chunks)
                    result.optimization_stats["diverse_chunks_added"] = len(additional_result.selected_chunks)
        else:
            # Fallback to standard hierarchical selection
            result = self.select_context_chunks(
                chunks, question, max_tokens, SelectionStrategy.HIERARCHICAL
            )
            result.optimization_stats["hierarchical_passes"] = 1
        
        return result
    
    def analyze_context_quality(self, selected_chunks: List[Dict[str, Any]], 
                              question: str) -> Dict[str, Any]:
        """
        Analyze the quality of selected context
        
        Args:
            selected_chunks: Selected context chunks
            question: The question being asked
            
        Returns:
            Quality analysis metrics
        """
        if not selected_chunks:
            return {
                "coverage_score": 0.0,
                "diversity_score": 0.0,
                "relevance_score": 0.0,
                "token_efficiency": 0.0,
                "quality_grade": "F"
            }
        
        # Coverage score (how well chunks cover the question)
        question_words = set(question.lower().split())
        covered_words = set()
        
        for chunk in selected_chunks:
            content_words = set(chunk.get('content', '').lower().split())
            covered_words.update(content_words.intersection(question_words))
        
        coverage_score = len(covered_words) / len(question_words) if question_words else 0.0
        
        # Diversity score
        diversity_scores = self._calculate_diversity_scores(selected_chunks)
        avg_diversity = sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0.0
        
        # Relevance score
        relevance_scores = [chunk.get('relevance_score', 0) for chunk in selected_chunks]
        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        
        # Token efficiency
        total_tokens = sum(chunk.get('token_count', 0) for chunk in selected_chunks)
        total_content_length = sum(len(chunk.get('content', '')) for chunk in selected_chunks)
        token_efficiency = total_content_length / total_tokens if total_tokens > 0 else 0.0
        
        # Overall quality grade
        overall_score = (coverage_score + avg_diversity + avg_relevance) / 3
        if overall_score >= 0.9:
            quality_grade = "A"
        elif overall_score >= 0.8:
            quality_grade = "B"
        elif overall_score >= 0.7:
            quality_grade = "C"
        elif overall_score >= 0.6:
            quality_grade = "D"
        else:
            quality_grade = "F"
        
        return {
            "coverage_score": coverage_score,
            "diversity_score": avg_diversity,
            "relevance_score": avg_relevance,
            "token_efficiency": token_efficiency,
            "overall_score": overall_score,
            "quality_grade": quality_grade,
            "total_chunks": len(selected_chunks),
            "total_tokens": total_tokens,
            "average_chunk_tokens": total_tokens / len(selected_chunks) if selected_chunks else 0
        }


# Global context selector instance
context_selector = ContextSelector()