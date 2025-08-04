"""
Response optimization service for answer quality scoring and validation
"""

import re
import time
import hashlib
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict

from ..core.logging import logger
from ..models.schemas import EnhancedAnswer, ConfidenceIndicators

class OptimizationStrategy(Enum):
    """Strategies for response optimization"""
    LENGTH_BASED = "length_based"
    COMPLEXITY_BASED = "complexity_based"
    QUALITY_BASED = "quality_based"
    CONSISTENCY_BASED = "consistency_based"

@dataclass
class QualityMetrics:
    """Data class for quality metrics"""
    accuracy_score: float
    completeness_score: float
    clarity_score: float
    relevance_score: float
    consistency_score: float
    overall_score: float
    improvement_suggestions: List[str]

@dataclass
class ConsistencyCheck:
    """Data class for consistency check results"""
    is_consistent: bool
    consistency_score: float
    conflicting_answers: List[Tuple[str, str]]  # (question, conflicting_answer)
    consistency_explanation: str

class ResponseOptimizer:
    """Service for response optimization, quality scoring, and consistency validation"""
    
    def __init__(self):
        # Question complexity indicators
        self.complexity_indicators = {
            'simple': {
                'patterns': [r'\bwhat\s+is\b', r'\bwhen\s+is\b', r'\bwhere\s+is\b', r'\bwho\s+is\b'],
                'target_length': (50, 150),
                'weight': 1.0
            },
            'moderate': {
                'patterns': [r'\bhow\s+to\b', r'\bwhy\s+does\b', r'\bexplain\b', r'\bdescribe\b'],
                'target_length': (100, 300),
                'weight': 1.2
            },
            'complex': {
                'patterns': [r'\bcompare\b', r'\banalyze\b', r'\bevaluate\b', r'\bassess\b'],
                'target_length': (200, 500),
                'weight': 1.5
            },
            'very_complex': {
                'patterns': [r'\bif.*then\b', r'\bunder\s+what\s+circumstances\b', r'\bwhat\s+are\s+the\s+implications\b'],
                'target_length': (300, 800),
                'weight': 2.0
            }
        }
        
        # Quality thresholds
        self.quality_thresholds = {
            'excellent': 0.9,
            'good': 0.75,
            'acceptable': 0.6,
            'poor': 0.4
        }
        
        # Consistency cache for similar questions
        self.consistency_cache = {}
        
        # Answer templates for different question types
        self.answer_templates = {
            'definition': "Based on the document, {term} is defined as {definition}. {additional_context}",
            'procedure': "To {action}, follow these steps: {steps}. {important_notes}",
            'policy': "According to the policy, {policy_statement}. {exceptions_or_conditions}",
            'comparison': "Comparing {item1} and {item2}: {differences}. {similarities}",
            'calculation': "The calculation shows: {calculation_steps}. Result: {result}. {assumptions}"
        }
    
    async def optimize_response_length(
        self,
        answer: EnhancedAnswer,
        strategy: OptimizationStrategy = OptimizationStrategy.COMPLEXITY_BASED
    ) -> EnhancedAnswer:
        """
        Optimize response length based on question complexity
        
        Args:
            answer: Enhanced answer to optimize
            strategy: Optimization strategy to use
            
        Returns:
            Optimized enhanced answer
        """
        start_time = time.time()
        
        try:
            # Determine question complexity
            complexity_level = self._assess_question_complexity(answer.question)
            
            # Get target length range
            target_range = self.complexity_indicators[complexity_level]['target_length']
            current_length = len(answer.answer)
            
            optimized_answer = answer.answer
            optimization_applied = False
            
            # Apply optimization based on strategy
            if strategy == OptimizationStrategy.LENGTH_BASED:
                optimized_answer = self._optimize_by_length(answer.answer, target_range)
                optimization_applied = True
            
            elif strategy == OptimizationStrategy.COMPLEXITY_BASED:
                optimized_answer = self._optimize_by_complexity(
                    answer.answer, answer.question, complexity_level, target_range
                )
                optimization_applied = True
            
            elif strategy == OptimizationStrategy.QUALITY_BASED:
                optimized_answer = await self._optimize_by_quality(answer)
                optimization_applied = True
            
            # Update processing metadata
            optimization_metadata = {
                'original_length': current_length,
                'optimized_length': len(optimized_answer),
                'complexity_level': complexity_level,
                'target_range': target_range,
                'strategy_used': strategy.value,
                'optimization_applied': optimization_applied,
                'optimization_time': time.time() - start_time
            }
            
            # Create optimized answer
            optimized_enhanced_answer = EnhancedAnswer(
                question=answer.question,
                answer=optimized_answer,
                confidence_indicators=answer.confidence_indicators,
                source_attribution=answer.source_attribution,
                reasoning_explanation=answer.reasoning_explanation,
                clause_references=answer.clause_references,
                answer_quality_score=answer.answer_quality_score,
                processing_metadata={
                    **answer.processing_metadata,
                    'optimization': optimization_metadata
                },
                token_usage=answer.token_usage
            )
            
            return optimized_enhanced_answer
            
        except Exception as e:
            logger.error(f"Error optimizing response length: {str(e)}", exc_info=True)
            return answer  # Return original answer if optimization fails
    
    async def score_answer_quality_comprehensive(
        self,
        answer: EnhancedAnswer,
        context_chunks: List[Dict[str, Any]],
        reference_answers: Optional[List[EnhancedAnswer]] = None
    ) -> QualityMetrics:
        """
        Comprehensive answer quality scoring with advanced metrics
        
        Args:
            answer: Enhanced answer to score
            context_chunks: Context chunks used for generation
            reference_answers: Reference answers for comparison (optional)
            
        Returns:
            Comprehensive quality metrics
        """
        try:
            # Basic quality assessment
            basic_metrics = await self.validate_answer_quality(answer, context_chunks)
            
            # Advanced quality assessments
            semantic_coherence = self._assess_semantic_coherence(answer.answer)
            factual_grounding = self._assess_factual_grounding(answer.answer, context_chunks)
            response_completeness = self._assess_response_completeness(answer, context_chunks)
            citation_quality = self._assess_citation_quality(answer)
            
            # Comparative assessment if reference answers provided
            comparative_score = 1.0
            if reference_answers:
                comparative_score = self._assess_comparative_quality(answer, reference_answers)
            
            # Calculate enhanced overall score
            enhanced_weights = {
                'accuracy': 0.25,
                'completeness': 0.20,
                'clarity': 0.15,
                'relevance': 0.15,
                'consistency': 0.10,
                'semantic_coherence': 0.05,
                'factual_grounding': 0.05,
                'citation_quality': 0.05
            }
            
            enhanced_overall_score = (
                basic_metrics.accuracy_score * enhanced_weights['accuracy'] +
                basic_metrics.completeness_score * enhanced_weights['completeness'] +
                basic_metrics.clarity_score * enhanced_weights['clarity'] +
                basic_metrics.relevance_score * enhanced_weights['relevance'] +
                basic_metrics.consistency_score * enhanced_weights['consistency'] +
                semantic_coherence * enhanced_weights['semantic_coherence'] +
                factual_grounding * enhanced_weights['factual_grounding'] +
                citation_quality * enhanced_weights['citation_quality']
            ) * comparative_score
            
            # Generate enhanced improvement suggestions
            enhanced_suggestions = self._generate_enhanced_improvement_suggestions(
                basic_metrics, semantic_coherence, factual_grounding, 
                response_completeness, citation_quality, comparative_score
            )
            
            return QualityMetrics(
                accuracy_score=basic_metrics.accuracy_score,
                completeness_score=response_completeness,
                clarity_score=basic_metrics.clarity_score,
                relevance_score=basic_metrics.relevance_score,
                consistency_score=basic_metrics.consistency_score,
                overall_score=enhanced_overall_score,
                improvement_suggestions=enhanced_suggestions
            )
            
        except Exception as e:
            logger.error(f"Error in comprehensive quality scoring: {str(e)}", exc_info=True)
            # Fallback to basic assessment
            return await self.validate_answer_quality(answer, context_chunks)
    
    async def validate_answer_quality(
        self,
        answer: EnhancedAnswer,
        context_chunks: List[Dict[str, Any]]
    ) -> QualityMetrics:
        """
        Validate and score answer quality
        
        Args:
            answer: Enhanced answer to validate
            context_chunks: Context chunks used for generation
            
        Returns:
            Quality metrics and improvement suggestions
        """
        try:
            # Assess individual quality dimensions
            accuracy_score = self._assess_accuracy(answer.answer, context_chunks)
            completeness_score = self._assess_completeness(answer.answer, answer.question)
            clarity_score = self._assess_clarity(answer.answer)
            relevance_score = self._assess_relevance(answer.answer, answer.question)
            consistency_score = self._assess_internal_consistency(answer.answer)
            
            # Calculate overall score with weights
            weights = {
                'accuracy': 0.3,
                'completeness': 0.25,
                'clarity': 0.2,
                'relevance': 0.15,
                'consistency': 0.1
            }
            
            overall_score = (
                accuracy_score * weights['accuracy'] +
                completeness_score * weights['completeness'] +
                clarity_score * weights['clarity'] +
                relevance_score * weights['relevance'] +
                consistency_score * weights['consistency']
            )
            
            # Generate improvement suggestions
            improvement_suggestions = self._generate_improvement_suggestions(
                accuracy_score, completeness_score, clarity_score,
                relevance_score, consistency_score
            )
            
            return QualityMetrics(
                accuracy_score=accuracy_score,
                completeness_score=completeness_score,
                clarity_score=clarity_score,
                relevance_score=relevance_score,
                consistency_score=consistency_score,
                overall_score=overall_score,
                improvement_suggestions=improvement_suggestions
            )
            
        except Exception as e:
            logger.error(f"Error validating answer quality: {str(e)}", exc_info=True)
            # Return default metrics
            return QualityMetrics(
                accuracy_score=0.5,
                completeness_score=0.5,
                clarity_score=0.5,
                relevance_score=0.5,
                consistency_score=0.5,
                overall_score=0.5,
                improvement_suggestions=["Quality assessment failed - manual review recommended"]
            )
    
    async def check_answer_consistency(
        self,
        answers: List[EnhancedAnswer],
        similarity_threshold: float = 0.8
    ) -> ConsistencyCheck:
        """
        Check consistency across similar questions
        
        Args:
            answers: List of enhanced answers to check
            similarity_threshold: Threshold for considering questions similar
            
        Returns:
            Consistency check results
        """
        try:
            # Group similar questions
            similar_groups = self._group_similar_questions(answers, similarity_threshold)
            
            conflicting_answers = []
            consistency_scores = []
            
            # Check consistency within each group
            for group in similar_groups:
                if len(group) > 1:
                    group_consistency = self._check_group_consistency(group)
                    consistency_scores.append(group_consistency['score'])
                    conflicting_answers.extend(group_consistency['conflicts'])
            
            # Calculate overall consistency score
            overall_consistency = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 1.0
            
            # Determine if answers are consistent
            is_consistent = overall_consistency >= 0.7 and len(conflicting_answers) == 0
            
            # Generate explanation
            consistency_explanation = self._generate_consistency_explanation(
                overall_consistency, conflicting_answers, len(similar_groups)
            )
            
            return ConsistencyCheck(
                is_consistent=is_consistent,
                consistency_score=overall_consistency,
                conflicting_answers=conflicting_answers,
                consistency_explanation=consistency_explanation
            )
            
        except Exception as e:
            logger.error(f"Error checking answer consistency: {str(e)}", exc_info=True)
            return ConsistencyCheck(
                is_consistent=True,
                consistency_score=1.0,
                conflicting_answers=[],
                consistency_explanation="Consistency check failed - assuming consistent"
            )
    
    def _assess_question_complexity(self, question: str) -> str:
        """Assess question complexity level"""
        question_lower = question.lower()
        
        # Score each complexity level
        complexity_scores = {}
        for level, config in self.complexity_indicators.items():
            score = 0
            for pattern in config['patterns']:
                if re.search(pattern, question_lower):
                    score += config['weight']
            complexity_scores[level] = score
        
        # Return the level with highest score
        if complexity_scores:
            return max(complexity_scores, key=complexity_scores.get)
        else:
            return 'moderate'  # Default
    
    def _optimize_by_length(self, answer: str, target_range: Tuple[int, int]) -> str:
        """Optimize answer by length constraints"""
        current_length = len(answer)
        min_length, max_length = target_range
        
        if current_length < min_length:
            # Answer is too short - this would require additional content generation
            # For now, just return the original answer
            return answer
        
        elif current_length > max_length:
            # Answer is too long - truncate intelligently
            sentences = re.split(r'[.!?]+', answer)
            
            # Keep sentences until we approach the target length
            truncated_sentences = []
            current_len = 0
            
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                if current_len + len(sentence) + 1 <= max_length:
                    truncated_sentences.append(sentence)
                    current_len += len(sentence) + 1
                else:
                    break
            
            if truncated_sentences:
                return '. '.join(truncated_sentences) + '.'
            else:
                # If even the first sentence is too long, truncate it
                return answer[:max_length-3] + '...'
        
        return answer
    
    def _optimize_by_complexity(
        self,
        answer: str,
        question: str,
        complexity_level: str,
        target_range: Tuple[int, int]
    ) -> str:
        """Optimize answer based on question complexity"""
        # First apply length optimization
        length_optimized = self._optimize_by_length(answer, target_range)
        
        # Then apply complexity-specific optimizations
        if complexity_level == 'simple':
            # For simple questions, prefer direct, concise answers
            return self._make_answer_more_direct(length_optimized)
        
        elif complexity_level == 'complex' or complexity_level == 'very_complex':
            # For complex questions, ensure structured response
            return self._make_answer_more_structured(length_optimized)
        
        return length_optimized
    
    async def _optimize_by_quality(self, answer: EnhancedAnswer) -> str:
        """Optimize answer based on quality metrics"""
        # This would involve more sophisticated optimization
        # For now, apply basic improvements
        optimized = answer.answer
        
        # Improve clarity by fixing common issues
        optimized = self._improve_clarity(optimized)
        
        # Improve structure
        optimized = self._improve_structure(optimized)
        
        return optimized
    
    def _assess_accuracy(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess answer accuracy against source material"""
        if not context_chunks:
            return 0.5
        
        # Simple keyword overlap assessment
        answer_words = set(answer.lower().split())
        context_words = set()
        
        for chunk in context_chunks:
            content = chunk.get('content', '')
            context_words.update(content.lower().split())
        
        if not context_words:
            return 0.5
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        answer_words -= stop_words
        context_words -= stop_words
        
        if not answer_words:
            return 0.5
        
        overlap = len(answer_words.intersection(context_words))
        accuracy_ratio = overlap / len(answer_words)
        
        return min(accuracy_ratio * 1.5, 1.0)  # Scale up the ratio
    
    def _assess_completeness(self, answer: str, question: str) -> float:
        """Assess answer completeness"""
        # Check if answer addresses the question type
        question_lower = question.lower()
        answer_lower = answer.lower()
        
        completeness_score = 0.5  # Base score
        
        # Check for question-specific completeness
        if 'what' in question_lower and ('is' in answer_lower or 'are' in answer_lower):
            completeness_score += 0.2
        
        if 'how' in question_lower and ('step' in answer_lower or 'process' in answer_lower):
            completeness_score += 0.2
        
        if 'why' in question_lower and ('because' in answer_lower or 'due to' in answer_lower):
            completeness_score += 0.2
        
        # Check answer length appropriateness
        word_count = len(answer.split())
        if 20 <= word_count <= 200:  # Reasonable length
            completeness_score += 0.1
        
        return min(completeness_score, 1.0)
    
    def _assess_clarity(self, answer: str) -> float:
        """Assess answer clarity"""
        if not answer:
            return 0.0
        
        # Factors for clarity assessment
        sentences = re.split(r'[.!?]+', answer)
        sentence_count = len([s for s in sentences if s.strip()])
        word_count = len(answer.split())
        
        if sentence_count == 0:
            return 0.0
        
        avg_sentence_length = word_count / sentence_count
        
        # Optimal sentence length is 15-25 words
        length_score = 1.0 if 10 <= avg_sentence_length <= 30 else 0.7
        
        # Check for clear structure indicators
        structure_indicators = ['first', 'second', 'third', 'finally', 'however', 'therefore', 'because']
        structure_score = 0.8
        for indicator in structure_indicators:
            if indicator in answer.lower():
                structure_score = 1.0
                break
        
        # Check for readability (simple heuristic)
        readability_score = 1.0 if sentence_count >= 2 else 0.6
        
        return (length_score * 0.4) + (structure_score * 0.3) + (readability_score * 0.3)
    
    def _assess_relevance(self, answer: str, question: str) -> float:
        """Assess answer relevance to question"""
        answer_words = set(answer.lower().split())
        question_words = set(question.lower().split())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were'}
        answer_words -= stop_words
        question_words -= stop_words
        
        if not question_words:
            return 0.5
        
        overlap = len(answer_words.intersection(question_words))
        relevance_ratio = overlap / len(question_words)
        
        return min(relevance_ratio * 1.2, 1.0)  # Scale up the ratio
    
    def _assess_internal_consistency(self, answer: str) -> float:
        """Assess internal consistency of the answer"""
        # Simple consistency checks
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return 1.0  # Single sentence is consistent by default
        
        # Check for contradictory statements (simple heuristic)
        contradiction_indicators = [
            ('yes', 'no'), ('true', 'false'), ('always', 'never'),
            ('all', 'none'), ('required', 'optional'), ('must', 'may not')
        ]
        
        answer_lower = answer.lower()
        contradictions = 0
        
        for pos, neg in contradiction_indicators:
            if pos in answer_lower and neg in answer_lower:
                # Check if they're in different contexts (simple check)
                pos_index = answer_lower.find(pos)
                neg_index = answer_lower.find(neg)
                if abs(pos_index - neg_index) < 100:  # Close proximity suggests contradiction
                    contradictions += 1
        
        consistency_score = max(1.0 - (contradictions * 0.3), 0.0)
        return consistency_score
    
    def _generate_improvement_suggestions(
        self,
        accuracy: float,
        completeness: float,
        clarity: float,
        relevance: float,
        consistency: float
    ) -> List[str]:
        """Generate improvement suggestions based on quality scores"""
        suggestions = []
        
        if accuracy < 0.6:
            suggestions.append("Improve accuracy by better aligning with source material")
        
        if completeness < 0.6:
            suggestions.append("Provide more complete information to fully address the question")
        
        if clarity < 0.6:
            suggestions.append("Improve clarity by using simpler language and better structure")
        
        if relevance < 0.6:
            suggestions.append("Focus more directly on answering the specific question asked")
        
        if consistency < 0.6:
            suggestions.append("Ensure internal consistency and avoid contradictory statements")
        
        if not suggestions:
            suggestions.append("Answer quality is good - no major improvements needed")
        
        return suggestions
    
    def _group_similar_questions(
        self,
        answers: List[EnhancedAnswer],
        similarity_threshold: float
    ) -> List[List[EnhancedAnswer]]:
        """Group similar questions together"""
        groups = []
        used_indices = set()
        
        for i, answer1 in enumerate(answers):
            if i in used_indices:
                continue
            
            group = [answer1]
            used_indices.add(i)
            
            for j, answer2 in enumerate(answers[i+1:], i+1):
                if j in used_indices:
                    continue
                
                similarity = self._calculate_question_similarity(answer1.question, answer2.question)
                if similarity >= similarity_threshold:
                    group.append(answer2)
                    used_indices.add(j)
            
            groups.append(group)
        
        return groups
    
    def _calculate_question_similarity(self, question1: str, question2: str) -> float:
        """Calculate similarity between two questions"""
        # Simple word overlap similarity
        words1 = set(question1.lower().split())
        words2 = set(question2.lower().split())
        
        # Remove stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'what', 'how', 'when', 'where', 'why', 'who'}
        words1 -= stop_words
        words2 -= stop_words
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _check_group_consistency(self, group: List[EnhancedAnswer]) -> Dict[str, Any]:
        """Check consistency within a group of similar questions"""
        conflicts = []
        consistency_scores = []
        
        for i, answer1 in enumerate(group):
            for answer2 in group[i+1:]:
                # Simple consistency check based on answer similarity
                answer_similarity = self._calculate_answer_similarity(answer1.answer, answer2.answer)
                consistency_scores.append(answer_similarity)
                
                if answer_similarity < 0.5:  # Threshold for conflict
                    conflicts.append((answer1.question, answer2.answer))
        
        avg_consistency = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 1.0
        
        return {
            'score': avg_consistency,
            'conflicts': conflicts
        }
    
    def _calculate_answer_similarity(self, answer1: str, answer2: str) -> float:
        """Calculate similarity between two answers"""
        # Simple word overlap similarity
        words1 = set(answer1.lower().split())
        words2 = set(answer2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def _generate_consistency_explanation(
        self,
        overall_consistency: float,
        conflicting_answers: List[Tuple[str, str]],
        group_count: int
    ) -> str:
        """Generate explanation for consistency check"""
        if overall_consistency >= 0.8 and not conflicting_answers:
            return f"High consistency across {group_count} question groups with no conflicts detected."
        elif overall_consistency >= 0.6:
            return f"Good consistency across {group_count} question groups with {len(conflicting_answers)} minor conflicts."
        else:
            return f"Lower consistency detected across {group_count} question groups with {len(conflicting_answers)} conflicts requiring review."
    
    def _make_answer_more_direct(self, answer: str) -> str:
        """Make answer more direct for simple questions"""
        # Remove unnecessary qualifiers
        qualifiers = ['perhaps', 'maybe', 'possibly', 'it seems that', 'it appears that']
        
        optimized = answer
        for qualifier in qualifiers:
            optimized = re.sub(rf'\b{qualifier}\b', '', optimized, flags=re.IGNORECASE)
        
        # Clean up extra spaces
        optimized = re.sub(r'\s+', ' ', optimized).strip()
        
        return optimized
    
    def _make_answer_more_structured(self, answer: str) -> str:
        """Make answer more structured for complex questions"""
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 2:
            return answer
        
        # Add structure indicators if missing
        structured_sentences = []
        for i, sentence in enumerate(sentences):
            if i == 0:
                structured_sentences.append(sentence)
            elif i == len(sentences) - 1:
                if not any(word in sentence.lower() for word in ['therefore', 'thus', 'in conclusion', 'finally']):
                    structured_sentences.append(f"Therefore, {sentence.lower()}")
                else:
                    structured_sentences.append(sentence)
            else:
                structured_sentences.append(sentence)
        
        return '. '.join(structured_sentences) + '.'
    
    def _improve_clarity(self, answer: str) -> str:
        """Improve answer clarity"""
        # Replace complex phrases with simpler ones
        replacements = {
            'in order to': 'to',
            'due to the fact that': 'because',
            'in the event that': 'if',
            'with regard to': 'about',
            'in accordance with': 'according to'
        }
        
        improved = answer
        for complex_phrase, simple_phrase in replacements.items():
            improved = re.sub(rf'\b{complex_phrase}\b', simple_phrase, improved, flags=re.IGNORECASE)
        
        return improved
    
    def _improve_structure(self, answer: str) -> str:
        """Improve answer structure"""
        # Ensure proper sentence endings
        if not answer.endswith(('.', '!', '?')):
            answer += '.'
        
        # Fix spacing issues
        answer = re.sub(r'\s+', ' ', answer)
        answer = re.sub(r'\s+([.!?])', r'\1', answer)
        
        return answer.strip()
    
    def _assess_semantic_coherence(self, answer: str) -> float:
        """Assess semantic coherence of the answer"""
        if not answer:
            return 0.0
        
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) <= 1:
            return 1.0  # Single sentence is coherent by default
        
        # Simple coherence assessment based on word overlap between adjacent sentences
        coherence_scores = []
        
        for i in range(len(sentences) - 1):
            words1 = set(sentences[i].lower().split())
            words2 = set(sentences[i + 1].lower().split())
            
            # Remove stop words
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            words1 -= stop_words
            words2 -= stop_words
            
            if words1 and words2:
                overlap = len(words1.intersection(words2))
                union = len(words1.union(words2))
                coherence_score = overlap / union if union > 0 else 0.0
                coherence_scores.append(coherence_score)
        
        return sum(coherence_scores) / len(coherence_scores) if coherence_scores else 1.0
    
    def _assess_factual_grounding(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess how well the answer is grounded in factual information from context"""
        if not context_chunks:
            return 0.5
        
        # Extract key facts from context (simple approach using noun phrases)
        context_facts = set()
        for chunk in context_chunks:
            content = chunk.get('content', '')
            # Simple fact extraction: look for patterns like "X is Y", "X costs Y", etc.
            fact_patterns = [
                r'(\w+(?:\s+\w+)*)\s+(?:is|are|costs?|equals?)\s+([^.]+)',
                r'(\w+(?:\s+\w+)*)\s+(?:provides?|includes?|covers?)\s+([^.]+)',
                r'(\w+(?:\s+\w+)*)\s+(?:requires?|needs?|must)\s+([^.]+)'
            ]
            
            for pattern in fact_patterns:
                matches = re.findall(pattern, content, re.IGNORECASE)
                for match in matches:
                    context_facts.add(f"{match[0].lower()} {match[1].lower()}")
        
        if not context_facts:
            return 0.5
        
        # Check how many facts from context are reflected in the answer
        answer_lower = answer.lower()
        grounded_facts = 0
        
        for fact in context_facts:
            # Simple check if key elements of the fact appear in the answer
            fact_words = fact.split()
            if len(fact_words) >= 2:
                key_words = fact_words[:2]  # Take first two words as key
                if all(word in answer_lower for word in key_words):
                    grounded_facts += 1
        
        grounding_ratio = grounded_facts / len(context_facts) if context_facts else 0.5
        return min(grounding_ratio * 1.5, 1.0)  # Scale up the ratio
    
    def _assess_response_completeness(
        self, 
        answer: EnhancedAnswer, 
        context_chunks: List[Dict[str, Any]]
    ) -> float:
        """Assess completeness of response including all components"""
        completeness_factors = []
        
        # Answer text completeness
        text_completeness = self._assess_completeness(answer.answer, answer.question)
        completeness_factors.append(('text', text_completeness, 0.4))
        
        # Source attribution completeness
        source_completeness = min(len(answer.source_attribution) / 3.0, 1.0)  # Optimal around 3 sources
        completeness_factors.append(('sources', source_completeness, 0.2))
        
        # Reasoning explanation completeness
        reasoning_completeness = 1.0 if len(answer.reasoning_explanation.analysis_steps) >= 2 else 0.7
        completeness_factors.append(('reasoning', reasoning_completeness, 0.2))
        
        # Clause references completeness
        clause_completeness = 1.0 if len(answer.clause_references) > 0 else 0.8
        completeness_factors.append(('clauses', clause_completeness, 0.1))
        
        # Confidence indicators completeness
        confidence_completeness = 1.0 if answer.confidence_indicators.overall_confidence > 0 else 0.5
        completeness_factors.append(('confidence', confidence_completeness, 0.1))
        
        # Calculate weighted completeness
        weighted_completeness = sum(
            score * weight for _, score, weight in completeness_factors
        )
        
        return weighted_completeness
    
    def _assess_citation_quality(self, answer: EnhancedAnswer) -> float:
        """Assess quality of citations and source attribution"""
        if not answer.source_attribution:
            return 0.3  # Low score for no citations
        
        citation_scores = []
        
        for attribution in answer.source_attribution:
            # Assess individual citation quality
            excerpt_quality = 1.0 if len(attribution.content_excerpt) > 20 else 0.7
            relevance_quality = attribution.relevance_score
            section_quality = 1.0 if attribution.document_section else 0.8
            
            citation_score = (excerpt_quality * 0.4 + relevance_quality * 0.4 + section_quality * 0.2)
            citation_scores.append(citation_score)
        
        # Average citation quality
        avg_citation_quality = sum(citation_scores) / len(citation_scores)
        
        # Bonus for having multiple good citations
        citation_count_bonus = min(len(answer.source_attribution) / 3.0, 1.0)
        
        return avg_citation_quality * citation_count_bonus
    
    def _assess_comparative_quality(
        self, 
        answer: EnhancedAnswer, 
        reference_answers: List[EnhancedAnswer]
    ) -> float:
        """Assess quality relative to reference answers"""
        if not reference_answers:
            return 1.0
        
        # Compare against reference answers
        quality_comparisons = []
        
        for ref_answer in reference_answers:
            # Compare answer length appropriateness
            length_ratio = len(answer.answer) / max(len(ref_answer.answer), 1)
            length_score = 1.0 if 0.8 <= length_ratio <= 1.2 else 0.8
            
            # Compare confidence levels
            confidence_diff = abs(answer.confidence_indicators.overall_confidence - 
                                ref_answer.confidence_indicators.overall_confidence)
            confidence_score = max(1.0 - confidence_diff, 0.5)
            
            # Compare source count
            source_ratio = len(answer.source_attribution) / max(len(ref_answer.source_attribution), 1)
            source_score = 1.0 if 0.7 <= source_ratio <= 1.3 else 0.8
            
            comparison_score = (length_score * 0.4 + confidence_score * 0.3 + source_score * 0.3)
            quality_comparisons.append(comparison_score)
        
        return sum(quality_comparisons) / len(quality_comparisons)
    
    def _generate_enhanced_improvement_suggestions(
        self,
        basic_metrics: QualityMetrics,
        semantic_coherence: float,
        factual_grounding: float,
        response_completeness: float,
        citation_quality: float,
        comparative_score: float
    ) -> List[str]:
        """Generate enhanced improvement suggestions"""
        suggestions = list(basic_metrics.improvement_suggestions)
        
        if semantic_coherence < 0.6:
            suggestions.append("Improve semantic coherence between sentences")
        
        if factual_grounding < 0.6:
            suggestions.append("Better ground the answer in factual information from sources")
        
        if response_completeness < 0.7:
            suggestions.append("Provide more complete response with better source attribution")
        
        if citation_quality < 0.6:
            suggestions.append("Improve citation quality with more relevant excerpts and section references")
        
        if comparative_score < 0.8:
            suggestions.append("Align response characteristics with established quality patterns")
        
        # Remove duplicates while preserving order
        seen = set()
        unique_suggestions = []
        for suggestion in suggestions:
            if suggestion not in seen:
                unique_suggestions.append(suggestion)
                seen.add(suggestion)
        
        return unique_suggestions
    
    async def optimize_answer_for_domain(
        self,
        answer: EnhancedAnswer,
        domain: str,
        target_audience: str = "general"
    ) -> EnhancedAnswer:
        """
        Optimize answer for specific domain and target audience
        
        Args:
            answer: Enhanced answer to optimize
            domain: Domain (insurance, legal, hr, compliance)
            target_audience: Target audience (general, expert, beginner)
            
        Returns:
            Domain-optimized enhanced answer
        """
        try:
            # Domain-specific optimization rules
            domain_rules = {
                'insurance': {
                    'required_elements': ['coverage', 'limits', 'deductible', 'exclusions'],
                    'preferred_length': (150, 400),
                    'technical_level': 'moderate'
                },
                'legal': {
                    'required_elements': ['statute', 'regulation', 'precedent', 'liability'],
                    'preferred_length': (200, 500),
                    'technical_level': 'high'
                },
                'hr': {
                    'required_elements': ['policy', 'procedure', 'employee rights', 'compliance'],
                    'preferred_length': (100, 300),
                    'technical_level': 'low'
                },
                'compliance': {
                    'required_elements': ['requirement', 'standard', 'audit', 'violation'],
                    'preferred_length': (150, 350),
                    'technical_level': 'moderate'
                }
            }
            
            rules = domain_rules.get(domain.lower(), domain_rules['insurance'])
            
            # Optimize answer text for domain
            optimized_text = self._optimize_text_for_domain(
                answer.answer, rules, target_audience
            )
            
            # Update processing metadata
            optimization_metadata = {
                'domain': domain,
                'target_audience': target_audience,
                'rules_applied': rules,
                'original_length': len(answer.answer),
                'optimized_length': len(optimized_text)
            }
            
            # Create optimized answer
            optimized_answer = EnhancedAnswer(
                question=answer.question,
                answer=optimized_text,
                confidence_indicators=answer.confidence_indicators,
                source_attribution=answer.source_attribution,
                reasoning_explanation=answer.reasoning_explanation,
                clause_references=answer.clause_references,
                answer_quality_score=answer.answer_quality_score,
                processing_metadata={
                    **answer.processing_metadata,
                    'domain_optimization': optimization_metadata
                },
                token_usage=answer.token_usage
            )
            
            return optimized_answer
            
        except Exception as e:
            logger.error(f"Error optimizing answer for domain: {str(e)}", exc_info=True)
            return answer  # Return original if optimization fails
    
    def _optimize_text_for_domain(
        self, 
        text: str, 
        domain_rules: Dict[str, Any], 
        target_audience: str
    ) -> str:
        """Optimize text for specific domain rules and audience"""
        optimized = text
        
        # Adjust technical level based on audience
        if target_audience == "beginner":
            # Simplify technical terms
            technical_replacements = {
                'pursuant to': 'according to',
                'heretofore': 'previously',
                'aforementioned': 'mentioned above',
                'notwithstanding': 'despite',
                'whereas': 'while'
            }
            
            for technical, simple in technical_replacements.items():
                optimized = re.sub(rf'\b{technical}\b', simple, optimized, flags=re.IGNORECASE)
        
        elif target_audience == "expert":
            # Ensure technical precision
            # This would involve more sophisticated domain-specific terminology
            pass
        
        # Ensure required elements are present
        required_elements = domain_rules.get('required_elements', [])
        missing_elements = []
        
        for element in required_elements:
            if element.lower() not in optimized.lower():
                missing_elements.append(element)
        
        # Add note about missing elements if any
        if missing_elements and len(missing_elements) <= 2:
            optimized += f" Note: Consider reviewing {', '.join(missing_elements)} aspects for completeness."
        
        # Adjust length to preferred range
        preferred_length = domain_rules.get('preferred_length', (100, 300))
        if len(optimized) > preferred_length[1]:
            optimized = self._optimize_by_length(optimized, preferred_length)
        
        return optimized

# Global instance
response_optimizer = ResponseOptimizer()