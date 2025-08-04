"""
Enhanced response formatting service for structured answer generation
"""

import re
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from ..core.logging import logger
from ..models.schemas import (
    EnhancedAnswer,
    SourceAttribution,
    ClauseReference,
    ConfidenceIndicators,
    ReasoningExplanation,
    TokenUsageInfo
)

class AnswerQualityMetric(Enum):
    """Metrics for answer quality assessment"""
    COMPLETENESS = "completeness"
    ACCURACY = "accuracy"
    CLARITY = "clarity"
    RELEVANCE = "relevance"
    CONSISTENCY = "consistency"

@dataclass
class QualityAssessment:
    """Data class for quality assessment results"""
    metric: AnswerQualityMetric
    score: float
    explanation: str
    evidence: List[str]

class ResponseFormatter:
    """Service for enhanced response formatting with detailed attribution and analysis"""
    
    def __init__(self):
        # Patterns for extracting structured information from LLM responses
        self.confidence_patterns = {
            'high': [r'\bhigh\s+confidence\b', r'\bvery\s+confident\b', r'\bcertain\b', r'\bdefinitive\b'],
            'medium': [r'\bmedium\s+confidence\b', r'\bmoderately\s+confident\b', r'\blikely\b', r'\bprobably\b'],
            'low': [r'\blow\s+confidence\b', r'\buncertain\b', r'\bmay\s+be\b', r'\bpossibly\b']
        }
        
        # Clause reference patterns for different document types
        self.clause_patterns = {
            'section': r'(?:section|sec\.?)\s*(\d+(?:\.\d+)*)',
            'article': r'(?:article|art\.?)\s*(\d+(?:\.\d+)*)',
            'paragraph': r'(?:paragraph|para\.?|¶)\s*(\d+(?:\.\d+)*)',
            'clause': r'(?:clause|cl\.?)\s*(\d+(?:\.\d+)*)',
            'page': r'(?:page|p\.?|pg\.?)\s*(\d+)',
            'subsection': r'(?:subsection|subsec\.?)\s*(\d+(?:\.\d+)*)',
            'policy': r'(?:policy|pol\.?)\s*(\w+(?:\.\w+)*)',
            'provision': r'(?:provision|prov\.?)\s*(\d+(?:\.\d+)*)'
        }
        
        # Quality assessment thresholds
        self.quality_thresholds = {
            'excellent': 0.9,
            'good': 0.75,
            'fair': 0.6,
            'poor': 0.4
        }
    
    async def format_enhanced_answer(
        self,
        question: str,
        raw_llm_response: str,
        context_chunks: List[Dict[str, Any]],
        processing_metadata: Dict[str, Any],
        token_usage: Optional[TokenUsageInfo] = None
    ) -> EnhancedAnswer:
        """
        Format a raw LLM response into an enhanced answer with detailed attribution
        
        Args:
            question: Original question
            raw_llm_response: Raw response from LLM
            context_chunks: Context chunks used for generation
            processing_metadata: Processing metadata
            token_usage: Token usage information
            
        Returns:
            Enhanced answer with detailed formatting
        """
        start_time = time.time()
        
        try:
            # Parse the structured LLM response
            parsed_response = self._parse_structured_response(raw_llm_response)
            
            # Extract the main answer
            answer = parsed_response.get('answer', raw_llm_response)
            
            # Generate detailed confidence indicators
            confidence_indicators = self._generate_confidence_indicators(
                parsed_response, context_chunks, answer
            )
            
            # Create source attribution
            source_attribution = self._create_source_attribution(
                context_chunks, parsed_response, answer
            )
            
            # Generate reasoning explanation
            reasoning_explanation = self._generate_reasoning_explanation(
                parsed_response, question, context_chunks
            )
            
            # Extract and format clause references
            clause_references = self._extract_clause_references(
                parsed_response, answer, context_chunks
            )
            
            # Calculate answer quality score
            answer_quality_score = await self._calculate_answer_quality_score(
                answer, question, context_chunks, parsed_response
            )
            
            # Prepare processing metadata
            enhanced_metadata = {
                **processing_metadata,
                'formatting_time': time.time() - start_time,
                'response_length': len(answer),
                'source_count': len(source_attribution),
                'clause_count': len(clause_references),
                'confidence_level': self._get_confidence_level(confidence_indicators.overall_confidence)
            }
            
            return EnhancedAnswer(
                question=question,
                answer=answer,
                confidence_indicators=confidence_indicators,
                source_attribution=source_attribution,
                reasoning_explanation=reasoning_explanation,
                clause_references=clause_references,
                answer_quality_score=answer_quality_score,
                processing_metadata=enhanced_metadata,
                token_usage=token_usage
            )
            
        except Exception as e:
            logger.error(f"Error formatting enhanced answer: {str(e)}", exc_info=True)
            # Return a basic enhanced answer as fallback
            return self._create_fallback_enhanced_answer(
                question, raw_llm_response, context_chunks, processing_metadata, token_usage
            )
    
    def _parse_structured_response(self, raw_response: str) -> Dict[str, Any]:
        """
        Parse structured response from LLM based on expected format
        
        Args:
            raw_response: Raw LLM response
            
        Returns:
            Parsed response components
        """
        parsed = {}
        
        # Define section patterns
        section_patterns = {
            'answer': r'ANSWER:\s*(.*?)(?=\n(?:CONFIDENCE|REASONING|CLAUSE_REFERENCES|COVERAGE_IMPLICATIONS|$))',
            'confidence': r'CONFIDENCE:\s*(.*?)(?=\n(?:REASONING|CLAUSE_REFERENCES|COVERAGE_IMPLICATIONS|ANSWER|$))',
            'reasoning': r'REASONING:\s*(.*?)(?=\n(?:CLAUSE_REFERENCES|COVERAGE_IMPLICATIONS|CONFIDENCE|ANSWER|$))',
            'clause_references': r'CLAUSE_REFERENCES:\s*(.*?)(?=\n(?:COVERAGE_IMPLICATIONS|CONFIDENCE|REASONING|ANSWER|$))',
            'coverage_implications': r'COVERAGE_IMPLICATIONS:\s*(.*?)(?=\n(?:REGULATORY_NOTES|CONFIDENCE|$))',
            'legal_implications': r'LEGAL_IMPLICATIONS:\s*(.*?)(?=\n(?:COMPLIANCE_NOTES|CONFIDENCE|$))',
            'employee_implications': r'EMPLOYEE_IMPLICATIONS:\s*(.*?)(?=\n(?:COMPLIANCE_NOTES|CONFIDENCE|$))',
            'compliance_requirements': r'COMPLIANCE_REQUIREMENTS:\s*(.*?)(?=\n(?:RISK_ASSESSMENT|CONFIDENCE|$))',
            'additional_context': r'ADDITIONAL_CONTEXT:\s*(.*?)(?=\n(?:LIMITATIONS|CONFIDENCE|$))',
            'limitations': r'LIMITATIONS:\s*(.*?)(?=\n(?:CONFIDENCE|REASONING|$))'
        }
        
        for section, pattern in section_patterns.items():
            match = re.search(pattern, raw_response, re.DOTALL | re.IGNORECASE)
            if match:
                parsed[section] = match.group(1).strip()
        
        # If no structured format found, treat entire response as answer
        if not parsed.get('answer'):
            parsed['answer'] = raw_response.strip()
        
        return parsed
    
    def _generate_confidence_indicators(
        self,
        parsed_response: Dict[str, Any],
        context_chunks: List[Dict[str, Any]],
        answer: str
    ) -> ConfidenceIndicators:
        """
        Generate detailed confidence indicators
        
        Args:
            parsed_response: Parsed LLM response
            context_chunks: Context chunks
            answer: Generated answer
            
        Returns:
            Detailed confidence indicators
        """
        # Extract confidence from parsed response
        confidence_text = parsed_response.get('confidence', 'Medium').lower()
        
        # Map confidence text to numerical score
        overall_confidence = self._map_confidence_text_to_score(confidence_text)
        
        # Assess source quality
        source_quality = self._assess_source_quality(context_chunks)
        
        # Assess answer completeness
        answer_completeness = self._assess_answer_completeness(answer, parsed_response)
        
        # Assess reasoning clarity
        reasoning_clarity = self._assess_reasoning_clarity(parsed_response.get('reasoning', ''))
        
        # Assess factual consistency
        factual_consistency = self._assess_factual_consistency(answer, context_chunks)
        
        # Generate confidence explanation
        confidence_explanation = self._generate_confidence_explanation(
            overall_confidence, source_quality, answer_completeness, 
            reasoning_clarity, factual_consistency, confidence_text
        )
        
        return ConfidenceIndicators(
            overall_confidence=overall_confidence,
            source_quality=source_quality,
            answer_completeness=answer_completeness,
            reasoning_clarity=reasoning_clarity,
            factual_consistency=factual_consistency,
            confidence_explanation=confidence_explanation
        )
    
    def _create_source_attribution(
        self,
        context_chunks: List[Dict[str, Any]],
        parsed_response: Dict[str, Any],
        answer: str
    ) -> List[SourceAttribution]:
        """
        Create detailed source attribution
        
        Args:
            context_chunks: Context chunks used
            parsed_response: Parsed LLM response
            answer: Generated answer
            
        Returns:
            List of source attributions
        """
        attributions = []
        
        for chunk in context_chunks:
            # Extract relevant excerpt from chunk
            excerpt = self._extract_relevant_excerpt(chunk.get('content', ''), answer)
            
            # Determine document section
            metadata = chunk.get('metadata', {})
            document_section = self._determine_document_section(metadata)
            
            # Calculate relevance score
            relevance_score = chunk.get('similarity_score', 0.0)
            
            attribution = SourceAttribution(
                chunk_id=chunk.get('chunk_id', ''),
                content_excerpt=excerpt,
                document_section=document_section,
                relevance_score=relevance_score,
                metadata=metadata
            )
            
            attributions.append(attribution)
        
        # Sort by relevance score
        attributions.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return attributions
    
    def _generate_reasoning_explanation(
        self,
        parsed_response: Dict[str, Any],
        question: str,
        context_chunks: List[Dict[str, Any]]
    ) -> ReasoningExplanation:
        """
        Generate detailed reasoning explanation
        
        Args:
            parsed_response: Parsed LLM response
            question: Original question
            context_chunks: Context chunks
            
        Returns:
            Detailed reasoning explanation
        """
        reasoning_text = parsed_response.get('reasoning', '')
        
        # Extract analysis steps
        analysis_steps = self._extract_analysis_steps(reasoning_text)
        
        # Identify key factors
        key_factors = self._identify_key_factors(reasoning_text, question)
        
        # Extract assumptions
        assumptions_made = self._extract_assumptions(reasoning_text)
        
        # Identify alternative interpretations
        alternative_interpretations = self._identify_alternatives(reasoning_text)
        
        # Extract limitations
        limitations = self._extract_limitations(reasoning_text, parsed_response)
        
        return ReasoningExplanation(
            analysis_steps=analysis_steps,
            key_factors=key_factors,
            assumptions_made=assumptions_made,
            alternative_interpretations=alternative_interpretations,
            limitations=limitations
        )
    
    def _extract_clause_references(
        self,
        parsed_response: Dict[str, Any],
        answer: str,
        context_chunks: List[Dict[str, Any]]
    ) -> List[ClauseReference]:
        """
        Extract and format clause references
        
        Args:
            parsed_response: Parsed LLM response
            answer: Generated answer
            context_chunks: Context chunks
            
        Returns:
            List of clause references
        """
        clause_references = []
        
        # Get clause references from parsed response
        clause_text = parsed_response.get('clause_references', '')
        
        # Extract references from answer text as well
        combined_text = f"{clause_text} {answer}"
        
        for clause_type, pattern in self.clause_patterns.items():
            matches = re.finditer(pattern, combined_text, re.IGNORECASE)
            
            for match in matches:
                clause_id = match.group(1)
                
                # Find the full clause text in context
                clause_full_text = self._find_clause_text(clause_id, clause_type, context_chunks)
                
                # Generate relevance explanation
                relevance_explanation = self._generate_clause_relevance_explanation(
                    clause_id, clause_type, answer, clause_full_text
                )
                
                # Determine section reference
                section_reference = self._determine_clause_section(clause_id, clause_type, context_chunks)
                
                clause_ref = ClauseReference(
                    clause_id=f"{clause_type}_{clause_id}",
                    clause_text=clause_full_text,
                    clause_type=clause_type,
                    section_reference=section_reference,
                    relevance_explanation=relevance_explanation
                )
                
                clause_references.append(clause_ref)
        
        # Remove duplicates
        unique_clauses = []
        seen_ids = set()
        for clause in clause_references:
            if clause.clause_id not in seen_ids:
                unique_clauses.append(clause)
                seen_ids.add(clause.clause_id)
        
        return unique_clauses
    
    async def _calculate_answer_quality_score(
        self,
        answer: str,
        question: str,
        context_chunks: List[Dict[str, Any]],
        parsed_response: Dict[str, Any]
    ) -> float:
        """
        Calculate overall answer quality score
        
        Args:
            answer: Generated answer
            question: Original question
            context_chunks: Context chunks
            parsed_response: Parsed response
            
        Returns:
            Quality score (0-1)
        """
        quality_assessments = []
        
        # Assess completeness
        completeness_score = self._assess_completeness(answer, question, parsed_response)
        quality_assessments.append(QualityAssessment(
            AnswerQualityMetric.COMPLETENESS, completeness_score,
            "Assessment of answer completeness", []
        ))
        
        # Assess accuracy
        accuracy_score = self._assess_accuracy(answer, context_chunks)
        quality_assessments.append(QualityAssessment(
            AnswerQualityMetric.ACCURACY, accuracy_score,
            "Assessment of answer accuracy", []
        ))
        
        # Assess clarity
        clarity_score = self._assess_clarity(answer)
        quality_assessments.append(QualityAssessment(
            AnswerQualityMetric.CLARITY, clarity_score,
            "Assessment of answer clarity", []
        ))
        
        # Assess relevance
        relevance_score = self._assess_relevance(answer, question)
        quality_assessments.append(QualityAssessment(
            AnswerQualityMetric.RELEVANCE, relevance_score,
            "Assessment of answer relevance", []
        ))
        
        # Assess consistency
        consistency_score = self._assess_consistency(answer, context_chunks)
        quality_assessments.append(QualityAssessment(
            AnswerQualityMetric.CONSISTENCY, consistency_score,
            "Assessment of answer consistency", []
        ))
        
        # Calculate weighted average
        weights = {
            AnswerQualityMetric.COMPLETENESS: 0.25,
            AnswerQualityMetric.ACCURACY: 0.30,
            AnswerQualityMetric.CLARITY: 0.20,
            AnswerQualityMetric.RELEVANCE: 0.15,
            AnswerQualityMetric.CONSISTENCY: 0.10
        }
        
        weighted_score = sum(
            assessment.score * weights[assessment.metric]
            for assessment in quality_assessments
        )
        
        return min(max(weighted_score, 0.0), 1.0)
    
    # Helper methods for quality assessment
    def _map_confidence_text_to_score(self, confidence_text: str) -> float:
        """Map confidence text to numerical score"""
        confidence_text = confidence_text.lower()
        
        for level, patterns in self.confidence_patterns.items():
            for pattern in patterns:
                if re.search(pattern, confidence_text):
                    if level == 'high':
                        return 0.9
                    elif level == 'medium':
                        return 0.7
                    elif level == 'low':
                        return 0.4
        
        # Default to medium confidence
        return 0.7
    
    def _assess_source_quality(self, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess quality of source material"""
        if not context_chunks:
            return 0.0
        
        # Factors: number of sources, relevance scores, content length
        avg_relevance = sum(chunk.get('similarity_score', 0.0) for chunk in context_chunks) / len(context_chunks)
        source_count_factor = min(len(context_chunks) / 5.0, 1.0)  # Optimal around 5 sources
        
        return (avg_relevance * 0.7) + (source_count_factor * 0.3)
    
    def _assess_answer_completeness(self, answer: str, parsed_response: Dict[str, Any]) -> float:
        """Assess completeness of the answer"""
        # Factors: answer length, presence of reasoning, clause references
        length_factor = min(len(answer) / 500.0, 1.0)  # Optimal around 500 chars
        reasoning_factor = 1.0 if parsed_response.get('reasoning') else 0.5
        clause_factor = 1.0 if parsed_response.get('clause_references') else 0.8
        
        return (length_factor * 0.4) + (reasoning_factor * 0.4) + (clause_factor * 0.2)
    
    def _assess_reasoning_clarity(self, reasoning: str) -> float:
        """Assess clarity of reasoning"""
        if not reasoning:
            return 0.5
        
        # Simple heuristics for clarity
        sentence_count = len(re.findall(r'[.!?]+', reasoning))
        word_count = len(reasoning.split())
        
        # Optimal reasoning has 3-8 sentences and 50-300 words
        sentence_factor = 1.0 if 3 <= sentence_count <= 8 else 0.7
        word_factor = 1.0 if 50 <= word_count <= 300 else 0.8
        
        return (sentence_factor * 0.6) + (word_factor * 0.4)
    
    def _assess_factual_consistency(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess factual consistency with sources"""
        # Simple keyword overlap assessment
        if not context_chunks:
            return 0.5
        
        answer_words = set(answer.lower().split())
        context_words = set()
        
        for chunk in context_chunks:
            content = chunk.get('content', '')
            context_words.update(content.lower().split())
        
        if not context_words:
            return 0.5
        
        overlap = len(answer_words.intersection(context_words))
        overlap_ratio = overlap / len(answer_words) if answer_words else 0
        
        return min(overlap_ratio * 2.0, 1.0)  # Scale up the ratio
    
    def _generate_confidence_explanation(
        self, overall: float, source: float, completeness: float,
        clarity: float, consistency: float, confidence_text: str
    ) -> str:
        """Generate explanation for confidence assessment"""
        explanations = []
        
        if overall >= 0.8:
            explanations.append("High confidence based on strong source material and comprehensive analysis")
        elif overall >= 0.6:
            explanations.append("Medium confidence with good supporting evidence")
        else:
            explanations.append("Lower confidence due to limited or unclear source material")
        
        if source < 0.6:
            explanations.append("Source quality could be improved")
        if completeness < 0.6:
            explanations.append("Answer may lack some important details")
        if clarity < 0.6:
            explanations.append("Reasoning could be clearer")
        if consistency < 0.6:
            explanations.append("Some inconsistencies with source material detected")
        
        return ". ".join(explanations) + "."
    
    def _extract_relevant_excerpt(self, content: str, answer: str, max_length: int = 200) -> str:
        """Extract most relevant excerpt from content"""
        if not content:
            return ""
        
        # Simple approach: find sentences that share words with the answer
        answer_words = set(answer.lower().split())
        sentences = re.split(r'[.!?]+', content)
        
        best_sentence = ""
        best_score = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_words = set(sentence.lower().split())
            overlap = len(answer_words.intersection(sentence_words))
            
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
        
        # Truncate if too long
        if len(best_sentence) > max_length:
            best_sentence = best_sentence[:max_length] + "..."
        
        return best_sentence or content[:max_length] + ("..." if len(content) > max_length else "")
    
    def _determine_document_section(self, metadata: Dict[str, Any]) -> Optional[str]:
        """Determine document section from metadata"""
        section_keys = ['page', 'section', 'chapter', 'part', 'article']
        
        for key in section_keys:
            if key in metadata and metadata[key]:
                return f"{key.title()} {metadata[key]}"
        
        return None
    
    def _extract_analysis_steps(self, reasoning_text: str) -> List[str]:
        """Extract analysis steps from reasoning text"""
        if not reasoning_text:
            return []
        
        # Look for numbered or bulleted steps
        steps = []
        
        # Pattern for numbered steps
        numbered_steps = re.findall(r'(?:^|\n)\s*(\d+\.?\s+[^.\n]+(?:\.[^.\n]*)*)', reasoning_text, re.MULTILINE)
        if numbered_steps:
            steps.extend([step.strip() for step in numbered_steps])
        
        # If no numbered steps, split by sentences
        if not steps:
            sentences = re.split(r'[.!?]+', reasoning_text)
            steps = [sentence.strip() for sentence in sentences if sentence.strip()]
        
        return steps[:10]  # Limit to 10 steps
    
    def _identify_key_factors(self, reasoning_text: str, question: str) -> List[str]:
        """Identify key factors from reasoning"""
        factors = []
        
        # Look for key factor indicators
        factor_patterns = [
            r'(?:key factor|important factor|main consideration|primary concern):\s*([^.\n]+)',
            r'(?:because|due to|given that|considering that)\s+([^.\n]+)',
            r'(?:the main|the primary|the key)\s+([^.\n]+)'
        ]
        
        for pattern in factor_patterns:
            matches = re.findall(pattern, reasoning_text, re.IGNORECASE)
            factors.extend([match.strip() for match in matches])
        
        return factors[:5]  # Limit to 5 factors
    
    def _extract_assumptions(self, reasoning_text: str) -> List[str]:
        """Extract assumptions from reasoning"""
        assumptions = []
        
        assumption_patterns = [
            r'(?:assuming|assumption|presume|suppose)\s+(?:that\s+)?([^.\n]+)',
            r'(?:if we assume|if it is assumed)\s+(?:that\s+)?([^.\n]+)'
        ]
        
        for pattern in assumption_patterns:
            matches = re.findall(pattern, reasoning_text, re.IGNORECASE)
            assumptions.extend([match.strip() for match in matches])
        
        return assumptions[:3]  # Limit to 3 assumptions
    
    def _identify_alternatives(self, reasoning_text: str) -> List[str]:
        """Identify alternative interpretations"""
        alternatives = []
        
        alternative_patterns = [
            r'(?:alternatively|another interpretation|could also mean|might also)\s+([^.\n]+)',
            r'(?:however|on the other hand|conversely)\s+([^.\n]+)'
        ]
        
        for pattern in alternative_patterns:
            matches = re.findall(pattern, reasoning_text, re.IGNORECASE)
            alternatives.extend([match.strip() for match in matches])
        
        return alternatives[:3]  # Limit to 3 alternatives
    
    def _extract_limitations(self, reasoning_text: str, parsed_response: Dict[str, Any]) -> List[str]:
        """Extract limitations from reasoning"""
        limitations = []
        
        # Check for explicit limitations section
        limitations_text = parsed_response.get('limitations', '')
        if limitations_text:
            limitation_sentences = re.split(r'[.!?]+', limitations_text)
            limitations.extend([sent.strip() for sent in limitation_sentences if sent.strip()])
        
        # Look for limitation indicators in reasoning
        limitation_patterns = [
            r'(?:limitation|constraint|caveat|however|but)\s+([^.\n]+)',
            r'(?:unclear|uncertain|ambiguous|insufficient)\s+([^.\n]+)'
        ]
        
        for pattern in limitation_patterns:
            matches = re.findall(pattern, reasoning_text, re.IGNORECASE)
            limitations.extend([match.strip() for match in matches])
        
        return limitations[:5]  # Limit to 5 limitations
    
    def _find_clause_text(self, clause_id: str, clause_type: str, context_chunks: List[Dict[str, Any]]) -> str:
        """Find full clause text in context chunks"""
        # Search for the clause in context chunks
        for chunk in context_chunks:
            content = chunk.get('content', '')
            
            # Look for the clause pattern in content
            pattern = rf'(?:{clause_type}\.?\s*{re.escape(clause_id)}[:\s]+)([^.\n]+(?:\.[^.\n]*)*)'
            match = re.search(pattern, content, re.IGNORECASE)
            
            if match:
                return match.group(1).strip()
        
        return f"{clause_type.title()} {clause_id}"
    
    def _generate_clause_relevance_explanation(
        self, clause_id: str, clause_type: str, answer: str, clause_text: str
    ) -> str:
        """Generate explanation for clause relevance"""
        return f"This {clause_type} is referenced in the answer and provides supporting information for the response."
    
    def _determine_clause_section(
        self, clause_id: str, clause_type: str, context_chunks: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Determine section reference for clause"""
        # Look for section information in chunk metadata
        for chunk in context_chunks:
            content = chunk.get('content', '')
            if clause_id in content:
                metadata = chunk.get('metadata', {})
                return self._determine_document_section(metadata)
        
        return None
    
    def _assess_completeness(self, answer: str, question: str, parsed_response: Dict[str, Any]) -> float:
        """Assess answer completeness"""
        return self._assess_answer_completeness(answer, parsed_response)
    
    def _assess_accuracy(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess answer accuracy"""
        return self._assess_factual_consistency(answer, context_chunks)
    
    def _assess_clarity(self, answer: str) -> float:
        """Assess answer clarity"""
        # Simple heuristics for clarity
        sentence_count = len(re.findall(r'[.!?]+', answer))
        word_count = len(answer.split())
        
        if word_count == 0:
            return 0.0
        
        avg_sentence_length = word_count / max(sentence_count, 1)
        
        # Optimal sentence length is 15-25 words
        length_score = 1.0 if 15 <= avg_sentence_length <= 25 else 0.8
        
        # Check for clear structure
        structure_score = 1.0 if sentence_count >= 2 else 0.7
        
        return (length_score * 0.6) + (structure_score * 0.4)
    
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
        
        return min(relevance_ratio * 1.5, 1.0)  # Scale up the ratio
    
    def _assess_consistency(self, answer: str, context_chunks: List[Dict[str, Any]]) -> float:
        """Assess answer consistency"""
        return self._assess_factual_consistency(answer, context_chunks)
    
    def _get_confidence_level(self, confidence_score: float) -> str:
        """Get confidence level description"""
        if confidence_score >= 0.8:
            return "High"
        elif confidence_score >= 0.6:
            return "Medium"
        else:
            return "Low"
    
    def _create_fallback_enhanced_answer(
        self,
        question: str,
        raw_response: str,
        context_chunks: List[Dict[str, Any]],
        processing_metadata: Dict[str, Any],
        token_usage: Optional[TokenUsageInfo]
    ) -> EnhancedAnswer:
        """Create a fallback enhanced answer when parsing fails"""
        
        # Basic confidence indicators
        confidence_indicators = ConfidenceIndicators(
            overall_confidence=0.5,
            source_quality=0.5,
            answer_completeness=0.5,
            reasoning_clarity=0.5,
            factual_consistency=0.5,
            confidence_explanation="Fallback confidence assessment due to parsing error"
        )
        
        # Basic source attribution
        source_attribution = [
            SourceAttribution(
                chunk_id=chunk.get('chunk_id', ''),
                content_excerpt=chunk.get('content', '')[:200] + "...",
                document_section=None,
                relevance_score=chunk.get('similarity_score', 0.0),
                metadata=chunk.get('metadata', {})
            )
            for chunk in context_chunks[:3]  # Limit to top 3
        ]
        
        # Basic reasoning explanation
        reasoning_explanation = ReasoningExplanation(
            analysis_steps=["Answer generated from available context"],
            key_factors=["Available document content"],
            assumptions_made=[],
            alternative_interpretations=[],
            limitations=["Limited analysis due to processing error"]
        )
        
        return EnhancedAnswer(
            question=question,
            answer=raw_response,
            confidence_indicators=confidence_indicators,
            source_attribution=source_attribution,
            reasoning_explanation=reasoning_explanation,
            clause_references=[],
            answer_quality_score=0.5,
            processing_metadata={**processing_metadata, 'fallback_used': True},
            token_usage=token_usage
        )

# Global instance
response_formatter = ResponseFormatter()