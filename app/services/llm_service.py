"""
LLM service for query processing and answer generation
"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
import openai
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.config import settings
from ..core.logging import logger

class LLMService:
    """Service for LLM-powered query processing and answer generation"""
    
    def __init__(self):
        # Initialize OpenAI client
        openai.api_key = settings.OPENAI_API_KEY
        self.model = settings.OPENAI_MODEL
        self.max_tokens = 4096
        self.temperature = 0.1  # Low temperature for consistent, factual answers
    
    def _create_system_prompt(self) -> str:
        """Create system prompt for the LLM"""
        return """You are an intelligent document analysis assistant specializing in insurance, legal, HR, and compliance documents. 

Your role is to:
1. Analyze provided document chunks and answer questions accurately
2. Provide clear, concise, and factual answers based solely on the provided context
3. Explain your reasoning and cite specific clauses or sections when possible
4. Indicate confidence level in your answers
5. State clearly when information is not available in the provided context

Guidelines:
- Be precise and professional in your responses
- Use specific terms and definitions from the documents
- Provide clause references when applicable
- If uncertain, express appropriate caveats
- Do not make assumptions beyond what's explicitly stated in the documents"""

    def _create_query_prompt(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Create prompt for query processing
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            
        Returns:
            Formatted prompt
        """
        # Format context chunks
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            chunk_content = chunk.get('content', '')
            metadata = chunk.get('metadata', {})
            
            context_text += f"\n--- Context Chunk {i} ---\n"
            context_text += f"Content: {chunk_content}\n"
            
            if metadata:
                context_text += f"Source: {metadata}\n"
        
        prompt = f"""Based on the following document context, please answer the question accurately and provide reasoning for your answer.

QUESTION: {question}

DOCUMENT CONTEXT:{context_text}

Please provide your answer in the following format:
ANSWER: [Your detailed answer based on the context]
CONFIDENCE: [High/Medium/Low based on clarity of information in context]
REASONING: [Explain how you arrived at this answer, citing specific parts of the context]
CLAUSE_REFERENCES: [List any specific clauses, sections, or terms referenced]

If the context doesn't contain sufficient information to answer the question, please state that clearly."""

        return prompt
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def process_query(self, question: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process a query using LLM
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            
        Returns:
            Processed answer with metadata
        """
        start_time = time.time()
        
        try:
            # Create prompts
            system_prompt = self._create_system_prompt()
            query_prompt = self._create_query_prompt(question, context_chunks)
            
            # Call OpenAI API
            response = await openai.ChatCompletion.acreate(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query_prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Extract response
            raw_answer = response.choices[0].message.content
            processing_time = time.time() - start_time
            
            # Parse structured response
            parsed_answer = self._parse_llm_response(raw_answer)
            
            # Calculate confidence score
            confidence_score = self._calculate_confidence_score(
                parsed_answer.get('confidence', 'Medium'),
                len(context_chunks),
                processing_time
            )
            
            result = {
                "question": question,
                "answer": parsed_answer.get('answer', raw_answer),
                "confidence_score": confidence_score,
                "source_chunks": context_chunks,
                "reasoning": parsed_answer.get('reasoning', ''),
                "clause_references": parsed_answer.get('clause_references', []),
                "processing_time": processing_time,
                "model_used": self.model,
                "raw_response": raw_answer
            }
            
            logger.info(f"Processed query in {processing_time:.2f}s with confidence {confidence_score:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to process query: {str(e)}")
            processing_time = time.time() - start_time
            
            return {
                "question": question,
                "answer": f"Error processing query: {str(e)}",
                "confidence_score": 0.0,
                "source_chunks": context_chunks,
                "reasoning": "Error occurred during processing",
                "clause_references": [],
                "processing_time": processing_time,
                "model_used": self.model,
                "error": str(e)
            }
    
    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """
        Parse structured LLM response
        
        Args:
            response: Raw LLM response
            
        Returns:
            Parsed response components
        """
        result = {
            "answer": "",
            "confidence": "Medium",
            "reasoning": "",
            "clause_references": []
        }
        
        try:
            lines = response.strip().split('\n')
            current_section = None
            current_content = []
            
            for line in lines:
                line = line.strip()
                
                if line.startswith('ANSWER:'):
                    if current_section and current_content:
                        result[current_section] = '\n'.join(current_content).strip()
                    current_section = 'answer'
                    current_content = [line[7:].strip()]
                elif line.startswith('CONFIDENCE:'):
                    if current_section and current_content:
                        result[current_section] = '\n'.join(current_content).strip()
                    current_section = 'confidence'
                    current_content = [line[11:].strip()]
                elif line.startswith('REASONING:'):
                    if current_section and current_content:
                        result[current_section] = '\n'.join(current_content).strip()
                    current_section = 'reasoning'
                    current_content = [line[10:].strip()]
                elif line.startswith('CLAUSE_REFERENCES:'):
                    if current_section and current_content:
                        result[current_section] = '\n'.join(current_content).strip()
                    current_section = 'clause_references'
                    current_content = [line[18:].strip()]
                elif current_section and line:
                    current_content.append(line)
            
            # Handle last section
            if current_section and current_content:
                if current_section == 'clause_references':
                    # Parse clause references as list
                    clause_text = '\n'.join(current_content).strip()
                    if clause_text and clause_text.lower() != 'none':
                        result[current_section] = [ref.strip() for ref in clause_text.split(',') if ref.strip()]
                    else:
                        result[current_section] = []
                else:
                    result[current_section] = '\n'.join(current_content).strip()
            
            # Fallback if parsing fails
            if not result['answer']:
                result['answer'] = response
            
        except Exception as e:
            logger.warning(f"Failed to parse LLM response: {str(e)}")
            result['answer'] = response
        
        return result
    
    def _calculate_confidence_score(self, confidence_text: str, num_chunks: int, 
                                  processing_time: float) -> float:
        """
        Calculate numerical confidence score
        
        Args:
            confidence_text: Text confidence level
            num_chunks: Number of context chunks
            processing_time: Processing time in seconds
            
        Returns:
            Confidence score (0-1)
        """
        # Base confidence from text
        confidence_map = {
            'high': 0.9,
            'medium': 0.7,
            'low': 0.4
        }
        
        base_confidence = confidence_map.get(confidence_text.lower(), 0.7)
        
        # Adjust based on context availability
        if num_chunks >= 3:
            context_multiplier = 1.0
        elif num_chunks >= 1:
            context_multiplier = 0.8
        else:
            context_multiplier = 0.3
        
        # Slight penalty for very quick responses (might indicate lack of analysis)
        time_multiplier = min(1.0, processing_time / 2.0) if processing_time < 2.0 else 1.0
        
        final_confidence = base_confidence * context_multiplier * time_multiplier
        return min(1.0, max(0.0, final_confidence))
    
    async def process_multiple_queries(self, questions: List[str], 
                                     context_chunks_list: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Process multiple queries
        
        Args:
            questions: List of questions
            context_chunks_list: List of context chunks for each question
            
        Returns:
            List of processed answers
        """
        try:
            # Process queries concurrently with rate limiting
            semaphore = asyncio.Semaphore(3)  # Limit concurrent requests
            
            async def process_with_semaphore(question: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
                async with semaphore:
                    return await self.process_query(question, chunks)
            
            tasks = [
                process_with_semaphore(question, chunks) 
                for question, chunks in zip(questions, context_chunks_list)
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle any exceptions
            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Error processing question {i}: {str(result)}")
                    processed_results.append({
                        "question": questions[i],
                        "answer": f"Error processing question: {str(result)}",
                        "confidence_score": 0.0,
                        "source_chunks": context_chunks_list[i] if i < len(context_chunks_list) else [],
                        "reasoning": "Error occurred during processing",
                        "clause_references": [],
                        "processing_time": 0.0,
                        "model_used": self.model,
                        "error": str(result)
                    })
                else:
                    processed_results.append(result)
            
            logger.info(f"Processed {len(processed_results)} queries")
            return processed_results
            
        except Exception as e:
            logger.error(f"Failed to process multiple queries: {str(e)}")
            return []

# Global instance
llm_service = LLMService()
