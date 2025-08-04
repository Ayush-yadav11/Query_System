"""
LLM service for query processing and answer generation using Google Gemini
"""

import asyncio
import time
import re
from typing import List, Dict, Any, Optional, Tuple, Literal
from enum import Enum
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential

from ..core.config import settings
from ..core.logging import logger
from ..core.token_monitor import token_monitor, TokenUsage
from .context_selector import context_selector, SelectionStrategy
from .parallel_processor import parallel_processor, ProcessingMode
from .cache_service import cache_service
from .response_formatter import response_formatter
from .response_optimizer import response_optimizer, OptimizationStrategy

class DocumentDomain(Enum):
    """Document domain types for specialized prompt engineering"""
    INSURANCE = "insurance"
    LEGAL = "legal"
    HR = "hr"
    COMPLIANCE = "compliance"
    GENERAL = "general"

class QuestionType(Enum):
    """Question types for dynamic prompt adjustment"""
    FACTUAL = "factual"  # What, when, where questions
    PROCEDURAL = "procedural"  # How-to questions
    POLICY = "policy"  # Policy interpretation questions
    COMPLIANCE = "compliance"  # Compliance-related questions
    COMPARISON = "comparison"  # Comparison questions
    DEFINITION = "definition"  # Definition questions
    CALCULATION = "calculation"  # Calculation or numerical questions
    GENERAL = "general"  # General questions

class PromptTemplate:
    """Template for domain-specific prompts"""
    
    def __init__(self, domain: DocumentDomain, system_prompt: str, 
                 reasoning_instructions: str, output_format: str):
        self.domain = domain
        self.system_prompt = system_prompt
        self.reasoning_instructions = reasoning_instructions
        self.output_format = output_format

class LLMService:
    """Service for LLM-powered query processing and answer generation"""
    
    def __init__(self):
        # Initialize Gemini client
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = settings.GEMINI_MODEL
        self.max_tokens = 8192  # Gemini supports larger context
        self.temperature = 0.1  # Low temperature for consistent, factual answers
        
        # Initialize Gemini model
        self.gemini_model = genai.GenerativeModel(self.model)
        
        # Initialize domain-specific prompt templates
        self.prompt_templates = self._initialize_prompt_templates()
        
        # Question type patterns for classification
        self.question_patterns = self._initialize_question_patterns()
    
    def _initialize_prompt_templates(self) -> Dict[DocumentDomain, PromptTemplate]:
        """Initialize domain-specific prompt templates"""
        templates = {}
        
        # Insurance domain template
        templates[DocumentDomain.INSURANCE] = PromptTemplate(
            domain=DocumentDomain.INSURANCE,
            system_prompt="""You are an expert insurance document analyst with deep knowledge of insurance policies, claims processing, coverage terms, and regulatory compliance.

Your expertise includes:
- Policy interpretation and coverage analysis
- Claims procedures and requirements
- Premium calculations and risk assessment
- Regulatory compliance and industry standards
- Exclusions, deductibles, and policy limits
- Underwriting guidelines and risk factors

When analyzing insurance documents, focus on:
- Precise policy language and legal definitions
- Coverage scope, limitations, and exclusions
- Claims procedures and documentation requirements
- Premium structures and calculation methods
- Regulatory compliance requirements
- Risk assessment factors and underwriting criteria""",
            reasoning_instructions="""For insurance-related questions:
1. Identify the specific policy section or clause that applies
2. Explain the coverage scope and any limitations
3. Highlight any exclusions or conditions that may apply
4. Reference specific policy terms, definitions, and procedures
5. Consider regulatory requirements and industry standards
6. Assess the practical implications for policyholders or claimants
7. Note any ambiguities that might require clarification""",
            output_format="""ANSWER: [Detailed answer focusing on policy terms, coverage, and procedures]
CONFIDENCE: [High/Medium/Low based on policy clarity and completeness]
REASONING: [Step-by-step analysis of policy language and applicable clauses]
CLAUSE_REFERENCES: [Specific policy sections, clauses, or definitions referenced]
COVERAGE_IMPLICATIONS: [Practical implications for coverage or claims]
REGULATORY_NOTES: [Any relevant regulatory or compliance considerations]"""
        )
        
        # Legal domain template
        templates[DocumentDomain.LEGAL] = PromptTemplate(
            domain=DocumentDomain.LEGAL,
            system_prompt="""You are an expert legal document analyst with comprehensive knowledge of contract law, regulatory compliance, legal procedures, and document interpretation.

Your expertise includes:
- Contract analysis and interpretation
- Legal terminology and definitions
- Regulatory compliance requirements
- Legal procedures and documentation
- Rights, obligations, and liabilities
- Dispute resolution mechanisms
- Statutory and regulatory references

When analyzing legal documents, focus on:
- Precise legal language and terminology
- Rights, duties, and obligations of parties
- Legal procedures and requirements
- Compliance with applicable laws and regulations
- Potential legal risks and implications
- Precedent and statutory authority""",
            reasoning_instructions="""For legal questions:
1. Identify the relevant legal principle or provision
2. Analyze the specific language and its legal meaning
3. Consider the context within the broader legal framework
4. Assess compliance with applicable laws and regulations
5. Identify potential legal risks or implications
6. Reference specific clauses, sections, or legal authorities
7. Consider alternative interpretations if language is ambiguous""",
            output_format="""ANSWER: [Detailed legal analysis with precise terminology]
CONFIDENCE: [High/Medium/Low based on legal clarity and authority]
REASONING: [Legal analysis including applicable principles and precedents]
CLAUSE_REFERENCES: [Specific contract clauses, statutory sections, or regulations]
LEGAL_IMPLICATIONS: [Potential legal consequences or requirements]
COMPLIANCE_NOTES: [Regulatory compliance considerations]"""
        )
        
        # HR domain template
        templates[DocumentDomain.HR] = PromptTemplate(
            domain=DocumentDomain.HR,
            system_prompt="""You are an expert HR policy analyst with extensive knowledge of employment law, workplace policies, benefits administration, and organizational procedures.

Your expertise includes:
- Employment policies and procedures
- Benefits administration and eligibility
- Performance management and disciplinary procedures
- Workplace safety and compliance
- Equal opportunity and anti-discrimination policies
- Leave policies and time-off procedures
- Training and development requirements

When analyzing HR documents, focus on:
- Clear policy interpretation and application
- Employee rights and responsibilities
- Procedural requirements and timelines
- Compliance with employment laws
- Benefits eligibility and administration
- Performance and conduct standards""",
            reasoning_instructions="""For HR-related questions:
1. Identify the specific policy or procedure that applies
2. Explain employee rights and employer obligations
3. Outline required procedures and timelines
4. Consider compliance with employment laws
5. Assess practical implications for employees and managers
6. Reference specific policy sections and requirements
7. Note any exceptions or special circumstances""",
            output_format="""ANSWER: [Clear explanation of HR policy or procedure]
CONFIDENCE: [High/Medium/Low based on policy clarity and completeness]
REASONING: [Step-by-step analysis of policy requirements and procedures]
CLAUSE_REFERENCES: [Specific policy sections, procedures, or requirements]
EMPLOYEE_IMPLICATIONS: [Impact on employee rights, benefits, or obligations]
COMPLIANCE_NOTES: [Employment law or regulatory compliance considerations]"""
        )
        
        # Compliance domain template
        templates[DocumentDomain.COMPLIANCE] = PromptTemplate(
            domain=DocumentDomain.COMPLIANCE,
            system_prompt="""You are an expert compliance analyst with deep knowledge of regulatory requirements, industry standards, audit procedures, and risk management.

Your expertise includes:
- Regulatory compliance frameworks
- Industry-specific standards and requirements
- Audit procedures and documentation
- Risk assessment and mitigation
- Reporting and disclosure requirements
- Internal controls and governance
- Violation consequences and remediation

When analyzing compliance documents, focus on:
- Specific regulatory requirements and standards
- Compliance procedures and controls
- Reporting and documentation requirements
- Risk assessment and mitigation strategies
- Audit trails and evidence requirements
- Consequences of non-compliance""",
            reasoning_instructions="""For compliance questions:
1. Identify the specific regulatory requirement or standard
2. Explain the compliance obligation and scope
3. Outline required procedures and controls
4. Assess compliance risks and mitigation strategies
5. Reference specific regulations, standards, or guidelines
6. Consider audit and documentation requirements
7. Evaluate consequences of non-compliance""",
            output_format="""ANSWER: [Detailed compliance analysis and requirements]
CONFIDENCE: [High/Medium/Low based on regulatory clarity and authority]
REASONING: [Analysis of compliance obligations and requirements]
CLAUSE_REFERENCES: [Specific regulations, standards, or policy sections]
COMPLIANCE_REQUIREMENTS: [Specific actions or controls required]
RISK_ASSESSMENT: [Compliance risks and potential consequences]"""
        )
        
        # General domain template (fallback)
        templates[DocumentDomain.GENERAL] = PromptTemplate(
            domain=DocumentDomain.GENERAL,
            system_prompt="""You are an intelligent document analysis assistant specializing in professional document interpretation and analysis.

Your role is to:
- Analyze document content accurately and comprehensively
- Provide clear, factual answers based on available information
- Explain reasoning and cite specific sources
- Assess confidence levels appropriately
- Identify when information is insufficient or unclear

When analyzing documents, focus on:
- Accurate interpretation of content and context
- Clear communication of findings
- Proper source attribution and references
- Appropriate confidence assessment
- Professional and precise language""",
            reasoning_instructions="""For general questions:
1. Identify the relevant information in the provided context
2. Analyze the content for accuracy and completeness
3. Consider the broader context and implications
4. Assess the quality and reliability of the information
5. Reference specific sections or sources
6. Note any limitations or uncertainties
7. Provide clear and actionable insights""",
            output_format="""ANSWER: [Comprehensive answer based on document analysis]
CONFIDENCE: [High/Medium/Low based on information quality and completeness]
REASONING: [Detailed explanation of analysis and decision process]
CLAUSE_REFERENCES: [Specific document sections or sources referenced]
ADDITIONAL_CONTEXT: [Relevant context or implications]
LIMITATIONS: [Any limitations or uncertainties in the analysis]"""
        )
        
        return templates
    
    def _initialize_question_patterns(self) -> Dict[QuestionType, List[Tuple[str, float]]]:
        """Initialize patterns for question type classification with weights"""
        return {
            QuestionType.FACTUAL: [
                (r'\bwhat\s+is\s+the\b', 2.0), (r'\bwhat\s+are\s+the\b', 2.0),
                (r'\bwhen\s+is\b', 2.0), (r'\bwhen\s+are\b', 2.0), (r'\bwhen\s+does\b', 2.0),
                (r'\bwhere\s+is\b', 2.0), (r'\bwhere\s+are\b', 2.0),
                (r'\bwho\s+is\b', 2.0), (r'\bwho\s+are\b', 2.0),
                (r'\bwhich\s+is\b', 1.5), (r'\bwhich\s+are\b', 1.5),
                (r'\blist\s+the\b', 2.0), (r'\bidentify\s+the\b', 1.5),
                (r'\bname\s+the\b', 1.5), (r'\bspecify\s+the\b', 1.5)
            ],
            QuestionType.PROCEDURAL: [
                (r'\bhow\s+to\b', 3.0), (r'\bhow\s+do\s+i\b', 3.0), (r'\bhow\s+can\s+i\b', 3.0),
                (r'\bsteps\s+to\b', 2.5), (r'\bwhat\s+are\s+the\s+steps\b', 2.5),
                (r'\bprocess\s+for\b', 2.0), (r'\bprocedure\s+for\b', 2.0),
                (r'\bmethod\s+to\b', 2.0), (r'\bway\s+to\b', 1.5),
                (r'\binstructions\s+for\b', 2.0), (r'\bguidelines\s+for\b', 1.5)
            ],
            QuestionType.POLICY: [
                (r'\bpolicy\s+regarding\b', 3.0), (r'\bpolicy\s+on\b', 2.5),
                (r'\brules?\s+for\b', 2.0), (r'\brules?\s+regarding\b', 2.5),
                (r'\bregulation\s+on\b', 2.0), (r'\brequirement\s+for\b', 2.0),
                (r'\bstandard\s+for\b', 1.5), (r'\bguideline\s+for\b', 1.5),
                (r'\ballowed\s+to\b', 1.5), (r'\bpermitted\s+to\b', 1.5),
                (r'\bprohibited\s+from\b', 2.0), (r'\bforbidden\s+to\b', 2.0),
                (r'\brestrictions?\s+on\b', 2.5), (r'\bwhat\s+are\s+the\s+restrictions\b', 2.5),
                (r'\bpolicy\b', 1.0), (r'\brules?\b', 1.0), (r'\brestrictions?\b', 1.5)
            ],
            QuestionType.COMPLIANCE: [
                (r'\bcompliance\s+with\b', 3.0), (r'\bcomply\s+with\b', 2.5),
                (r'\bviolation\s+of\b', 2.5), (r'\bviolate\s+the\b', 2.0),
                (r'\baudit\s+requirements?\b', 2.5), (r'\bregulatory\s+requirements?\b', 2.5),
                (r'\blegal\s+requirements?\b', 2.0), (r'\bmust\s+comply\b', 2.0),
                (r'\bshall\s+comply\b', 2.0), (r'\bmandatory\s+compliance\b', 2.5),
                (r'\benforcement\s+action\b', 2.0), (r'\bpenalty\s+for\b', 2.0)
            ],
            QuestionType.COMPARISON: [
                (r'\bcompare\s+\w+\s+to\b', 3.0), (r'\bcompare\s+\w+\s+with\b', 3.0),
                (r'\bdifference\s+between\b', 3.0), (r'\bdifferent\s+from\b', 2.0),
                (r'\bsimilar\s+to\b', 2.0), (r'\bversus\b', 2.5), (r'\bvs\.?\b', 2.5),
                (r'\bbetter\s+than\b', 2.0), (r'\bworse\s+than\b', 2.0),
                (r'\badvantages?\s+of\b', 1.5), (r'\bdisadvantages?\s+of\b', 1.5)
            ],
            QuestionType.DEFINITION: [
                (r'\bdefine\s+\w+\b', 3.0), (r'\bdefinition\s+of\b', 3.0),
                (r'\bwhat\s+does\s+\w+\s+mean\b', 3.5), (r'\bmeaning\s+of\b', 2.5),
                (r'\bexplain\s+what\b', 2.5), (r'\bwhat\s+is\s+meant\s+by\b', 2.5),
                (r'\binterpret\s+the\s+term\b', 2.0), (r'\binterpretation\s+of\b', 2.0),
                (r'\bdefine\b', 2.5), (r'\bmean\b', 1.5), (r'\bexplain\s+\w+\s+is\b', 2.0)
            ],
            QuestionType.CALCULATION: [
                (r'\bcalculate\s+the\b', 3.0), (r'\bcompute\s+the\b', 3.0),
                (r'\bhow\s+much\s+is\b', 2.5), (r'\bhow\s+much\s+will\b', 2.5),
                (r'\bhow\s+many\b', 2.0), (r'\btotal\s+cost\b', 2.0),
                (r'\bamount\s+of\b', 1.5), (r'\bcost\s+of\b', 2.0),
                (r'\bprice\s+of\b', 2.0), (r'\bfee\s+for\b', 2.0),
                (r'\bpercentage\s+of\b', 2.0), (r'\brate\s+for\b', 1.5)
            ]
        }
    
    def classify_question_type(self, question: str) -> QuestionType:
        """
        Classify question type for dynamic prompt adjustment using weighted patterns
        
        Args:
            question: The question to classify
            
        Returns:
            Classified question type
        """
        question_lower = question.lower()
        
        # Score each question type based on weighted pattern matches
        type_scores = {}
        for question_type, patterns in self.question_patterns.items():
            score = 0.0
            for pattern, weight in patterns:
                if re.search(pattern, question_lower):
                    score += weight
            type_scores[question_type] = score
        
        # Return the type with the highest score, or GENERAL if no significant matches
        max_score = max(type_scores.values()) if type_scores else 0
        if max_score >= 1.0:  # Minimum threshold for classification
            return max(type_scores, key=type_scores.get)
        else:
            return QuestionType.GENERAL
    
    def detect_document_domain(self, context_chunks: List[Dict[str, Any]]) -> DocumentDomain:
        """
        Detect document domain based on content analysis
        
        Args:
            context_chunks: Document chunks to analyze
            
        Returns:
            Detected document domain
        """
        if not context_chunks:
            return DocumentDomain.GENERAL
        
        # Combine all chunk content for analysis
        combined_content = " ".join([
            chunk.get('content', '') for chunk in context_chunks
        ]).lower()
        
        # Domain-specific keywords and their weights
        domain_keywords = {
            DocumentDomain.INSURANCE: {
                'keywords': [
                    'policy', 'premium', 'coverage', 'claim', 'deductible', 'beneficiary',
                    'underwriting', 'actuarial', 'risk assessment', 'insurance', 'insured',
                    'policyholder', 'exclusion', 'liability', 'indemnity', 'reinsurance'
                ],
                'weight': 1.0
            },
            DocumentDomain.LEGAL: {
                'keywords': [
                    'contract', 'agreement', 'legal', 'law', 'statute', 'regulation',
                    'clause', 'provision', 'liability', 'obligation', 'breach', 'remedy',
                    'jurisdiction', 'litigation', 'court', 'judge', 'attorney', 'counsel'
                ],
                'weight': 1.0
            },
            DocumentDomain.HR: {
                'keywords': [
                    'employee', 'employment', 'human resources', 'personnel', 'staff',
                    'benefits', 'salary', 'wage', 'vacation', 'leave', 'performance',
                    'disciplinary', 'termination', 'hiring', 'recruitment', 'training'
                ],
                'weight': 1.0
            },
            DocumentDomain.COMPLIANCE: {
                'keywords': [
                    'compliance', 'regulatory', 'audit', 'violation', 'enforcement',
                    'standards', 'guidelines', 'requirements', 'mandatory', 'prohibited',
                    'reporting', 'disclosure', 'governance', 'controls', 'risk management'
                ],
                'weight': 1.0
            }
        }
        
        # Calculate domain scores
        domain_scores = {}
        for domain, config in domain_keywords.items():
            score = 0
            for keyword in config['keywords']:
                # Count occurrences with word boundaries
                pattern = r'\b' + re.escape(keyword) + r'\b'
                matches = len(re.findall(pattern, combined_content))
                score += matches * config['weight']
            domain_scores[domain] = score
        
        # Return domain with highest score, or GENERAL if no significant matches
        max_score = max(domain_scores.values()) if domain_scores else 0
        if max_score >= 3:  # Threshold for domain classification
            return max(domain_scores, key=domain_scores.get)
        else:
            return DocumentDomain.GENERAL
    
    def _create_system_prompt(self, domain: DocumentDomain = DocumentDomain.GENERAL) -> str:
        """Create domain-specific system prompt for the LLM"""
        template = self.prompt_templates.get(domain, self.prompt_templates[DocumentDomain.GENERAL])
        return template.system_prompt

    def _create_query_prompt(self, question: str, context_chunks: List[Dict[str, Any]], 
                           domain: DocumentDomain = DocumentDomain.GENERAL,
                           question_type: QuestionType = QuestionType.GENERAL) -> str:
        """
        Create domain and question-type specific prompt for query processing
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            domain: Document domain for specialized prompting
            question_type: Question type for dynamic adjustment
            
        Returns:
            Formatted prompt optimized for domain and question type
        """
        # Get domain-specific template
        template = self.prompt_templates.get(domain, self.prompt_templates[DocumentDomain.GENERAL])
        
        # Format context chunks with enhanced metadata
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            chunk_content = chunk.get('content', '')
            metadata = chunk.get('metadata', {})
            similarity_score = chunk.get('similarity_score', 0.0)
            
            context_text += f"\n--- Context Chunk {i} (Relevance: {similarity_score:.3f}) ---\n"
            context_text += f"Content: {chunk_content}\n"
            
            if metadata:
                # Format metadata more clearly
                if isinstance(metadata, dict):
                    metadata_items = []
                    for key, value in metadata.items():
                        if value:  # Only include non-empty values
                            metadata_items.append(f"{key}: {value}")
                    if metadata_items:
                        context_text += f"Source: {', '.join(metadata_items)}\n"
                else:
                    context_text += f"Source: {metadata}\n"
        
        # Create question-type specific instructions
        type_specific_instructions = self._get_question_type_instructions(question_type)
        
        # Build the complete prompt
        prompt = f"""Based on the following document context, please answer the question with domain expertise and structured reasoning.

QUESTION TYPE: {question_type.value.title()}
DOCUMENT DOMAIN: {domain.value.title()}

QUESTION: {question}

DOCUMENT CONTEXT:{context_text}

{template.reasoning_instructions}

{type_specific_instructions}

Please provide your answer using this format:
{template.output_format}

If the context doesn't contain sufficient information to answer the question, please state that clearly and explain what additional information would be needed."""

        return prompt
    
    def _get_question_type_instructions(self, question_type: QuestionType) -> str:
        """
        Get specific instructions based on question type
        
        Args:
            question_type: The classified question type
            
        Returns:
            Type-specific instructions
        """
        instructions = {
            QuestionType.FACTUAL: """
For factual questions:
- Focus on extracting specific facts, dates, names, and concrete information
- Provide precise, verifiable answers based on the document content
- Cite exact sources and page numbers when available
- Distinguish between facts and interpretations""",
            
            QuestionType.PROCEDURAL: """
For procedural questions:
- Break down processes into clear, sequential steps
- Identify prerequisites, requirements, and dependencies
- Highlight critical decision points and alternatives
- Include timelines, deadlines, and responsible parties when specified""",
            
            QuestionType.POLICY: """
For policy questions:
- Identify the specific policy or rule that applies
- Explain the scope, applicability, and limitations
- Highlight exceptions, conditions, and special circumstances
- Reference the authority or source of the policy""",
            
            QuestionType.COMPLIANCE: """
For compliance questions:
- Identify specific regulatory requirements and standards
- Explain compliance obligations and consequences of non-compliance
- Reference relevant laws, regulations, or industry standards
- Assess compliance risks and mitigation strategies""",
            
            QuestionType.COMPARISON: """
For comparison questions:
- Create structured comparisons highlighting key differences and similarities
- Use clear criteria for comparison
- Present information in a balanced, objective manner
- Identify advantages, disadvantages, and trade-offs""",
            
            QuestionType.DEFINITION: """
For definition questions:
- Provide precise, authoritative definitions from the document
- Include context and scope of the term's usage
- Explain any technical or specialized meanings
- Reference the source of the definition within the document""",
            
            QuestionType.CALCULATION: """
For calculation questions:
- Show step-by-step calculations with clear methodology
- Identify all variables, rates, and formulas used
- Explain assumptions and limitations
- Verify results and provide context for the numbers""",
            
            QuestionType.GENERAL: """
For general questions:
- Provide comprehensive analysis based on available information
- Structure the response logically and clearly
- Include relevant context and implications
- Acknowledge any limitations or uncertainties"""
        }
        
        return instructions.get(question_type, instructions[QuestionType.GENERAL])
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def process_query(self, question: str, context_chunks: List[Dict[str, Any]], 
                          domain: Optional[DocumentDomain] = None,
                          question_type: Optional[QuestionType] = None) -> Dict[str, Any]:
        """
        Process a query using LLM with token monitoring
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            
        Returns:
            Processed answer with metadata including token usage
        """
        start_time = time.time()
        
        try:
            # Auto-detect domain and question type if not provided
            if domain is None:
                domain = self.detect_document_domain(context_chunks)
            if question_type is None:
                question_type = self.classify_question_type(question)
            
            # Check cache first
            context_hash = cache_service.generate_context_hash(context_chunks)
            cached_response = await cache_service.get_llm_response(question, context_hash, self.model)
            
            if cached_response:
                logger.info(f"Using cached LLM response for question: {question[:50]}...")
                # Update processing time to reflect cache hit
                cached_response["processing_time"] = time.time() - start_time
                cached_response["cache_hit"] = True
                return cached_response
            
            # Create domain and type-specific prompts
            system_prompt = self._create_system_prompt(domain)
            query_prompt = self._create_query_prompt(question, context_chunks, domain, question_type)
            
            # Prepare messages for token estimation
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query_prompt}
            ]
            
            # Estimate tokens and check budget
            estimated_prompt_tokens = token_monitor.estimate_tokens_for_messages(messages, self.model)
            estimated_completion_tokens = token_monitor.counter.estimate_completion_tokens(
                estimated_prompt_tokens, self.max_tokens
            )
            total_estimated_tokens = estimated_prompt_tokens + estimated_completion_tokens
            
            # Check budget
            can_proceed, budget_message = token_monitor.check_budget(total_estimated_tokens)
            if not can_proceed:
                raise ValueError(f"Token budget exceeded: {budget_message}")
            
            # Combine system and user prompts for Gemini
            full_prompt = f"{system_prompt}\n\n{query_prompt}"
            
            # Call Gemini API with proper error handling
            try:
                generation_config = genai.GenerationConfig(
                    max_output_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                
                response = await asyncio.to_thread(
                    self.gemini_model.generate_content,
                    full_prompt,
                    generation_config=generation_config
                )
                
                # Extract response with safety check
                if response.text:
                    raw_answer = response.text
                else:
                    # Handle case where response is blocked or empty
                    raw_answer = "I apologize, but I couldn't generate a response for this query. Please try rephrasing your question."
                    
            except Exception as api_error:
                logger.error(f"Gemini API error: {str(api_error)}")
                raise Exception(f"Gemini API call failed: {str(api_error)}")
            processing_time = time.time() - start_time
            
            # Estimate token usage (Gemini doesn't provide exact counts)
            estimated_prompt_tokens = token_monitor.estimate_tokens(full_prompt, self.model)
            estimated_completion_tokens = token_monitor.estimate_tokens(raw_answer, self.model)
            
            # Record estimated token usage
            token_usage = token_monitor.record_usage(
                prompt_tokens=estimated_prompt_tokens,
                completion_tokens=estimated_completion_tokens,
                model=self.model,
                operation_type="chat_completion"
            )
            
            # Parse structured response with domain-specific handling
            parsed_answer = self._parse_llm_response(raw_answer, domain)
            
            # Calculate confidence score with enhanced factors
            confidence_score = self._calculate_confidence_score_enhanced(
                parsed_answer.get('confidence_text', 'Medium'),
                len(context_chunks),
                processing_time,
                domain,
                question_type,
                parsed_answer
            )
            
            # Generate enhanced response metadata
            enhanced_metadata = self.generate_enhanced_response_metadata(
                parsed_answer, context_chunks, domain, question_type, processing_time
            )
            
            result = {
                "question": question,
                "answer": parsed_answer.get('answer', raw_answer),
                "confidence_score": confidence_score,
                "raw_llm_response": raw_answer,
                "parsed_response": parsed_answer,
                "processing_time": processing_time,
                "token_usage": token_usage,
                "domain": domain.value,
                "question_type": question_type.value,
                "enhanced_metadata": enhanced_metadata,
                "confidence_text": parsed_answer.get('confidence_text', 'Medium'),
                "source_chunks": context_chunks,
                "reasoning": parsed_answer.get('reasoning', ''),
                "clause_references": parsed_answer.get('clause_references', []),
                "additional_fields": parsed_answer.get('additional_fields', {}),
                "processing_time": processing_time,
                "model_used": self.model,
                "raw_response": raw_answer,
                "token_usage": token_usage.to_dict(),
                "estimated_cost": token_usage.estimated_cost,
                "domain_detected": domain.value,
                "question_type_detected": question_type.value,
                "prompt_optimization": {
                    "domain_specific_prompt": True,
                    "question_type_adaptation": True,
                    "template_used": domain.value
                },
                "enhanced_parsing": enhanced_metadata,
                "cache_hit": False
            }
            
            # Cache the response for future use
            await cache_service.cache_llm_response(question, context_hash, result, self.model)
            
            logger.info(f"Processed query in {processing_time:.2f}s with confidence {confidence_score:.2f}, "
                       f"tokens: {token_usage.total_tokens}, cost: ${token_usage.estimated_cost:.4f}")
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
                "error": str(e),
                "token_usage": None,
                "estimated_cost": 0.0,
                "cache_hit": False
            }
    
    def _parse_llm_response(self, response: str, domain: DocumentDomain = DocumentDomain.GENERAL) -> Dict[str, Any]:
        """
        Enhanced structured LLM response parser with domain-specific handling
        
        Args:
            response: Raw LLM response
            domain: Document domain for specialized parsing
            
        Returns:
            Parsed response components with domain-specific fields
        """
        # Base result structure
        result = {
            "answer": "",
            "confidence": "Medium",
            "reasoning": "",
            "clause_references": [],
            "additional_fields": {}
        }
        
        try:
            lines = response.strip().split('\n')
            current_section = None
            current_content = []
            
            # Define all possible section headers
            section_headers = {
                'ANSWER:': 'answer',
                'CONFIDENCE:': 'confidence',
                'REASONING:': 'reasoning',
                'CLAUSE_REFERENCES:': 'clause_references',
                # Domain-specific sections
                'COVERAGE_IMPLICATIONS:': 'coverage_implications',
                'REGULATORY_NOTES:': 'regulatory_notes',
                'LEGAL_IMPLICATIONS:': 'legal_implications',
                'COMPLIANCE_NOTES:': 'compliance_notes',
                'EMPLOYEE_IMPLICATIONS:': 'employee_implications',
                'COMPLIANCE_REQUIREMENTS:': 'compliance_requirements',
                'RISK_ASSESSMENT:': 'risk_assessment',
                'ADDITIONAL_CONTEXT:': 'additional_context',
                'LIMITATIONS:': 'limitations'
            }
            
            for line in lines:
                line = line.strip()
                
                # Check for section headers
                section_found = False
                for header, section_key in section_headers.items():
                    if line.startswith(header):
                        # Save previous section
                        if current_section and current_content:
                            self._save_parsed_section(result, current_section, current_content)
                        
                        # Start new section
                        current_section = section_key
                        current_content = [line[len(header):].strip()]
                        section_found = True
                        break
                
                # If not a header and we have a current section, add to content
                if not section_found and current_section and line:
                    current_content.append(line)
            
            # Handle last section
            if current_section and current_content:
                self._save_parsed_section(result, current_section, current_content)
            
            # Fallback if parsing fails
            if not result['answer']:
                result['answer'] = response
            
            # Extract confidence score for numerical processing
            result['confidence_text'] = result['confidence']
            
        except Exception as e:
            logger.warning(f"Failed to parse LLM response: {str(e)}")
            result['answer'] = response
        
        return result
    
    def _save_parsed_section(self, result: Dict[str, Any], section_key: str, content: List[str]) -> None:
        """
        Save parsed section content to result dictionary
        
        Args:
            result: Result dictionary to update
            section_key: Section key
            content: Content lines
        """
        content_text = '\n'.join(content).strip()
        
        if section_key == 'clause_references':
            # Parse clause references as list
            if content_text and content_text.lower() not in ['none', 'n/a', 'not applicable']:
                # Handle both comma-separated and line-separated references
                if ',' in content_text:
                    refs = [ref.strip() for ref in content_text.split(',') if ref.strip()]
                else:
                    refs = [ref.strip() for ref in content_text.split('\n') if ref.strip()]
                result[section_key] = refs
            else:
                result[section_key] = []
        elif section_key in ['answer', 'confidence', 'reasoning']:
            # Core fields
            result[section_key] = content_text
        else:
            # Additional domain-specific fields
            result['additional_fields'][section_key] = content_text
    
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
    
    def _calculate_confidence_score_enhanced(self, confidence_text: str, num_chunks: int, 
                                           processing_time: float, domain: DocumentDomain,
                                           question_type: QuestionType, 
                                           parsed_answer: Dict[str, Any]) -> float:
        """
        Enhanced confidence score calculation with multiple factors
        
        Args:
            confidence_text: Text confidence level from LLM
            num_chunks: Number of context chunks
            processing_time: Processing time in seconds
            domain: Document domain
            question_type: Question type
            parsed_answer: Parsed answer components
            
        Returns:
            Enhanced confidence score (0-1)
        """
        # Base confidence from text
        confidence_map = {
            'high': 0.9,
            'medium': 0.7,
            'low': 0.4,
            'very high': 0.95,
            'very low': 0.2
        }
        
        base_confidence = confidence_map.get(confidence_text.lower(), 0.7)
        
        # Context quality factor
        context_factor = self._calculate_context_quality_factor(num_chunks)
        
        # Domain-specific confidence adjustments
        domain_factor = self._calculate_domain_confidence_factor(domain, parsed_answer)
        
        # Question type confidence adjustments
        question_type_factor = self._calculate_question_type_confidence_factor(question_type, parsed_answer)
        
        # Response completeness factor
        completeness_factor = self._calculate_response_completeness_factor(parsed_answer)
        
        # Processing time factor (reasonable processing time indicates thorough analysis)
        time_factor = self._calculate_processing_time_factor(processing_time)
        
        # Combine all factors
        final_confidence = (
            base_confidence * 0.4 +  # Base confidence (40%)
            context_factor * 0.2 +   # Context quality (20%)
            domain_factor * 0.15 +   # Domain-specific factors (15%)
            question_type_factor * 0.1 +  # Question type factors (10%)
            completeness_factor * 0.1 +   # Response completeness (10%)
            time_factor * 0.05        # Processing time (5%)
        )
        
        return min(1.0, max(0.0, final_confidence))
    
    def _calculate_context_quality_factor(self, num_chunks: int) -> float:
        """Calculate confidence factor based on context quality"""
        if num_chunks >= 5:
            return 1.0
        elif num_chunks >= 3:
            return 0.9
        elif num_chunks >= 1:
            return 0.7
        else:
            return 0.3
    
    def _calculate_domain_confidence_factor(self, domain: DocumentDomain, 
                                          parsed_answer: Dict[str, Any]) -> float:
        """Calculate confidence factor based on domain-specific indicators"""
        base_factor = 0.8
        
        # Check for domain-specific fields in additional_fields
        additional_fields = parsed_answer.get('additional_fields', {})
        
        if domain == DocumentDomain.INSURANCE:
            if any(field in additional_fields for field in ['coverage_implications', 'regulatory_notes']):
                base_factor += 0.1
        elif domain == DocumentDomain.LEGAL:
            if any(field in additional_fields for field in ['legal_implications', 'compliance_notes']):
                base_factor += 0.1
        elif domain == DocumentDomain.HR:
            if any(field in additional_fields for field in ['employee_implications', 'compliance_notes']):
                base_factor += 0.1
        elif domain == DocumentDomain.COMPLIANCE:
            if any(field in additional_fields for field in ['compliance_requirements', 'risk_assessment']):
                base_factor += 0.1
        
        # Check for clause references (indicates detailed analysis)
        clause_refs = parsed_answer.get('clause_references', [])
        if len(clause_refs) >= 2:
            base_factor += 0.1
        elif len(clause_refs) >= 1:
            base_factor += 0.05
        
        return min(1.0, base_factor)
    
    def _calculate_question_type_confidence_factor(self, question_type: QuestionType, 
                                                 parsed_answer: Dict[str, Any]) -> float:
        """Calculate confidence factor based on question type appropriateness"""
        base_factor = 0.8
        
        reasoning = parsed_answer.get('reasoning', '').lower()
        answer = parsed_answer.get('answer', '').lower()
        
        # Question type specific confidence indicators
        if question_type == QuestionType.FACTUAL:
            # Look for specific facts, dates, numbers
            if re.search(r'\b\d{4}\b|\b\d+%\b|\$\d+', answer):  # Years, percentages, money
                base_factor += 0.1
        elif question_type == QuestionType.PROCEDURAL:
            # Look for step-by-step language
            if any(word in reasoning for word in ['step', 'first', 'then', 'next', 'finally']):
                base_factor += 0.1
        elif question_type == QuestionType.DEFINITION:
            # Look for definitional language
            if any(phrase in answer for phrase in ['is defined as', 'means', 'refers to']):
                base_factor += 0.1
        elif question_type == QuestionType.CALCULATION:
            # Look for mathematical operations
            if re.search(r'\+|\-|\*|\/|=|\btotal\b|\bsum\b', answer):
                base_factor += 0.1
        
        return min(1.0, base_factor)
    
    def _calculate_response_completeness_factor(self, parsed_answer: Dict[str, Any]) -> float:
        """Calculate confidence factor based on response completeness"""
        base_factor = 0.5
        
        # Check for presence of key components
        if parsed_answer.get('answer'):
            base_factor += 0.2
        if parsed_answer.get('reasoning'):
            base_factor += 0.2
        if parsed_answer.get('clause_references'):
            base_factor += 0.1
        
        # Check reasoning quality (length and structure)
        reasoning = parsed_answer.get('reasoning', '')
        if len(reasoning) > 100:  # Substantial reasoning
            base_factor += 0.1
        if len(reasoning) > 200:  # Detailed reasoning
            base_factor += 0.1
        
        return min(1.0, base_factor)
    
    def _calculate_processing_time_factor(self, processing_time: float) -> float:
        """Calculate confidence factor based on processing time"""
        # Optimal processing time range: 2-10 seconds
        if 2.0 <= processing_time <= 10.0:
            return 1.0
        elif 1.0 <= processing_time < 2.0:
            return 0.8  # Might be too quick
        elif 10.0 < processing_time <= 20.0:
            return 0.9  # Reasonable for complex questions
        elif processing_time > 20.0:
            return 0.7  # Might indicate processing issues
        else:
            return 0.6  # Very quick responses might lack depth
    
    def extract_clause_references(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract and validate clause references from text
        
        Args:
            text: Text containing potential clause references
            
        Returns:
            List of structured clause references
        """
        clause_references = []
        
        # Patterns for different types of clause references
        patterns = [
            # Section references
            (r'\bsection\s+(\d+(?:\.\d+)*)\b', 'section'),
            (r'\bsec\.?\s+(\d+(?:\.\d+)*)\b', 'section'),
            (r'\b§\s*(\d+(?:\.\d+)*)\b', 'section'),
            
            # Article references
            (r'\barticle\s+(\d+(?:\.\d+)*)\b', 'article'),
            (r'\bart\.?\s+(\d+(?:\.\d+)*)\b', 'article'),
            
            # Clause references
            (r'\bclause\s+(\d+(?:\.\d+)*)\b', 'clause'),
            (r'\bcl\.?\s+(\d+(?:\.\d+)*)\b', 'clause'),
            
            # Paragraph references
            (r'\bparagraph\s+(\d+(?:\.\d+)*)\b', 'paragraph'),
            (r'\bpara\.?\s+(\d+(?:\.\d+)*)\b', 'paragraph'),
            (r'\bp\.?\s+(\d+(?:\.\d+)*)\b', 'paragraph'),
            
            # Page references
            (r'\bpage\s+(\d+)\b', 'page'),
            (r'\bp\.?\s+(\d+)\b', 'page'),
            
            # Subsection references
            (r'\bsubsection\s+(\d+(?:\.\d+)*)\b', 'subsection'),
            (r'\bsubsec\.?\s+(\d+(?:\.\d+)*)\b', 'subsection'),
            
            # Chapter references
            (r'\bchapter\s+(\d+)\b', 'chapter'),
            (r'\bch\.?\s+(\d+)\b', 'chapter'),
        ]
        
        text_lower = text.lower()
        
        for pattern, ref_type in patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                reference = {
                    'type': ref_type,
                    'number': match.group(1),
                    'full_text': match.group(0),
                    'start_pos': match.start(),
                    'end_pos': match.end()
                }
                
                # Avoid duplicates
                if not any(ref['type'] == reference['type'] and 
                          ref['number'] == reference['number'] 
                          for ref in clause_references):
                    clause_references.append(reference)
        
        # Sort by position in text
        clause_references.sort(key=lambda x: x['start_pos'])
        
        return clause_references
    
    def validate_clause_references(self, references: List[Dict[str, Any]], 
                                 context_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Validate clause references against available context
        
        Args:
            references: List of clause references to validate
            context_chunks: Available context chunks
            
        Returns:
            List of validated references with confidence scores
        """
        validated_references = []
        
        # Combine all context text for validation
        context_text = " ".join([
            chunk.get('content', '') for chunk in context_chunks
        ]).lower()
        
        for ref in references:
            validated_ref = ref.copy()
            
            # Check if reference exists in context
            ref_patterns = [
                ref['full_text'],
                f"{ref['type']} {ref['number']}",
                f"{ref['type'][:3]}. {ref['number']}",  # Abbreviated form
                ref['number']  # Just the number
            ]
            
            confidence = 0.0
            found_in_context = False
            
            for pattern in ref_patterns:
                if pattern.lower() in context_text:
                    found_in_context = True
                    confidence += 0.25
            
            # Additional validation based on reference type
            if ref['type'] in ['section', 'article', 'clause']:
                # These are typically more reliable
                confidence += 0.2
            elif ref['type'] in ['page', 'paragraph']:
                # These might be less reliable without document structure
                confidence += 0.1
            
            # Boost confidence if found in context
            if found_in_context:
                confidence += 0.3
            
            validated_ref['confidence'] = min(1.0, confidence)
            validated_ref['found_in_context'] = found_in_context
            
            validated_references.append(validated_ref)
        
        return validated_references
    
    def calculate_response_confidence_factors(self, parsed_response: Dict[str, Any], 
                                            context_chunks: List[Dict[str, Any]],
                                            domain: DocumentDomain,
                                            question_type: QuestionType) -> Dict[str, float]:
        """
        Calculate multiple confidence factors for response validation
        
        Args:
            parsed_response: Parsed LLM response
            context_chunks: Context chunks used
            domain: Document domain
            question_type: Question type
            
        Returns:
            Dictionary of confidence factors
        """
        factors = {}
        
        # Answer completeness factor
        answer = parsed_response.get('answer', '')
        if len(answer) > 50:
            factors['answer_completeness'] = 0.9
        elif len(answer) > 20:
            factors['answer_completeness'] = 0.7
        else:
            factors['answer_completeness'] = 0.4
        
        # Reasoning quality factor
        reasoning = parsed_response.get('reasoning', '')
        reasoning_quality = 0.5
        
        # Check for structured reasoning indicators
        reasoning_indicators = [
            'based on', 'according to', 'as stated in', 'the document shows',
            'evidence suggests', 'analysis reveals', 'conclusion drawn'
        ]
        
        for indicator in reasoning_indicators:
            if indicator in reasoning.lower():
                reasoning_quality += 0.1
        
        factors['reasoning_quality'] = min(1.0, reasoning_quality)
        
        # Clause reference validation factor
        clause_refs = parsed_response.get('clause_references', [])
        if clause_refs:
            # Extract and validate clause references
            ref_text = ' '.join(clause_refs) if isinstance(clause_refs, list) else str(clause_refs)
            extracted_refs = self.extract_clause_references(ref_text)
            validated_refs = self.validate_clause_references(extracted_refs, context_chunks)
            
            if validated_refs:
                avg_confidence = sum(ref['confidence'] for ref in validated_refs) / len(validated_refs)
                factors['clause_reference_validity'] = avg_confidence
            else:
                factors['clause_reference_validity'] = 0.3
        else:
            factors['clause_reference_validity'] = 0.5  # Neutral if no references
        
        # Domain-specific content factor
        domain_keywords = self._get_domain_keywords(domain)
        answer_lower = answer.lower()
        
        domain_score = 0.5
        for keyword in domain_keywords:
            if keyword in answer_lower:
                domain_score += 0.05
        
        factors['domain_relevance'] = min(1.0, domain_score)
        
        # Question type alignment factor
        factors['question_type_alignment'] = self._assess_question_type_alignment(
            question_type, parsed_response
        )
        
        # Context utilization factor
        factors['context_utilization'] = self._assess_context_utilization(
            parsed_response, context_chunks
        )
        
        return factors
    
    def _get_domain_keywords(self, domain: DocumentDomain) -> List[str]:
        """Get domain-specific keywords for validation"""
        domain_keywords = {
            DocumentDomain.INSURANCE: [
                'policy', 'coverage', 'premium', 'deductible', 'claim', 'beneficiary',
                'liability', 'risk', 'underwriting', 'exclusion'
            ],
            DocumentDomain.LEGAL: [
                'contract', 'agreement', 'clause', 'provision', 'obligation', 'liability',
                'breach', 'remedy', 'jurisdiction', 'statute'
            ],
            DocumentDomain.HR: [
                'employee', 'benefits', 'policy', 'procedure', 'performance', 'leave',
                'compensation', 'training', 'disciplinary', 'termination'
            ],
            DocumentDomain.COMPLIANCE: [
                'regulation', 'requirement', 'standard', 'audit', 'violation', 'enforcement',
                'reporting', 'disclosure', 'governance', 'controls'
            ],
            DocumentDomain.GENERAL: []
        }
        
        return domain_keywords.get(domain, [])
    
    def _assess_question_type_alignment(self, question_type: QuestionType, 
                                      parsed_response: Dict[str, Any]) -> float:
        """Assess how well the response aligns with the question type"""
        answer = parsed_response.get('answer', '').lower()
        reasoning = parsed_response.get('reasoning', '').lower()
        
        alignment_score = 0.7  # Base score
        
        if question_type == QuestionType.FACTUAL:
            # Look for specific facts, dates, numbers
            if re.search(r'\b\d{4}\b|\b\d+%\b|\$\d+|\b\d+\.\d+\b', answer):
                alignment_score += 0.2
        elif question_type == QuestionType.PROCEDURAL:
            # Look for step-by-step language
            if any(word in answer + reasoning for word in ['step', 'first', 'then', 'next', 'process']):
                alignment_score += 0.2
        elif question_type == QuestionType.DEFINITION:
            # Look for definitional language
            if any(phrase in answer for phrase in ['is defined as', 'means', 'refers to', 'is a']):
                alignment_score += 0.2
        elif question_type == QuestionType.CALCULATION:
            # Look for mathematical operations or results
            if re.search(r'\+|\-|\*|\/|=|\btotal\b|\bsum\b|\bcalculated\b', answer):
                alignment_score += 0.2
        
        return min(1.0, alignment_score)
    
    def _assess_context_utilization(self, parsed_response: Dict[str, Any], 
                                  context_chunks: List[Dict[str, Any]]) -> float:
        """Assess how well the response utilizes available context"""
        if not context_chunks:
            return 0.3
        
        answer = parsed_response.get('answer', '').lower()
        reasoning = parsed_response.get('reasoning', '').lower()
        response_text = answer + ' ' + reasoning
        
        # Check how many context chunks are referenced
        chunks_referenced = 0
        total_chunks = len(context_chunks)
        
        for chunk in context_chunks:
            chunk_content = chunk.get('content', '').lower()
            
            # Look for overlapping phrases (3+ words)
            chunk_words = chunk_content.split()
            response_words = response_text.split()
            
            # Simple overlap detection
            overlap_found = False
            for i in range(len(chunk_words) - 2):
                phrase = ' '.join(chunk_words[i:i+3])
                if phrase in response_text:
                    overlap_found = True
                    break
            
            if overlap_found:
                chunks_referenced += 1
        
        utilization_ratio = chunks_referenced / total_chunks if total_chunks > 0 else 0
        
        # Convert to confidence score
        if utilization_ratio >= 0.7:
            return 1.0
        elif utilization_ratio >= 0.5:
            return 0.9
        elif utilization_ratio >= 0.3:
            return 0.7
        else:
            return 0.5
    
    def generate_enhanced_response_metadata(self, parsed_response: Dict[str, Any],
                                          context_chunks: List[Dict[str, Any]],
                                          domain: DocumentDomain,
                                          question_type: QuestionType,
                                          processing_time: float) -> Dict[str, Any]:
        """
        Generate comprehensive metadata for response analysis
        
        Args:
            parsed_response: Parsed LLM response
            context_chunks: Context chunks used
            domain: Document domain
            question_type: Question type
            processing_time: Processing time
            
        Returns:
            Enhanced metadata dictionary
        """
        # Calculate confidence factors
        confidence_factors = self.calculate_response_confidence_factors(
            parsed_response, context_chunks, domain, question_type
        )
        
        # Extract and validate clause references
        clause_refs = parsed_response.get('clause_references', [])
        if clause_refs:
            ref_text = ' '.join(clause_refs) if isinstance(clause_refs, list) else str(clause_refs)
            extracted_refs = self.extract_clause_references(ref_text)
            validated_refs = self.validate_clause_references(extracted_refs, context_chunks)
        else:
            extracted_refs = []
            validated_refs = []
        
        # Calculate overall confidence score
        overall_confidence = sum(confidence_factors.values()) / len(confidence_factors)
        
        # Generate response quality assessment
        quality_assessment = self._assess_response_quality(
            parsed_response, confidence_factors, overall_confidence
        )
        
        metadata = {
            'confidence_factors': confidence_factors,
            'overall_confidence': overall_confidence,
            'clause_references': {
                'extracted': extracted_refs,
                'validated': validated_refs,
                'total_found': len(extracted_refs),
                'total_validated': len(validated_refs)
            },
            'quality_assessment': quality_assessment,
            'response_analysis': {
                'answer_length': len(parsed_response.get('answer', '')),
                'reasoning_length': len(parsed_response.get('reasoning', '')),
                'has_domain_fields': bool(parsed_response.get('additional_fields')),
                'domain_field_count': len(parsed_response.get('additional_fields', {})),
                'processing_time': processing_time
            },
            'validation_flags': self._generate_validation_flags(
                parsed_response, confidence_factors
            )
        }
        
        return metadata
    
    def _assess_response_quality(self, parsed_response: Dict[str, Any],
                               confidence_factors: Dict[str, float],
                               overall_confidence: float) -> Dict[str, Any]:
        """Assess overall response quality"""
        quality_grade = 'C'  # Default
        
        if overall_confidence >= 0.9:
            quality_grade = 'A'
        elif overall_confidence >= 0.8:
            quality_grade = 'B'
        elif overall_confidence >= 0.7:
            quality_grade = 'C'
        elif overall_confidence >= 0.6:
            quality_grade = 'D'
        else:
            quality_grade = 'F'
        
        # Identify strengths and weaknesses
        strengths = []
        weaknesses = []
        
        for factor, score in confidence_factors.items():
            if score >= 0.8:
                strengths.append(factor)
            elif score <= 0.5:
                weaknesses.append(factor)
        
        return {
            'grade': quality_grade,
            'score': overall_confidence,
            'strengths': strengths,
            'weaknesses': weaknesses,
            'recommendations': self._generate_quality_recommendations(weaknesses)
        }
    
    def _generate_quality_recommendations(self, weaknesses: List[str]) -> List[str]:
        """Generate recommendations based on identified weaknesses"""
        recommendations = []
        
        if 'answer_completeness' in weaknesses:
            recommendations.append("Consider providing more detailed answers")
        
        if 'reasoning_quality' in weaknesses:
            recommendations.append("Improve reasoning explanation with more context")
        
        if 'clause_reference_validity' in weaknesses:
            recommendations.append("Verify clause references against source documents")
        
        if 'domain_relevance' in weaknesses:
            recommendations.append("Include more domain-specific terminology")
        
        if 'context_utilization' in weaknesses:
            recommendations.append("Better utilize available context information")
        
        return recommendations
    
    def _generate_validation_flags(self, parsed_response: Dict[str, Any],
                                 confidence_factors: Dict[str, float]) -> Dict[str, bool]:
        """Generate validation flags for response quality control"""
        return {
            'high_confidence': confidence_factors.get('overall_confidence', 0) >= 0.8,
            'has_reasoning': bool(parsed_response.get('reasoning', '').strip()),
            'has_clause_references': bool(parsed_response.get('clause_references')),
            'adequate_length': len(parsed_response.get('answer', '')) >= 20,
            'domain_specific': bool(parsed_response.get('additional_fields')),
            'context_utilized': confidence_factors.get('context_utilization', 0) >= 0.6,
            'needs_review': confidence_factors.get('overall_confidence', 0) < 0.6
        }
    
    async def process_multiple_queries(self, questions: List[str], 
                                     context_chunks_list: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Process multiple queries with token optimization
        
        Args:
            questions: List of questions
            context_chunks_list: List of context chunks for each question
            
        Returns:
            List of processed answers with token usage metadata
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
            total_tokens = 0
            total_cost = 0.0
            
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
                        "error": str(result),
                        "token_usage": None,
                        "estimated_cost": 0.0
                    })
                else:
                    processed_results.append(result)
                    if result.get("token_usage"):
                        total_tokens += result["token_usage"]["total_tokens"]
                        total_cost += result.get("estimated_cost", 0.0)
            
            logger.info(f"Processed {len(processed_results)} queries, "
                       f"total tokens: {total_tokens}, total cost: ${total_cost:.4f}")
            return processed_results
            
        except Exception as e:
            logger.error(f"Failed to process multiple queries: {str(e)}")
            return []
    
    def optimize_context_for_tokens(self, context_chunks: List[Dict[str, Any]], 
                                   question: str, max_context_tokens: int = 3000,
                                   strategy: SelectionStrategy = SelectionStrategy.HIERARCHICAL) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Optimize context chunks using smart context selection
        
        Args:
            context_chunks: List of context chunks
            question: The question being asked
            max_context_tokens: Maximum tokens for context
            strategy: Selection strategy to use
            
        Returns:
            Tuple of (optimized chunks, selection metadata)
        """
        if not context_chunks:
            return [], {}
        
        # Use the smart context selector
        selection_result = context_selector.select_context_chunks(
            context_chunks, question, max_context_tokens, strategy
        )
        
        # Analyze context quality
        quality_analysis = context_selector.analyze_context_quality(
            selection_result.selected_chunks, question
        )
        
        # Combine metadata
        combined_metadata = {
            **selection_result.selection_metadata,
            **selection_result.optimization_stats,
            "quality_analysis": quality_analysis
        }
        
        logger.info(f"Smart context optimization: {len(selection_result.selected_chunks)} chunks selected, "
                   f"quality grade: {quality_analysis['quality_grade']}, "
                   f"token utilization: {selection_result.optimization_stats.get('token_utilization', 0):.2%}")
        
        return selection_result.selected_chunks, combined_metadata
    
    async def process_query_optimized(self, question: str, context_chunks: List[Dict[str, Any]], 
                                    max_context_tokens: int = 3000,
                                    strategy: SelectionStrategy = SelectionStrategy.HIERARCHICAL,
                                    domain: Optional[DocumentDomain] = None,
                                    question_type: Optional[QuestionType] = None) -> Dict[str, Any]:
        """
        Process query with smart context optimization for token efficiency
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            max_context_tokens: Maximum tokens for context
            strategy: Context selection strategy
            
        Returns:
            Processed answer with comprehensive optimization metadata
        """
        # Optimize context using smart selection
        optimized_chunks, optimization_metadata = self.optimize_context_for_tokens(
            context_chunks, question, max_context_tokens, strategy
        )
        
        # Process with optimized context and enhanced prompting
        result = await self.process_query(question, optimized_chunks, domain, question_type)
        
        # Add comprehensive optimization metadata
        result["optimization_metadata"] = optimization_metadata
        
        return result
    
    def get_token_usage_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get token usage statistics for LLM operations"""
        return token_monitor.get_usage_stats(hours)
    
    def estimate_query_cost(self, question: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Estimate the cost of processing a query before execution
        
        Args:
            question: User question
            context_chunks: Context chunks
            
        Returns:
            Cost estimation details
        """
        system_prompt = self._create_system_prompt()
        query_prompt = self._create_query_prompt(question, context_chunks)
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query_prompt}
        ]
        
        estimated_prompt_tokens = token_monitor.estimate_tokens_for_messages(messages, self.model)
        estimated_completion_tokens = token_monitor.counter.estimate_completion_tokens(
            estimated_prompt_tokens, self.max_tokens
        )
        
        # Create temporary usage object for cost calculation
        temp_usage = TokenUsage(
            prompt_tokens=estimated_prompt_tokens,
            completion_tokens=estimated_completion_tokens,
            total_tokens=estimated_prompt_tokens + estimated_completion_tokens,
            model=self.model,
            operation_type="chat_completion"
        )
        
        estimated_cost = token_monitor.calculate_cost(temp_usage)
        
        return {
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "estimated_completion_tokens": estimated_completion_tokens,
            "estimated_total_tokens": temp_usage.total_tokens,
            "estimated_cost": estimated_cost,
            "context_chunks_count": len(context_chunks),
            "budget_status": token_monitor.get_budget_status()
        }
    
    async def process_query_with_hierarchical_context(self, question: str, context_chunks: List[Dict[str, Any]], 
                                                    max_context_tokens: int = 3000) -> Dict[str, Any]:
        """
        Process query using hierarchical context optimization
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            max_context_tokens: Maximum tokens for context
            
        Returns:
            Processed answer with hierarchical optimization metadata
        """
        # Use hierarchical context optimization
        selection_result = context_selector.optimize_context_hierarchy(
            context_chunks, question, max_context_tokens
        )
        
        # Process with optimized context
        result = await self.process_query(question, selection_result.selected_chunks)
        
        # Add hierarchical optimization metadata
        result["hierarchical_optimization"] = {
            **selection_result.selection_metadata,
            **selection_result.optimization_stats,
            "quality_analysis": context_selector.analyze_context_quality(
                selection_result.selected_chunks, question
            )
        }
        
        return result
    
    def select_optimal_context_strategy(self, context_chunks: List[Dict[str, Any]], 
                                      question: str, max_tokens: int = 3000) -> SelectionStrategy:
        """
        Automatically select the optimal context selection strategy
        
        Args:
            context_chunks: Available context chunks
            question: The question being asked
            max_tokens: Maximum tokens available
            
        Returns:
            Recommended selection strategy
        """
        if not context_chunks:
            return SelectionStrategy.RELEVANCE_ONLY
        
        # Analyze context characteristics
        total_chunks = len(context_chunks)
        high_relevance_chunks = sum(1 for chunk in context_chunks if chunk.get('similarity_score', 0) >= 0.8)
        avg_relevance = sum(chunk.get('similarity_score', 0) for chunk in context_chunks) / total_chunks
        
        # Estimate total tokens
        total_tokens = sum(token_monitor.estimate_tokens(chunk.get('content', ''), self.model) for chunk in context_chunks)
        token_pressure = total_tokens / max_tokens if max_tokens > 0 else 1.0
        
        # Decision logic
        if total_chunks <= 3:
            # Few chunks - use relevance only
            return SelectionStrategy.RELEVANCE_ONLY
        elif high_relevance_chunks >= 3 and token_pressure > 2.0:
            # Many high-quality chunks with token pressure - use hierarchical
            return SelectionStrategy.HIERARCHICAL
        elif avg_relevance < 0.6:
            # Low average relevance - focus on diversity
            return SelectionStrategy.DIVERSITY_OPTIMIZED
        elif token_pressure > 1.5:
            # High token pressure - use token-aware selection
            return SelectionStrategy.TOKEN_AWARE
        else:
            # Default to hierarchical for balanced optimization
            return SelectionStrategy.HIERARCHICAL
    
    async def process_query_with_adaptive_context(self, question: str, context_chunks: List[Dict[str, Any]], 
                                                max_context_tokens: int = 3000) -> Dict[str, Any]:
        """
        Process query with adaptive context selection strategy
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            max_context_tokens: Maximum tokens for context
            
        Returns:
            Processed answer with adaptive optimization metadata
        """
        # Select optimal strategy
        optimal_strategy = self.select_optimal_context_strategy(context_chunks, question, max_context_tokens)
        
        # Process with optimal strategy
        result = await self.process_query_optimized(
            question, context_chunks, max_context_tokens, optimal_strategy
        )
        
        # Add strategy selection metadata
        result["adaptive_optimization"] = {
            "selected_strategy": optimal_strategy.value,
            "strategy_selection_factors": {
                "total_chunks": len(context_chunks),
                "high_relevance_chunks": sum(1 for chunk in context_chunks if chunk.get('similarity_score', 0) >= 0.8),
                "average_relevance": sum(chunk.get('similarity_score', 0) for chunk in context_chunks) / len(context_chunks) if context_chunks else 0,
                "estimated_total_tokens": sum(token_monitor.estimate_tokens(chunk.get('content', ''), self.model) for chunk in context_chunks),
                "token_pressure_ratio": sum(token_monitor.estimate_tokens(chunk.get('content', ''), self.model) for chunk in context_chunks) / max_context_tokens if max_context_tokens > 0 else 0
            }
        }
        
        return result
    
    async def process_multiple_queries_parallel(
        self,
        questions: List[str],
        context_chunks_list: List[List[Dict[str, Any]]],
        max_concurrent: int = 5
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Process multiple queries in parallel with resource management
        
        Args:
            questions: List of questions to process
            context_chunks_list: List of context chunks for each question
            max_concurrent: Maximum number of concurrent LLM calls
            
        Returns:
            Tuple of (answers, processing_metadata)
        """
        start_time = time.time()
        
        if len(questions) != len(context_chunks_list):
            raise ValueError("Number of questions must match number of context chunk lists")
        
        logger.info(f"Starting parallel processing of {len(questions)} questions with max_concurrent={max_concurrent}")
        
        # Define the processing function for each question
        async def process_single_query(question: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
            try:
                return await self.process_query_optimized(question, context_chunks)
            except Exception as e:
                logger.error(f"Failed to process question '{question[:50]}...': {str(e)}")
                return {
                    "question": question,
                    "answer": "Failed to process question due to an error",
                    "error": str(e),
                    "confidence_score": 0.0,
                    "processing_time": 0.0,
                    "source_chunks": context_chunks
                }
        
        # Use parallel processor for concurrent question processing
        answers, processing_stats = await parallel_processor.process_questions_parallel(
            questions,
            context_chunks_list,
            process_single_query
        )
        
        total_processing_time = time.time() - start_time
        
        # Calculate aggregate statistics
        successful_answers = [a for a in answers if "error" not in a]
        failed_answers = [a for a in answers if "error" in a]
        
        avg_confidence = sum(a.get("confidence_score", 0) for a in successful_answers) / len(successful_answers) if successful_answers else 0
        total_tokens = sum(a.get("token_usage", {}).get("total_tokens", 0) for a in answers)
        total_cost = sum(a.get("estimated_cost", 0) for a in answers)
        
        # Compile processing metadata
        processing_metadata = {
            "total_processing_time": total_processing_time,
            "questions_processed": len(questions),
            "successful_answers": len(successful_answers),
            "failed_answers": len(failed_answers),
            "average_confidence_score": avg_confidence,
            "total_token_usage": total_tokens,
            "total_estimated_cost": total_cost,
            "parallel_efficiency": len(questions) / total_processing_time if total_processing_time > 0 else 0,
            "batch_processing_stats": {
                "total_tasks": processing_stats.total_tasks,
                "successful_tasks": processing_stats.successful_tasks,
                "failed_tasks": processing_stats.failed_tasks,
                "average_task_time": processing_stats.average_task_time,
                "throughput_per_second": processing_stats.throughput_per_second
            },
            "resource_utilization": parallel_processor.get_resource_status()
        }
        
        logger.info(f"Parallel query processing completed: {len(successful_answers)}/{len(questions)} successful, "
                   f"{total_processing_time:.2f}s total, {processing_metadata['parallel_efficiency']:.2f} questions/sec")
        
        return answers, processing_metadata
    
    async def process_document_chunks_parallel(
        self,
        document_chunks: List[Dict[str, Any]],
        processing_func: callable,
        batch_size: int = 10,
        max_concurrent: int = 3
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Process document chunks in parallel for operations like analysis or enhancement
        
        Args:
            document_chunks: List of document chunks to process
            processing_func: Function to process each chunk
            batch_size: Size of batches for processing
            max_concurrent: Maximum concurrent operations
            
        Returns:
            Tuple of (processed_chunks, processing_metadata)
        """
        start_time = time.time()
        
        logger.info(f"Starting parallel processing of {len(document_chunks)} document chunks")
        
        # Process chunks in parallel
        results, processing_stats = await parallel_processor.process_batch_async(
            document_chunks,
            processing_func,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=batch_size
        )
        
        # Extract successful results
        processed_chunks = []
        for result in results:
            if result.success:
                processed_chunks.append(result.result)
            else:
                # Keep original chunk with error information
                error_chunk = document_chunks[results.index(result)].copy()
                error_chunk["processing_error"] = result.error
                processed_chunks.append(error_chunk)
        
        total_processing_time = time.time() - start_time
        
        processing_metadata = {
            "total_processing_time": total_processing_time,
            "chunks_processed": len(document_chunks),
            "successful_chunks": processing_stats.successful_tasks,
            "failed_chunks": processing_stats.failed_tasks,
            "average_chunk_time": processing_stats.average_task_time,
            "throughput_per_second": processing_stats.throughput_per_second,
            "parallel_efficiency": len(document_chunks) / total_processing_time if total_processing_time > 0 else 0
        }
        
        logger.info(f"Parallel chunk processing completed: {processing_stats.successful_tasks}/{len(document_chunks)} successful")
        
        return processed_chunks, processing_metadata
    
    async def process_query_with_enhanced_formatting(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        domain: Optional[DocumentDomain] = None,
        question_type: Optional[QuestionType] = None,
        optimization_strategy: OptimizationStrategy = OptimizationStrategy.COMPLEXITY_BASED
    ) -> Dict[str, Any]:
        """
        Process a query with enhanced response formatting and optimization
        
        Args:
            question: User question
            context_chunks: Relevant document chunks
            domain: Document domain (auto-detected if None)
            question_type: Question type (auto-detected if None)
            optimization_strategy: Strategy for response optimization
            
        Returns:
            Enhanced answer with detailed formatting and attribution
        """
        start_time = time.time()
        
        try:
            # First get the basic LLM response
            basic_result = await self.process_query(question, context_chunks, domain, question_type)
            
            if "error" in basic_result:
                return basic_result
            
            # Extract token usage info
            token_usage_dict = basic_result.get("token_usage", {})
            token_usage = None
            if token_usage_dict:
                from ..models.schemas import TokenUsageInfo
                token_usage = TokenUsageInfo(
                    prompt_tokens=token_usage_dict.get("prompt_tokens", 0),
                    completion_tokens=token_usage_dict.get("completion_tokens", 0),
                    total_tokens=token_usage_dict.get("total_tokens", 0),
                    estimated_cost=token_usage_dict.get("estimated_cost", 0.0),
                    model=token_usage_dict.get("model", self.model),
                    operation_type=token_usage_dict.get("operation_type", "chat_completion")
                )
            
            # Prepare processing metadata
            processing_metadata = {
                "processing_time": basic_result.get("processing_time", 0.0),
                "domain": basic_result.get("domain", "general"),
                "question_type": basic_result.get("question_type", "general"),
                "cache_hit": basic_result.get("cache_hit", False),
                "enhanced_metadata": basic_result.get("enhanced_metadata", {})
            }
            
            # Format enhanced answer
            enhanced_answer = await response_formatter.format_enhanced_answer(
                question=question,
                raw_llm_response=basic_result.get("raw_llm_response", basic_result["answer"]),
                context_chunks=context_chunks,
                processing_metadata=processing_metadata,
                token_usage=token_usage
            )
            
            # Optimize response length and quality
            optimized_answer = await response_optimizer.optimize_response_length(
                enhanced_answer,
                optimization_strategy
            )
            
            # Validate answer quality
            quality_metrics = await response_optimizer.validate_answer_quality(
                optimized_answer,
                context_chunks
            )
            
            # Prepare final result
            result = {
                "question": question,
                "enhanced_answer": optimized_answer,
                "quality_metrics": quality_metrics,
                "processing_time": time.time() - start_time,
                "basic_result": basic_result  # Include basic result for backward compatibility
            }
            
            # Cache the enhanced result
            context_hash = cache_service.generate_context_hash(context_chunks)
            await cache_service.cache_llm_response(
                question, context_hash, self.model, result, ttl=3600
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing query with enhanced formatting: {str(e)}", exc_info=True)
            
            # Fallback to basic processing
            try:
                basic_result = await self.process_query(question, context_chunks, domain, question_type)
                return {
                    "question": question,
                    "enhanced_answer": None,
                    "quality_metrics": None,
                    "processing_time": time.time() - start_time,
                    "basic_result": basic_result,
                    "error": f"Enhanced formatting failed: {str(e)}"
                }
            except Exception as fallback_error:
                return {
                    "question": question,
                    "enhanced_answer": None,
                    "quality_metrics": None,
                    "processing_time": time.time() - start_time,
                    "basic_result": None,
                    "error": f"Both enhanced and basic processing failed: {str(e)}, {str(fallback_error)}"
                }
    
    async def process_multiple_queries_with_consistency_check(
        self,
        questions: List[str],
        context_chunks: List[Dict[str, Any]],
        domain: Optional[DocumentDomain] = None,
        optimization_strategy: OptimizationStrategy = OptimizationStrategy.COMPLEXITY_BASED
    ) -> Dict[str, Any]:
        """
        Process multiple queries with consistency checking
        
        Args:
            questions: List of questions to process
            context_chunks: Relevant document chunks
            domain: Document domain (auto-detected if None)
            optimization_strategy: Strategy for response optimization
            
        Returns:
            Results with consistency analysis
        """
        start_time = time.time()
        
        try:
            # Process all questions with enhanced formatting
            enhanced_answers = []
            processing_errors = []
            
            for question in questions:
                try:
                    result = await self.process_query_with_enhanced_formatting(
                        question, context_chunks, domain, None, optimization_strategy
                    )
                    
                    if result.get("enhanced_answer"):
                        enhanced_answers.append(result["enhanced_answer"])
                    else:
                        processing_errors.append({
                            "question": question,
                            "error": result.get("error", "Unknown error")
                        })
                        
                except Exception as e:
                    processing_errors.append({
                        "question": question,
                        "error": str(e)
                    })
            
            # Check consistency across answers
            consistency_check = None
            if len(enhanced_answers) > 1:
                consistency_check = await response_optimizer.check_answer_consistency(
                    enhanced_answers,
                    similarity_threshold=0.7
                )
            
            # Calculate overall quality metrics
            overall_quality = None
            if enhanced_answers:
                quality_scores = []
                for answer in enhanced_answers:
                    quality_metrics = await response_optimizer.validate_answer_quality(
                        answer, context_chunks
                    )
                    quality_scores.append(quality_metrics.overall_score)
                
                overall_quality = {
                    "average_quality": sum(quality_scores) / len(quality_scores),
                    "min_quality": min(quality_scores),
                    "max_quality": max(quality_scores),
                    "quality_variance": self._calculate_variance(quality_scores)
                }
            
            return {
                "questions": questions,
                "enhanced_answers": enhanced_answers,
                "consistency_check": consistency_check,
                "overall_quality": overall_quality,
                "processing_errors": processing_errors,
                "total_processing_time": time.time() - start_time,
                "successful_answers": len(enhanced_answers),
                "failed_answers": len(processing_errors)
            }
            
        except Exception as e:
            logger.error(f"Error processing multiple queries with consistency check: {str(e)}", exc_info=True)
            return {
                "questions": questions,
                "enhanced_answers": [],
                "consistency_check": None,
                "overall_quality": None,
                "processing_errors": [{"error": str(e)}],
                "total_processing_time": time.time() - start_time,
                "successful_answers": 0,
                "failed_answers": len(questions)
            }
    
    def _calculate_variance(self, values: List[float]) -> float:
        """Calculate variance of a list of values"""
        if not values:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance

# Global instance
llm_service = LLMService()
