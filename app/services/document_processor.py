"""
Document processing service for handling PDFs, DOCX, and email files
"""

import os
import hashlib
import tempfile
import re
import asyncio
from typing import List, Dict, Any, Optional, Tuple, NamedTuple
from urllib.parse import urlparse
import requests
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

# Document processing libraries
import PyPDF2
from docx import Document as DocxDocument
import email
from email import policy
from email.parser import BytesParser

from ..core.config import settings
from ..core.logging import logger
from .parallel_processor import parallel_processor, ProcessingMode
from .cache_service import cache_service

class DocumentType(Enum):
    """Document type enumeration"""
    PDF = "pdf"
    DOCX = "docx"
    EMAIL = "eml"

@dataclass
class DocumentStructure:
    """Document structure information"""
    headers: List[Dict[str, Any]]
    paragraphs: List[Dict[str, Any]]
    tables: List[Dict[str, Any]]
    sections: List[Dict[str, Any]]
    page_breaks: List[int]

@dataclass
class ChunkMetadata:
    """Enhanced metadata for text chunks"""
    chunk_index: int
    content_hash: str
    word_count: int
    char_count: int
    start_pos: int
    end_pos: int
    document_section: Optional[str]
    page_number: Optional[int]
    structure_type: str  # paragraph, header, table, list
    parent_section: Optional[str]
    confidence_score: float
    overlap_with_previous: int
    overlap_with_next: int

class SmartChunker:
    """Intelligent text chunking that respects document structure"""
    
    def __init__(self, chunk_size: int = 1000, overlap_ratio: float = 0.1):
        self.base_chunk_size = chunk_size
        self.overlap_ratio = overlap_ratio
        self.min_chunk_size = max(100, chunk_size // 4)
        self.max_chunk_size = chunk_size * 2
        
        # Structure patterns
        self.header_patterns = [
            r'^#{1,6}\s+.+$',  # Markdown headers
            r'^[A-Z][A-Z\s]{2,}:?\s*$',  # ALL CAPS headers
            r'^\d+\.\s+[A-Z].+$',  # Numbered sections
            r'^[IVX]+\.\s+[A-Z].+$',  # Roman numeral sections
            r'^[A-Z]\.\s+[A-Z].+$',  # Letter sections
        ]
        
        self.section_break_patterns = [
            r'\n\s*\n\s*\n',  # Multiple line breaks
            r'---+',  # Horizontal rules
            r'===+',  # Double line breaks
            r'\f',  # Form feed (page break)
        ]
        
        self.sentence_endings = r'[.!?]+(?:\s|$)'
        self.paragraph_endings = r'\n\s*\n'
    
    def analyze_document_structure(self, text: str, doc_type: DocumentType) -> DocumentStructure:
        """Analyze document structure to identify headers, sections, etc."""
        headers = []
        paragraphs = []
        tables = []
        sections = []
        page_breaks = []
        
        lines = text.split('\n')
        current_pos = 0
        
        for i, line in enumerate(lines):
            line_start = current_pos
            line_end = current_pos + len(line)
            
            # Detect headers
            if self._is_header(line):
                headers.append({
                    'text': line.strip(),
                    'line_number': i,
                    'start_pos': line_start,
                    'end_pos': line_end,
                    'level': self._get_header_level(line)
                })
            
            # Detect page breaks (for PDFs)
            if doc_type == DocumentType.PDF and '--- Page' in line:
                page_number = self._extract_page_number(line)
                if page_number:
                    page_breaks.append(current_pos)
            
            # Detect table-like structures
            if self._is_table_row(line):
                tables.append({
                    'text': line.strip(),
                    'line_number': i,
                    'start_pos': line_start,
                    'end_pos': line_end
                })
            
            current_pos = line_end + 1  # +1 for newline
        
        # Identify sections based on headers
        sections = self._identify_sections(headers, len(text))
        
        # Identify paragraphs
        paragraphs = self._identify_paragraphs(text)
        
        return DocumentStructure(
            headers=headers,
            paragraphs=paragraphs,
            tables=tables,
            sections=sections,
            page_breaks=page_breaks
        )
    
    def _is_header(self, line: str) -> bool:
        """Check if a line is likely a header"""
        line = line.strip()
        if not line:
            return False
        
        for pattern in self.header_patterns:
            if re.match(pattern, line, re.MULTILINE):
                return True
        
        # Additional heuristics
        if (len(line) < 100 and 
            line.isupper() and 
            len(line.split()) > 1 and 
            not line.endswith('.')):
            return True
        
        return False
    
    def _get_header_level(self, line: str) -> int:
        """Determine header level (1-6)"""
        line = line.strip()
        
        # Markdown style
        if line.startswith('#'):
            return min(6, len(line) - len(line.lstrip('#')))
        
        # Numbered sections
        if re.match(r'^\d+\.\s+', line):
            return 2
        
        # Roman numerals
        if re.match(r'^[IVX]+\.\s+', line):
            return 1
        
        # Letter sections
        if re.match(r'^[A-Z]\.\s+', line):
            return 3
        
        # All caps (likely main header)
        if line.isupper():
            return 1
        
        return 2
    
    def _extract_page_number(self, line: str) -> Optional[int]:
        """Extract page number from page break line"""
        match = re.search(r'Page (\d+)', line)
        return int(match.group(1)) if match else None
    
    def _is_table_row(self, line: str) -> bool:
        """Check if line appears to be part of a table"""
        line = line.strip()
        if not line:
            return False
        
        # Look for pipe separators (most common)
        if '|' in line and line.count('|') >= 2:
            return True
        
        # Look for tab separators
        if '\t' in line and line.count('\t') >= 2:
            return True
        
        # Look for multiple spaces (table columns)
        if '  ' in line:
            # Count sequences of multiple spaces
            space_sequences = len([m for m in re.finditer(r'  +', line)])
            if space_sequences >= 2:
                return True
        
        # Look for table drawing characters
        table_chars = ['─', '┌', '└', '├', '┤', '┬', '┴', '┼']
        if any(char in line for char in table_chars):
            return True
        
        return False
    
    def _identify_sections(self, headers: List[Dict], text_length: int) -> List[Dict[str, Any]]:
        """Identify document sections based on headers"""
        sections = []
        
        for i, header in enumerate(headers):
            start_pos = header['start_pos']
            end_pos = headers[i + 1]['start_pos'] if i + 1 < len(headers) else text_length
            
            sections.append({
                'title': header['text'],
                'level': header['level'],
                'start_pos': start_pos,
                'end_pos': end_pos,
                'length': end_pos - start_pos
            })
        
        return sections
    
    def _identify_paragraphs(self, text: str) -> List[Dict[str, Any]]:
        """Identify paragraphs in the text"""
        paragraphs = []
        
        # Split by double newlines to identify paragraphs
        paragraph_texts = re.split(r'\n\s*\n', text)
        current_pos = 0
        
        for i, para_text in enumerate(paragraph_texts):
            para_text = para_text.strip()
            if para_text:
                start_pos = text.find(para_text, current_pos)
                if start_pos != -1:
                    end_pos = start_pos + len(para_text)
                    paragraphs.append({
                        'text': para_text,
                        'index': i,
                        'start_pos': start_pos,
                        'end_pos': end_pos,
                        'word_count': len(para_text.split())
                    })
                    current_pos = end_pos
        
        return paragraphs
    
    def create_smart_chunks(self, text: str, doc_type: DocumentType, 
                          document_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create intelligent chunks that respect document structure"""
        
        # Analyze document structure
        structure = self.analyze_document_structure(text, doc_type)
        
        # Determine optimal chunk size based on document type and content
        optimal_chunk_size = self._calculate_optimal_chunk_size(text, doc_type, structure)
        
        chunks = []
        
        if structure.sections:
            # Use section-based chunking
            chunks = self._create_section_based_chunks(text, structure, optimal_chunk_size, document_metadata)
        else:
            # Fall back to paragraph-based chunking
            chunks = self._create_paragraph_based_chunks(text, structure, optimal_chunk_size, document_metadata)
        
        # Optimize overlaps
        chunks = self._optimize_chunk_overlaps(chunks, text)
        
        # Add enhanced metadata
        chunks = self._enrich_chunk_metadata(chunks, structure, document_metadata)
        
        return chunks
    
    def _calculate_optimal_chunk_size(self, text: str, doc_type: DocumentType, 
                                    structure: DocumentStructure) -> int:
        """Calculate optimal chunk size based on document characteristics"""
        
        base_size = self.base_chunk_size
        
        # Adjust based on document type
        if doc_type == DocumentType.EMAIL:
            # Emails are usually shorter, use smaller chunks
            base_size = int(base_size * 0.7)
        elif doc_type == DocumentType.PDF:
            # PDFs might have more structured content
            base_size = int(base_size * 1.2)
        
        # Adjust based on content density
        avg_paragraph_length = 0
        if structure.paragraphs:
            avg_paragraph_length = sum(p['word_count'] for p in structure.paragraphs) / len(structure.paragraphs)
        
        if avg_paragraph_length > 100:
            # Dense content, use larger chunks
            base_size = int(base_size * 1.3)
        elif avg_paragraph_length < 30:
            # Sparse content, use smaller chunks
            base_size = int(base_size * 0.8)
        
        # Ensure within bounds
        return max(self.min_chunk_size, min(self.max_chunk_size, base_size))
    
    def _create_section_based_chunks(self, text: str, structure: DocumentStructure, 
                                   chunk_size: int, document_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create chunks based on document sections"""
        chunks = []
        chunk_index = 0
        
        for section in structure.sections:
            section_text = text[section['start_pos']:section['end_pos']].strip()
            
            if len(section_text) <= chunk_size:
                # Section fits in one chunk
                chunk = self._create_chunk(
                    content=section_text,
                    chunk_index=chunk_index,
                    start_pos=section['start_pos'],
                    end_pos=section['end_pos'],
                    structure_type='section',
                    section_title=section['title'],
                    document_metadata=document_metadata
                )
                chunks.append(chunk)
                chunk_index += 1
            else:
                # Split section into multiple chunks
                section_chunks = self._split_text_intelligently(
                    section_text, chunk_size, section['start_pos'], 
                    chunk_index, 'section', section['title'], document_metadata
                )
                chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        
        return chunks
    
    def _create_paragraph_based_chunks(self, text: str, structure: DocumentStructure, 
                                     chunk_size: int, document_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create chunks based on paragraphs when sections are not available"""
        chunks = []
        chunk_index = 0
        current_chunk_text = ""
        current_start_pos = 0
        
        for paragraph in structure.paragraphs:
            para_text = paragraph['text']
            
            # Check if adding this paragraph would exceed chunk size
            if current_chunk_text and len(current_chunk_text + "\n\n" + para_text) > chunk_size:
                # Create chunk with current content
                chunk = self._create_chunk(
                    content=current_chunk_text.strip(),
                    chunk_index=chunk_index,
                    start_pos=current_start_pos,
                    end_pos=current_start_pos + len(current_chunk_text),
                    structure_type='paragraph',
                    document_metadata=document_metadata
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk
                current_chunk_text = para_text
                current_start_pos = paragraph['start_pos']
            else:
                # Add paragraph to current chunk
                if current_chunk_text:
                    current_chunk_text += "\n\n" + para_text
                else:
                    current_chunk_text = para_text
                    current_start_pos = paragraph['start_pos']
        
        # Add final chunk if there's remaining content
        if current_chunk_text.strip():
            chunk = self._create_chunk(
                content=current_chunk_text.strip(),
                chunk_index=chunk_index,
                start_pos=current_start_pos,
                end_pos=current_start_pos + len(current_chunk_text),
                structure_type='paragraph',
                document_metadata=document_metadata
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_text_intelligently(self, text: str, chunk_size: int, base_start_pos: int, 
                                start_chunk_index: int, structure_type: str, 
                                section_title: Optional[str], document_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split text intelligently at natural boundaries"""
        chunks = []
        current_pos = 0
        chunk_index = start_chunk_index
        
        while current_pos < len(text):
            end_pos = min(current_pos + chunk_size, len(text))
            
            # Try to break at natural boundaries
            if end_pos < len(text):
                # Look for sentence boundaries
                for i in range(end_pos, max(current_pos + chunk_size // 2, current_pos), -1):
                    if re.match(self.sentence_endings, text[i:i+2]):
                        end_pos = i + 1
                        break
                else:
                    # Look for paragraph boundaries
                    for i in range(end_pos, max(current_pos + chunk_size // 2, current_pos), -1):
                        if text[i:i+2] == '\n\n':
                            end_pos = i
                            break
            
            chunk_text = text[current_pos:end_pos].strip()
            
            if chunk_text:
                chunk = self._create_chunk(
                    content=chunk_text,
                    chunk_index=chunk_index,
                    start_pos=base_start_pos + current_pos,
                    end_pos=base_start_pos + end_pos,
                    structure_type=structure_type,
                    section_title=section_title,
                    document_metadata=document_metadata
                )
                chunks.append(chunk)
                chunk_index += 1
            
            current_pos = end_pos
        
        return chunks
    
    def _create_chunk(self, content: str, chunk_index: int, start_pos: int, end_pos: int,
                     structure_type: str, section_title: Optional[str] = None,
                     document_metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Create a chunk with enhanced metadata"""
        
        return {
            "chunk_index": chunk_index,
            "content": content,
            "content_hash": hashlib.sha256(content.encode()).hexdigest(),
            "word_count": len(content.split()),
            "char_count": len(content),
            "start_pos": start_pos,
            "end_pos": end_pos,
            "structure_type": structure_type,
            "section_title": section_title,
            "metadata": document_metadata.copy() if document_metadata else {},
            "confidence_score": self._calculate_chunk_confidence(content, structure_type),
            "overlap_with_previous": 0,  # Will be calculated in optimization step
            "overlap_with_next": 0       # Will be calculated in optimization step
        }
    
    def _calculate_chunk_confidence(self, content: str, structure_type: str) -> float:
        """Calculate confidence score for chunk quality"""
        # Start with structure type base score
        structure_scores = {
            'section': 0.9,
            'paragraph': 0.8,
            'sentence': 0.6,
            'fragment': 0.4  # Increased base score for fragments
        }
        score = structure_scores.get(structure_type, 0.5)
        
        # Adjust based on content characteristics
        words = content.split()
        word_count = len(words)
        
        # Prefer chunks with complete sentences
        sentence_count = len(re.findall(self.sentence_endings, content))
        if sentence_count > 0:
            score += 0.1
        
        # Adjust based on word count (less harsh penalties)
        if word_count < 5:
            score -= 0.3  # Very short content
        elif word_count < 10:
            score -= 0.1  # Short content
        elif word_count > 500:
            score -= 0.1  # Very long content
        
        # Prefer chunks that start and end cleanly
        content_stripped = content.strip()
        if content_stripped.endswith(('.', '!', '?', ':')):
            score += 0.05
        
        if content_stripped and content_stripped[0].isupper():
            score += 0.05
        
        # Bonus for well-structured content
        if structure_type in ['section', 'paragraph'] and sentence_count >= 2:
            score += 0.05
        
        return max(0.0, min(1.0, score))
    
    def _optimize_chunk_overlaps(self, chunks: List[Dict[str, Any]], full_text: str) -> List[Dict[str, Any]]:
        """Optimize overlaps between chunks for better context continuity"""
        
        if len(chunks) <= 1:
            return chunks
        
        optimized_chunks = []
        
        for i, chunk in enumerate(chunks):
            optimized_chunk = chunk.copy()
            
            # Calculate optimal overlap with previous chunk
            if i > 0:
                prev_chunk = chunks[i - 1]
                overlap_size = self._calculate_optimal_overlap(prev_chunk, chunk, full_text)
                
                if overlap_size > 0:
                    # Extend current chunk backward
                    new_start = max(0, chunk['start_pos'] - overlap_size)
                    overlap_text = full_text[new_start:chunk['start_pos']]
                    
                    optimized_chunk['content'] = overlap_text + chunk['content']
                    optimized_chunk['start_pos'] = new_start
                    optimized_chunk['overlap_with_previous'] = len(overlap_text)
                    optimized_chunk['char_count'] = len(optimized_chunk['content'])
                    optimized_chunk['word_count'] = len(optimized_chunk['content'].split())
            
            # Calculate overlap with next chunk
            if i < len(chunks) - 1:
                next_chunk = chunks[i + 1]
                overlap_size = self._calculate_optimal_overlap(chunk, next_chunk, full_text)
                optimized_chunk['overlap_with_next'] = overlap_size
            
            optimized_chunks.append(optimized_chunk)
        
        return optimized_chunks
    
    def _calculate_optimal_overlap(self, chunk1: Dict[str, Any], chunk2: Dict[str, Any], 
                                 full_text: str) -> int:
        """Calculate optimal overlap size between two chunks"""
        
        # Base overlap size
        base_overlap = int(self.base_chunk_size * self.overlap_ratio)
        
        # Find natural break point for overlap
        gap_start = chunk1['end_pos']
        gap_end = chunk2['start_pos']
        gap_text = full_text[gap_start:gap_end]
        
        if not gap_text.strip():
            return 0  # No gap, no overlap needed
        
        # Look for sentence boundaries in the gap
        sentences = re.split(self.sentence_endings, gap_text)
        
        if len(sentences) > 1:
            # Use one complete sentence as overlap
            first_sentence = sentences[0] + '.'
            return min(len(first_sentence), base_overlap)
        
        # Fall back to base overlap
        return min(len(gap_text), base_overlap)
    
    def _enrich_chunk_metadata(self, chunks: List[Dict[str, Any]], structure: DocumentStructure,
                             document_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Enrich chunks with additional metadata for better attribution"""
        
        enriched_chunks = []
        
        for chunk in chunks:
            enriched_chunk = chunk.copy()
            
            # Add page number information
            page_number = self._find_page_number(chunk['start_pos'], structure.page_breaks)
            if page_number:
                enriched_chunk['page_number'] = page_number
            
            # Add parent section information
            parent_section = self._find_parent_section(chunk['start_pos'], structure.sections)
            if parent_section:
                enriched_chunk['parent_section'] = parent_section['title']
                enriched_chunk['section_level'] = parent_section['level']
            
            # Add structural context
            enriched_chunk['has_headers'] = self._chunk_contains_headers(chunk['content'])
            enriched_chunk['has_tables'] = self._chunk_contains_tables(chunk['content'])
            enriched_chunk['has_lists'] = self._chunk_contains_lists(chunk['content'])
            
            # Update content hash with enriched metadata
            metadata_str = str(sorted(enriched_chunk.items()))
            enriched_chunk['content_hash'] = hashlib.sha256(
                (chunk['content'] + metadata_str).encode()
            ).hexdigest()
            
            enriched_chunks.append(enriched_chunk)
        
        return enriched_chunks
    
    def _find_page_number(self, position: int, page_breaks: List[int]) -> Optional[int]:
        """Find page number for a given position"""
        if not page_breaks:
            return None
        
        page_number = 1
        for break_pos in page_breaks:
            if position >= break_pos:
                page_number += 1
            else:
                break
        
        return page_number
    
    def _find_parent_section(self, position: int, sections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Find the parent section for a given position"""
        for section in sections:
            if section['start_pos'] <= position < section['end_pos']:
                return section
        return None
    
    def _chunk_contains_headers(self, content: str) -> bool:
        """Check if chunk contains header-like content"""
        lines = content.split('\n')
        for line in lines:
            if self._is_header(line):
                return True
        return False
    
    def _chunk_contains_tables(self, content: str) -> bool:
        """Check if chunk contains table-like content"""
        lines = content.split('\n')
        table_line_count = sum(1 for line in lines if self._is_table_row(line))
        return table_line_count >= 2
    
    def _chunk_contains_lists(self, content: str) -> bool:
        """Check if chunk contains list-like content"""
        list_patterns = [
            r'^\s*[-*+]\s+',  # Bullet lists
            r'^\s*\d+\.\s+',  # Numbered lists
            r'^\s*[a-zA-Z]\.\s+',  # Letter lists
            r'^\s*[ivx]+\.\s+',  # Roman numeral lists
        ]
        
        lines = content.split('\n')
        list_line_count = 0
        
        for line in lines:
            for pattern in list_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    list_line_count += 1
                    break
        
        return list_line_count >= 2

class DocumentProcessor:
    """Service for processing various document formats"""
    
    def __init__(self):
        self.max_file_size = settings.MAX_FILE_SIZE
        self.allowed_extensions = settings.ALLOWED_EXTENSIONS.split(',')
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        self.smart_chunker = SmartChunker(self.chunk_size, self.chunk_overlap / self.chunk_size)
    
    async def download_from_url(self, url: str) -> Tuple[bytes, str]:
        """
        Download document from URL
        
        Args:
            url: Document URL
            
        Returns:
            Tuple of (file_content, filename)
        """
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Extract filename from URL or Content-Disposition header
            filename = self._extract_filename_from_url(url, response.headers)
            
            # Check file size
            content_length = len(response.content)
            if content_length > self.max_file_size:
                raise ValueError(f"File size ({content_length}) exceeds maximum allowed size ({self.max_file_size})")
            
            logger.info(f"Downloaded file: {filename}, size: {content_length} bytes")
            return response.content, filename
            
        except requests.RequestException as e:
            logger.error(f"Failed to download file from {url}: {str(e)}")
            raise ValueError(f"Failed to download file: {str(e)}")
    
    def _extract_filename_from_url(self, url: str, headers: Dict[str, str]) -> str:
        """Extract filename from URL or headers"""
        # Try Content-Disposition header first
        content_disposition = headers.get('content-disposition', '')
        if 'filename=' in content_disposition:
            filename = content_disposition.split('filename=')[1].strip('"')
            return filename
        
        # Fall back to URL path
        parsed_url = urlparse(url)
        path = Path(parsed_url.path)
        if path.suffix:
            return path.name
        
        # Default filename
        return "document.pdf"
    
    def extract_text_from_pdf(self, file_content: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from PDF file with enhanced metadata
        
        Args:
            file_content: PDF file content as bytes
            
        Returns:
            Tuple of (extracted_text, enhanced_metadata)
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file.flush()
                
                # Extract text using PyPDF2
                text_content = ""
                page_metadata = []
                
                with open(temp_file.name, 'rb') as pdf_file:
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    
                    # Extract document-level metadata
                    doc_info = pdf_reader.metadata if pdf_reader.metadata else {}
                    
                    metadata = {
                        "pages": len(pdf_reader.pages),
                        "extraction_method": "PyPDF2",
                        "document_type": "pdf",
                        "file_size": len(file_content),
                        "title": doc_info.get('/Title', ''),
                        "author": doc_info.get('/Author', ''),
                        "subject": doc_info.get('/Subject', ''),
                        "creator": doc_info.get('/Creator', ''),
                        "producer": doc_info.get('/Producer', ''),
                        "creation_date": str(doc_info.get('/CreationDate', '')),
                        "modification_date": str(doc_info.get('/ModDate', '')),
                        "page_metadata": []
                    }
                    
                    # Extract text and page-level metadata
                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text()
                        
                        # Analyze page content
                        page_info = self._analyze_pdf_page_content(page_text, page_num + 1)
                        page_metadata.append(page_info)
                        
                        if page_text.strip():
                            text_content += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                    
                    metadata["page_metadata"] = page_metadata
                    
                    # Extract document structure information
                    structure_info = self._extract_pdf_structure_metadata(text_content)
                    metadata.update(structure_info)
                
                # Clean up temporary file
                os.unlink(temp_file.name)
                
                if not text_content.strip():
                    raise ValueError("No text content could be extracted from PDF")
                
                logger.info(f"Extracted {len(text_content)} characters from {metadata['pages']} pages with enhanced metadata")
                return text_content.strip(), metadata
                
        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {str(e)}")
            raise ValueError(f"Failed to process PDF: {str(e)}")
    
    def _analyze_pdf_page_content(self, page_text: str, page_num: int) -> Dict[str, Any]:
        """Analyze individual PDF page content for metadata"""
        if not page_text.strip():
            return {
                "page_number": page_num,
                "char_count": 0,
                "word_count": 0,
                "line_count": 0,
                "has_headers": False,
                "has_tables": False,
                "has_lists": False,
                "header_count": 0,
                "paragraph_count": 0
            }
        
        lines = page_text.split('\n')
        words = page_text.split()
        
        # Count different content types
        header_count = 0
        paragraph_count = 0
        table_lines = 0
        list_items = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check each type independently (not mutually exclusive)
            if self.smart_chunker._is_header(line):
                header_count += 1
            
            if self.smart_chunker._is_table_row(line):
                table_lines += 1
            
            if re.match(r'^\s*[-*+•]\s+|^\s*\d+\.\s+|^\s*[a-zA-Z]\.\s+', line):
                list_items += 1
            
            # Only count as paragraph if it's not a header, table, or list
            if (not self.smart_chunker._is_header(line) and 
                not self.smart_chunker._is_table_row(line) and 
                not re.match(r'^\s*[-*+•]\s+|^\s*\d+\.\s+|^\s*[a-zA-Z]\.\s+', line) and
                len(line) > 20):
                paragraph_count += 1
        
        return {
            "page_number": page_num,
            "char_count": len(page_text),
            "word_count": len(words),
            "line_count": len([l for l in lines if l.strip()]),
            "has_headers": header_count > 0,
            "has_tables": table_lines >= 2,
            "has_lists": list_items >= 2,
            "header_count": header_count,
            "paragraph_count": paragraph_count,
            "table_line_count": table_lines,
            "list_item_count": list_items
        }
    
    def _extract_pdf_structure_metadata(self, text: str) -> Dict[str, Any]:
        """Extract document structure metadata from PDF text"""
        structure = self.smart_chunker.analyze_document_structure(text, DocumentType.PDF)
        
        return {
            "total_headers": len(structure.headers),
            "total_sections": len(structure.sections),
            "total_paragraphs": len(structure.paragraphs),
            "total_tables": len(structure.tables),
            "page_breaks": len(structure.page_breaks),
            "header_hierarchy": self._analyze_header_hierarchy(structure.headers),
            "section_lengths": [s['length'] for s in structure.sections],
            "avg_section_length": sum(s['length'] for s in structure.sections) / len(structure.sections) if structure.sections else 0
        }
    
    def extract_text_from_docx(self, file_content: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from DOCX file with enhanced metadata
        
        Args:
            file_content: DOCX file content as bytes
            
        Returns:
            Tuple of (extracted_text, enhanced_metadata)
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file.flush()
                
                # Extract text using python-docx
                doc = DocxDocument(temp_file.name)
                
                text_content = ""
                paragraph_metadata = []
                table_metadata = []
                
                # Extract core properties
                core_props = doc.core_properties
                
                metadata = {
                    "extraction_method": "python-docx",
                    "document_type": "docx",
                    "file_size": len(file_content),
                    "title": core_props.title or "",
                    "author": core_props.author or "",
                    "subject": core_props.subject or "",
                    "keywords": core_props.keywords or "",
                    "category": core_props.category or "",
                    "comments": core_props.comments or "",
                    "created": str(core_props.created) if core_props.created else "",
                    "modified": str(core_props.modified) if core_props.modified else "",
                    "last_modified_by": core_props.last_modified_by or "",
                    "revision": core_props.revision,
                    "paragraphs": 0,
                    "tables": 0,
                    "paragraph_metadata": [],
                    "table_metadata": []
                }
                
                # Extract paragraphs with metadata
                for i, paragraph in enumerate(doc.paragraphs):
                    if paragraph.text.strip():
                        para_info = self._analyze_docx_paragraph(paragraph, i)
                        paragraph_metadata.append(para_info)
                        text_content += paragraph.text + "\n\n"
                
                metadata["paragraphs"] = len(paragraph_metadata)
                metadata["paragraph_metadata"] = paragraph_metadata
                
                # Extract tables with metadata
                for i, table in enumerate(doc.tables):
                    table_info = self._analyze_docx_table(table, i)
                    table_metadata.append(table_info)
                    
                    # Add table content to text
                    table_text = self._extract_table_text(table)
                    if table_text.strip():
                        text_content += f"\n--- Table {i + 1} ---\n{table_text}\n"
                
                metadata["tables"] = len(table_metadata)
                metadata["table_metadata"] = table_metadata
                
                # Extract document structure information
                structure_info = self._extract_docx_structure_metadata(text_content)
                metadata.update(structure_info)
                
                # Clean up temporary file
                os.unlink(temp_file.name)
                
                if not text_content.strip():
                    raise ValueError("No text content could be extracted from DOCX")
                
                logger.info(f"Extracted {len(text_content)} characters from {metadata['paragraphs']} paragraphs and {metadata['tables']} tables")
                return text_content.strip(), metadata
                
        except Exception as e:
            logger.error(f"Failed to extract text from DOCX: {str(e)}")
            raise ValueError(f"Failed to process DOCX: {str(e)}")
    
    def _analyze_docx_paragraph(self, paragraph, index: int) -> Dict[str, Any]:
        """Analyze DOCX paragraph for metadata"""
        text = paragraph.text.strip()
        
        # Analyze paragraph style and formatting
        style_name = paragraph.style.name if paragraph.style else "Normal"
        
        # Check for different content types
        is_header = self.smart_chunker._is_header(text)
        is_list_item = bool(re.match(r'^\s*[-*+•]\s+|^\s*\d+\.\s+|^\s*[a-zA-Z]\.\s+', text))
        
        return {
            "index": index,
            "style": style_name,
            "text_length": len(text),
            "word_count": len(text.split()),
            "is_header": is_header,
            "is_list_item": is_list_item,
            "is_empty": not bool(text),
            "starts_with_number": text and text[0].isdigit(),
            "ends_with_period": text.endswith('.'),
            "has_formatting": self._has_paragraph_formatting(paragraph)
        }
    
    def _has_paragraph_formatting(self, paragraph) -> bool:
        """Check if paragraph has special formatting"""
        try:
            for run in paragraph.runs:
                if run.bold or run.italic or run.underline:
                    return True
            return False
        except:
            return False
    
    def _analyze_docx_table(self, table, index: int) -> Dict[str, Any]:
        """Analyze DOCX table for metadata"""
        rows = len(table.rows)
        cols = len(table.columns) if table.rows else 0
        
        # Extract table content for analysis
        cell_contents = []
        for row in table.rows:
            row_contents = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                row_contents.append(cell_text)
                cell_contents.append(cell_text)
            
        total_content = ' '.join(cell_contents)
        
        return {
            "index": index,
            "rows": rows,
            "columns": cols,
            "total_cells": rows * cols,
            "non_empty_cells": len([c for c in cell_contents if c]),
            "total_characters": len(total_content),
            "total_words": len(total_content.split()),
            "has_header_row": self._table_has_header_row(table),
            "is_numeric_table": self._is_numeric_table(cell_contents)
        }
    
    def _extract_table_text(self, table) -> str:
        """Extract text content from DOCX table"""
        table_text = ""
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                table_text += row_text + "\n"
        return table_text
    
    def _table_has_header_row(self, table) -> bool:
        """Check if table has a header row"""
        if not table.rows:
            return False
        
        first_row = table.rows[0]
        header_indicators = 0
        
        for cell in first_row.cells:
            cell_text = cell.text.strip()
            if cell_text and (cell_text.isupper() or cell_text.endswith(':')):
                header_indicators += 1
        
        return header_indicators >= len(first_row.cells) // 2
    
    def _is_numeric_table(self, cell_contents: List[str]) -> bool:
        """Check if table contains primarily numeric data"""
        numeric_cells = 0
        non_empty_cells = [c for c in cell_contents if c.strip()]
        
        if not non_empty_cells:
            return False
        
        for content in non_empty_cells:
            # Check for numbers, currency, percentages
            if re.search(r'[\d$%,.]', content):
                numeric_cells += 1
        
        return numeric_cells / len(non_empty_cells) > 0.5
    
    def _extract_docx_structure_metadata(self, text: str) -> Dict[str, Any]:
        """Extract document structure metadata from DOCX text"""
        structure = self.smart_chunker.analyze_document_structure(text, DocumentType.DOCX)
        
        return {
            "total_headers": len(structure.headers),
            "total_sections": len(structure.sections),
            "total_paragraphs": len(structure.paragraphs),
            "header_hierarchy": self._analyze_header_hierarchy(structure.headers),
            "section_lengths": [s['length'] for s in structure.sections],
            "avg_section_length": sum(s['length'] for s in structure.sections) / len(structure.sections) if structure.sections else 0,
            "document_structure_score": self._calculate_structure_score(structure)
        }
    
    def extract_text_from_email(self, file_content: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from email file with enhanced metadata
        
        Args:
            file_content: Email file content as bytes
            
        Returns:
            Tuple of (extracted_text, enhanced_metadata)
        """
        try:
            # Parse email
            parser = BytesParser(policy=policy.default)
            email_message = parser.parsebytes(file_content)
            
            # Extract comprehensive metadata
            metadata = {
                "extraction_method": "email.parser",
                "document_type": "email",
                "file_size": len(file_content),
                "subject": email_message.get("Subject", ""),
                "from": email_message.get("From", ""),
                "to": email_message.get("To", ""),
                "cc": email_message.get("Cc", ""),
                "bcc": email_message.get("Bcc", ""),
                "date": email_message.get("Date", ""),
                "message_id": email_message.get("Message-ID", ""),
                "reply_to": email_message.get("Reply-To", ""),
                "return_path": email_message.get("Return-Path", ""),
                "x_mailer": email_message.get("X-Mailer", ""),
                "content_type": email_message.get_content_type(),
                "is_multipart": email_message.is_multipart(),
                "attachments": [],
                "parts": []
            }
            
            # Extract text content and analyze parts
            text_content = ""
            body_parts = []
            
            # Add headers to content
            header_text = f"Subject: {metadata['subject']}\n"
            header_text += f"From: {metadata['from']}\n"
            header_text += f"To: {metadata['to']}\n"
            if metadata['cc']:
                header_text += f"Cc: {metadata['cc']}\n"
            header_text += f"Date: {metadata['date']}\n\n"
            
            text_content += header_text
            
            # Extract body and analyze parts
            if email_message.is_multipart():
                for i, part in enumerate(email_message.walk()):
                    part_info = self._analyze_email_part(part, i)
                    metadata["parts"].append(part_info)
                    
                    if part.get_content_type() == "text/plain":
                        body = part.get_content()
                        if body:
                            body_parts.append({
                                "type": "text/plain",
                                "content": body,
                                "length": len(body)
                            })
                            text_content += body + "\n\n"
                    elif part.get_content_type() == "text/html":
                        # Extract text from HTML if no plain text available
                        html_content = part.get_content()
                        if html_content and not any(p["type"] == "text/plain" for p in body_parts):
                            # Simple HTML tag removal
                            plain_text = re.sub(r'<[^>]+>', '', html_content)
                            plain_text = re.sub(r'\s+', ' ', plain_text).strip()
                            if plain_text:
                                body_parts.append({
                                    "type": "text/html",
                                    "content": plain_text,
                                    "length": len(plain_text)
                                })
                                text_content += plain_text + "\n\n"
                    elif part.get_filename():
                        # Track attachments
                        metadata["attachments"].append({
                            "filename": part.get_filename(),
                            "content_type": part.get_content_type(),
                            "size": len(part.get_payload(decode=True) or b"")
                        })
            else:
                body = email_message.get_content()
                if body:
                    body_parts.append({
                        "type": email_message.get_content_type(),
                        "content": body,
                        "length": len(body)
                    })
                    text_content += body
            
            # Add body analysis to metadata
            metadata["body_parts"] = body_parts
            metadata["total_body_length"] = sum(p["length"] for p in body_parts)
            metadata["attachment_count"] = len(metadata["attachments"])
            metadata["total_attachment_size"] = sum(a["size"] for a in metadata["attachments"])
            
            # Extract email structure information
            structure_info = self._extract_email_structure_metadata(text_content)
            metadata.update(structure_info)
            
            if not text_content.strip():
                raise ValueError("No text content could be extracted from email")
            
            logger.info(f"Extracted {len(text_content)} characters from email with {len(body_parts)} body parts and {len(metadata['attachments'])} attachments")
            return text_content.strip(), metadata
            
        except Exception as e:
            logger.error(f"Failed to extract text from email: {str(e)}")
            raise ValueError(f"Failed to process email: {str(e)}")
    
    def _analyze_email_part(self, part, index: int) -> Dict[str, Any]:
        """Analyze individual email part for metadata"""
        return {
            "index": index,
            "content_type": part.get_content_type(),
            "filename": part.get_filename(),
            "charset": part.get_content_charset(),
            "content_disposition": part.get("Content-Disposition", ""),
            "content_length": len(part.get_payload(decode=True) or b""),
            "is_attachment": bool(part.get_filename()),
            "is_inline": "inline" in part.get("Content-Disposition", ""),
            "headers": dict(part.items())
        }
    
    def _extract_email_structure_metadata(self, text: str) -> Dict[str, Any]:
        """Extract document structure metadata from email text"""
        structure = self.smart_chunker.analyze_document_structure(text, DocumentType.EMAIL)
        
        # Email-specific analysis
        lines = text.split('\n')
        signature_start = -1
        
        # Look for email signature
        for i, line in enumerate(lines):
            if re.match(r'^\s*--\s*$|^Best regards|^Sincerely|^Thank you', line.strip(), re.IGNORECASE):
                signature_start = i
                break
        
        return {
            "total_headers": len(structure.headers),
            "total_sections": len(structure.sections),
            "total_paragraphs": len(structure.paragraphs),
            "header_hierarchy": self._analyze_header_hierarchy(structure.headers),
            "has_signature": signature_start != -1,
            "signature_start_line": signature_start if signature_start != -1 else None,
            "body_line_count": len([l for l in lines if l.strip()]),
            "quoted_content_lines": len([l for l in lines if l.strip().startswith('>')]),
            "has_quoted_content": any(l.strip().startswith('>') for l in lines),
            "document_structure_score": self._calculate_structure_score(structure)
        }
    
    def process_document(self, file_content: bytes, filename: str) -> Tuple[str, Dict[str, Any]]:
        """
        Process document based on file type
        
        Args:
            file_content: File content as bytes
            filename: Original filename
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        file_extension = Path(filename).suffix.lower().lstrip('.')
        
        if file_extension not in self.allowed_extensions:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file_content)
        elif file_extension == 'docx':
            return self.extract_text_from_docx(file_content)
        elif file_extension == 'eml':
            return self.extract_text_from_email(file_content)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
    
    async def process_document_cached(self, file_content: bytes, filename: str, url: str = None) -> Tuple[str, Dict[str, Any]]:
        """
        Process document with caching support
        
        Args:
            file_content: File content as bytes
            filename: Original filename
            url: Document URL (for cache key)
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        # Generate file hash for caching
        file_hash = cache_service.generate_file_hash(file_content)
        
        # Try to get cached processed document
        if url:
            cached_data = await cache_service.get_processed_document(url, file_hash)
            if cached_data:
                logger.info(f"Using cached processed document: {filename}")
                return cached_data["text_content"], cached_data["metadata"]
        
        # Process document if not cached
        text_content, metadata = self.process_document(file_content, filename)
        
        # Cache the processed document
        if url:
            document_data = {
                "text_content": text_content,
                "metadata": metadata,
                "filename": filename,
                "file_hash": file_hash
            }
            await cache_service.cache_processed_document(url, file_hash, document_data)
        
        return text_content, metadata
    
    def create_text_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split text into chunks for embedding using smart chunking strategy
        
        Args:
            text: Full text content
            metadata: Document metadata
            
        Returns:
            List of text chunks with enhanced metadata
        """
        # Determine document type from metadata
        doc_type = self._determine_document_type(metadata)
        
        # Use smart chunking strategy
        chunks = self.smart_chunker.create_smart_chunks(text, doc_type, metadata)
        
        logger.info(f"Created {len(chunks)} smart text chunks with enhanced metadata")
        return chunks
    
    def _determine_document_type(self, metadata: Dict[str, Any]) -> DocumentType:
        """Determine document type from metadata"""
        extraction_method = metadata.get('extraction_method', '')
        
        if 'PyPDF2' in extraction_method:
            return DocumentType.PDF
        elif 'python-docx' in extraction_method:
            return DocumentType.DOCX
        elif 'email.parser' in extraction_method:
            return DocumentType.EMAIL
        else:
            # Default to PDF if unknown
            return DocumentType.PDF
    
    def create_text_chunks_legacy(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Legacy simple chunking method (kept for backward compatibility)
        
        Args:
            text: Full text content
            metadata: Document metadata
            
        Returns:
            List of text chunks with metadata
        """
        chunks = []
        text_length = len(text)
        
        # Simple chunking strategy
        start = 0
        chunk_index = 0
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            
            # Try to break at sentence boundary
            if end < text_length:
                # Look for sentence endings
                for i in range(end, max(start + self.chunk_size - 200, start), -1):
                    if text[i] in '.!?':
                        end = i + 1
                        break
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = {
                    "chunk_index": chunk_index,
                    "content": chunk_text,
                    "content_hash": hashlib.sha256(chunk_text.encode()).hexdigest(),
                    "word_count": len(chunk_text.split()),
                    "char_count": len(chunk_text),
                    "start_pos": start,
                    "end_pos": end,
                    "metadata": metadata.copy()
                }
                chunks.append(chunk)
                chunk_index += 1
            
            # Move start position with overlap
            start = max(end - self.chunk_overlap, start + 1)
        
        logger.info(f"Created {len(chunks)} text chunks (legacy method)")
        return chunks

    def _analyze_header_hierarchy(self, headers: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze header hierarchy in the document"""
        if not headers:
            return {"levels": [], "max_level": 0, "total_headers": 0}
        
        levels = {}
        for header in headers:
            level = header.get('level', 1)
            if level not in levels:
                levels[level] = 0
            levels[level] += 1
        
        return {
            "levels": sorted(levels.keys()),
            "level_counts": levels,
            "max_level": max(levels.keys()),
            "total_headers": len(headers),
            "hierarchy_depth": len(levels)
        }
    
    def _calculate_structure_score(self, structure: DocumentStructure) -> float:
        """Calculate a score indicating how well-structured the document is"""
        score = 0.0
        
        # Points for having headers
        if structure.headers:
            score += 0.3
            # Bonus for hierarchical headers
            levels = set(h.get('level', 1) for h in structure.headers)
            if len(levels) > 1:
                score += 0.1
        
        # Points for having sections
        if structure.sections:
            score += 0.2
            # Bonus for balanced sections
            if structure.sections:
                lengths = [s['length'] for s in structure.sections]
                avg_length = sum(lengths) / len(lengths)
                variance = sum((l - avg_length) ** 2 for l in lengths) / len(lengths)
                if variance < avg_length:  # Low variance indicates balanced sections
                    score += 0.1
        
        # Points for having paragraphs
        if structure.paragraphs:
            score += 0.2
        
        # Points for having tables (indicates structured data)
        if structure.tables:
            score += 0.1
        
        # Points for having page breaks (indicates proper document formatting)
        if structure.page_breaks:
            score += 0.1
        
        return min(1.0, score)
    
    async def process_documents_parallel(
        self,
        document_urls: List[str],
        max_concurrent: int = 3
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Process multiple documents in parallel
        
        Args:
            document_urls: List of document URLs to process
            max_concurrent: Maximum number of concurrent document processing operations
            
        Returns:
            Tuple of (processed_documents, processing_metadata)
        """
        start_time = asyncio.get_event_loop().time()
        
        logger.info(f"Starting parallel processing of {len(document_urls)} documents")
        
        # Define document processing function
        async def process_single_document(url: str) -> Dict[str, Any]:
            try:
                # Download document
                file_content, filename = await self.download_from_url(url)
                
                # Extract text and metadata
                text_content, metadata = self.process_document(file_content, filename)
                
                # Create chunks
                chunks = self.create_text_chunks(text_content, metadata)
                
                return {
                    "url": url,
                    "filename": filename,
                    "text_content": text_content,
                    "metadata": metadata,
                    "chunks": chunks,
                    "success": True
                }
                
            except Exception as e:
                logger.error(f"Failed to process document {url}: {str(e)}")
                return {
                    "url": url,
                    "filename": None,
                    "text_content": None,
                    "metadata": None,
                    "chunks": [],
                    "success": False,
                    "error": str(e)
                }
        
        # Process documents in parallel
        results, processing_stats = await parallel_processor.process_batch_async(
            document_urls,
            process_single_document,
            mode=ProcessingMode.ASYNC_CONCURRENT,
            batch_size=max_concurrent
        )
        
        # Extract results
        processed_documents = []
        for result in results:
            if result.success:
                processed_documents.append(result.result)
            else:
                # Add error document
                processed_documents.append({
                    "url": document_urls[results.index(result)],
                    "success": False,
                    "error": result.error
                })
        
        total_processing_time = asyncio.get_event_loop().time() - start_time
        
        # Calculate statistics
        successful_docs = [doc for doc in processed_documents if doc.get("success", False)]
        failed_docs = [doc for doc in processed_documents if not doc.get("success", False)]
        
        total_chunks = sum(len(doc.get("chunks", [])) for doc in successful_docs)
        total_text_length = sum(len(doc.get("text_content", "")) for doc in successful_docs)
        
        processing_metadata = {
            "total_processing_time": total_processing_time,
            "documents_processed": len(document_urls),
            "successful_documents": len(successful_docs),
            "failed_documents": len(failed_docs),
            "total_chunks_created": total_chunks,
            "total_text_length": total_text_length,
            "average_chunks_per_document": total_chunks / len(successful_docs) if successful_docs else 0,
            "parallel_efficiency": len(document_urls) / total_processing_time if total_processing_time > 0 else 0,
            "batch_processing_stats": {
                "total_tasks": processing_stats.total_tasks,
                "successful_tasks": processing_stats.successful_tasks,
                "failed_tasks": processing_stats.failed_tasks,
                "average_task_time": processing_stats.average_task_time,
                "throughput_per_second": processing_stats.throughput_per_second
            }
        }
        
        logger.info(f"Parallel document processing completed: {len(successful_docs)}/{len(document_urls)} successful, "
                   f"{total_chunks} total chunks, {total_processing_time:.2f}s")
        
        return processed_documents, processing_metadata
    
    async def create_chunks_parallel(
        self,
        documents_data: List[Tuple[str, Dict[str, Any]]],
        max_concurrent: int = 5
    ) -> Tuple[List[List[Dict[str, Any]]], Dict[str, Any]]:
        """
        Create text chunks for multiple documents in parallel
        
        Args:
            documents_data: List of (text_content, metadata) tuples
            max_concurrent: Maximum number of concurrent chunking operations
            
        Returns:
            Tuple of (chunks_lists, processing_metadata)
        """
        start_time = asyncio.get_event_loop().time()
        
        logger.info(f"Starting parallel chunking of {len(documents_data)} documents")
        
        # Define chunking function
        def create_chunks_for_document(doc_data: Tuple[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
            text_content, metadata = doc_data
            return self.create_text_chunks(text_content, metadata)
        
        # Process chunks in parallel
        results, processing_stats = await parallel_processor.process_batch_async(
            documents_data,
            create_chunks_for_document,
            mode=ProcessingMode.THREAD_POOL,  # CPU-bound operation
            batch_size=max_concurrent
        )
        
        # Extract results
        chunks_lists = []
        for result in results:
            if result.success:
                chunks_lists.append(result.result)
            else:
                logger.error(f"Failed to create chunks: {result.error}")
                chunks_lists.append([])  # Empty chunks list for failed documents
        
        total_processing_time = asyncio.get_event_loop().time() - start_time
        
        # Calculate statistics
        total_chunks = sum(len(chunks) for chunks in chunks_lists)
        successful_documents = sum(1 for chunks in chunks_lists if len(chunks) > 0)
        
        processing_metadata = {
            "total_processing_time": total_processing_time,
            "documents_processed": len(documents_data),
            "successful_documents": successful_documents,
            "total_chunks_created": total_chunks,
            "average_chunks_per_document": total_chunks / successful_documents if successful_documents > 0 else 0,
            "parallel_efficiency": len(documents_data) / total_processing_time if total_processing_time > 0 else 0,
            "batch_processing_stats": {
                "total_tasks": processing_stats.total_tasks,
                "successful_tasks": processing_stats.successful_tasks,
                "failed_tasks": processing_stats.failed_tasks,
                "average_task_time": processing_stats.average_task_time,
                "throughput_per_second": processing_stats.throughput_per_second
            }
        }
        
        logger.info(f"Parallel chunking completed: {total_chunks} chunks created for {successful_documents} documents")
        
        return chunks_lists, processing_metadata

# Global instance
document_processor = DocumentProcessor()
