"""
Unit tests for smart chunking strategy implementation
"""

import pytest
from unittest.mock import Mock, patch
from app.services.document_processor import (
    DocumentProcessor, SmartChunker, DocumentType, DocumentStructure
)


class TestSmartChunker:
    """Test cases for SmartChunker class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.chunker = SmartChunker(chunk_size=500, overlap_ratio=0.1)
    
    def test_header_detection(self):
        """Test header detection patterns"""
        test_cases = [
            ("# Main Header", True),
            ("## Sub Header", True),
            ("INTRODUCTION", True),
            ("1. First Section", True),
            ("A. Letter Section", True),
            ("I. Roman Section", True),
            ("This is regular text.", False),
            ("", False),
        ]
        
        for text, expected in test_cases:
            assert self.chunker._is_header(text) == expected, f"Failed for: {text}"
    
    def test_header_level_detection(self):
        """Test header level detection"""
        test_cases = [
            ("# Main Header", 1),
            ("## Sub Header", 2),
            ("### Sub Sub Header", 3),
            ("MAIN TITLE", 1),
            ("1. First Section", 2),
            ("A. Letter Section", 3),
            ("I. Roman Section", 1),
        ]
        
        for text, expected_level in test_cases:
            assert self.chunker._get_header_level(text) == expected_level
    
    def test_table_row_detection(self):
        """Test table row detection"""
        test_cases = [
            ("Name | Age | City", True),
            ("John\tDoe\t25\tNew York", True),
            ("Item    Price    Quantity", True),
            ("Regular paragraph text", False),
            ("", False),
        ]
        
        for text, expected in test_cases:
            assert self.chunker._is_table_row(text) == expected
    
    def test_document_structure_analysis_pdf(self):
        """Test document structure analysis for PDF"""
        pdf_text = """
--- Page 1 ---
# MAIN TITLE

This is the introduction paragraph.

## Section 1

Content of section 1 with multiple sentences. This is more content.

--- Page 2 ---
## Section 2

Content of section 2.

Name | Age | City
John | 25  | NYC
Jane | 30  | LA
"""
        
        structure = self.chunker.analyze_document_structure(pdf_text, DocumentType.PDF)
        
        # Check headers
        assert len(structure.headers) >= 3
        assert any("MAIN TITLE" in h['text'] for h in structure.headers)
        assert any("Section 1" in h['text'] for h in structure.headers)
        
        # Check page breaks
        assert len(structure.page_breaks) >= 1
        
        # Check tables
        assert len(structure.tables) >= 2  # Header row and data rows
        
        # Check sections
        assert len(structure.sections) >= 3
    
    def test_document_structure_analysis_docx(self):
        """Test document structure analysis for DOCX"""
        docx_text = """
EXECUTIVE SUMMARY

This document provides an overview of the policy changes.

POLICY DETAILS

Section A: Coverage Information
This section covers the basic coverage details.

Section B: Premium Information
This section covers premium calculations.
"""
        
        structure = self.chunker.analyze_document_structure(docx_text, DocumentType.DOCX)
        
        # Check headers
        assert len(structure.headers) >= 2
        assert any("EXECUTIVE SUMMARY" in h['text'] for h in structure.headers)
        
        # Check paragraphs
        assert len(structure.paragraphs) >= 3
    
    def test_document_structure_analysis_email(self):
        """Test document structure analysis for email"""
        email_text = """
Subject: Policy Update Notification
From: admin@company.com
To: user@company.com
Date: 2024-01-15

Dear Customer,

We are writing to inform you about important policy updates.

POLICY CHANGES

1. Coverage Limits
The new coverage limits are as follows.

2. Premium Adjustments
Premium adjustments will take effect next month.

Best regards,
Customer Service Team
"""
        
        structure = self.chunker.analyze_document_structure(email_text, DocumentType.EMAIL)
        
        # Check headers
        assert len(structure.headers) >= 1
        assert any("POLICY CHANGES" in h['text'] for h in structure.headers)
        
        # Check paragraphs
        assert len(structure.paragraphs) >= 4
    
    def test_optimal_chunk_size_calculation(self):
        """Test optimal chunk size calculation"""
        # Create mock structure with varying paragraph lengths
        structure = DocumentStructure(
            headers=[],
            paragraphs=[
                {'word_count': 50},
                {'word_count': 150},
                {'word_count': 80}
            ],
            tables=[],
            sections=[],
            page_breaks=[]
        )
        
        # Test with different document types
        pdf_size = self.chunker._calculate_optimal_chunk_size("test", DocumentType.PDF, structure)
        email_size = self.chunker._calculate_optimal_chunk_size("test", DocumentType.EMAIL, structure)
        docx_size = self.chunker._calculate_optimal_chunk_size("test", DocumentType.DOCX, structure)
        
        # PDF should have larger chunks
        assert pdf_size >= self.chunker.base_chunk_size
        
        # Email should have smaller chunks
        assert email_size <= self.chunker.base_chunk_size
        
        # All should be within bounds
        assert self.chunker.min_chunk_size <= pdf_size <= self.chunker.max_chunk_size
        assert self.chunker.min_chunk_size <= email_size <= self.chunker.max_chunk_size
        assert self.chunker.min_chunk_size <= docx_size <= self.chunker.max_chunk_size
    
    def test_section_based_chunking(self):
        """Test section-based chunking"""
        text = """# Section 1
This is the content of section 1. It has multiple sentences and should be chunked appropriately.

# Section 2
This is section 2 content. It's also substantial enough to test the chunking logic.

# Section 3
Short section."""
        
        structure = self.chunker.analyze_document_structure(text, DocumentType.PDF)
        chunks = self.chunker._create_section_based_chunks(text, structure, 200, {})
        
        assert len(chunks) >= 3  # At least one chunk per section
        
        # Check that chunks have proper metadata
        for chunk in chunks:
            assert 'chunk_index' in chunk
            assert 'content' in chunk
            assert 'structure_type' in chunk
            assert chunk['structure_type'] == 'section'
            assert 'section_title' in chunk
    
    def test_paragraph_based_chunking(self):
        """Test paragraph-based chunking when sections are not available"""
        text = """This is the first paragraph. It contains some content that should be chunked.

This is the second paragraph. It also has content that needs to be processed.

This is the third paragraph. It's part of the same document but should be handled appropriately."""
        
        structure = self.chunker.analyze_document_structure(text, DocumentType.DOCX)
        # Clear sections to force paragraph-based chunking
        structure.sections = []
        
        chunks = self.chunker._create_paragraph_based_chunks(text, structure, 150, {})
        
        assert len(chunks) >= 1
        
        # Check chunk properties
        for chunk in chunks:
            assert 'chunk_index' in chunk
            assert 'content' in chunk
            assert 'structure_type' in chunk
            assert chunk['structure_type'] == 'paragraph'
    
    def test_intelligent_text_splitting(self):
        """Test intelligent text splitting at natural boundaries"""
        text = """This is a long text that needs to be split intelligently. It contains multiple sentences. Each sentence should be considered when splitting. The algorithm should find natural break points. This ensures better context preservation."""
        
        chunks = self.chunker._split_text_intelligently(
            text, 100, 0, 0, 'paragraph', None, {}
        )
        
        assert len(chunks) >= 2  # Should split into multiple chunks
        
        # Check that splits happen at sentence boundaries when possible
        for chunk in chunks[:-1]:  # All but last chunk
            content = chunk['content'].strip()
            assert content.endswith(('.', '!', '?')) or len(content) >= 90  # Either ends with sentence or is near max size
    
    def test_chunk_confidence_calculation(self):
        """Test chunk confidence score calculation"""
        test_cases = [
            ("This is a complete sentence.", "section", 0.9),  # High confidence for section
            ("Fragment without ending properly", "fragment", 0.2),  # Low confidence for fragment (adjusted)
            ("This is a paragraph with multiple sentences. It has good structure.", "paragraph", 0.8),
        ]
        
        for content, structure_type, min_expected in test_cases:
            confidence = self.chunker._calculate_chunk_confidence(content, structure_type)
            assert confidence >= min_expected - 0.1  # Allow some tolerance
            assert 0.0 <= confidence <= 1.0
    
    def test_overlap_optimization(self):
        """Test chunk overlap optimization"""
        # Create test chunks
        chunks = [
            {
                'chunk_index': 0,
                'content': 'First chunk content.',
                'start_pos': 0,
                'end_pos': 20,
                'overlap_with_previous': 0,
                'overlap_with_next': 0
            },
            {
                'chunk_index': 1,
                'content': 'Second chunk content.',
                'start_pos': 25,
                'end_pos': 47,
                'overlap_with_previous': 0,
                'overlap_with_next': 0
            }
        ]
        
        full_text = "First chunk content. Gap text here. Second chunk content."
        
        optimized = self.chunker._optimize_chunk_overlaps(chunks, full_text)
        
        assert len(optimized) == len(chunks)
        
        # Check that overlaps were calculated
        if len(optimized) > 1:
            assert optimized[1]['overlap_with_previous'] >= 0
    
    def test_metadata_enrichment(self):
        """Test chunk metadata enrichment"""
        # Create test chunk
        chunk = {
            'chunk_index': 0,
            'content': '# Header\nThis is content with a header.',
            'start_pos': 0,
            'end_pos': 35
        }
        
        # Create test structure
        structure = DocumentStructure(
            headers=[{'text': 'Header', 'start_pos': 0, 'end_pos': 8, 'level': 1}],
            paragraphs=[],
            tables=[],
            sections=[{'title': 'Header', 'start_pos': 0, 'end_pos': 35, 'level': 1}],
            page_breaks=[50]
        )
        
        enriched = self.chunker._enrich_chunk_metadata([chunk], structure, {})
        
        assert len(enriched) == 1
        enriched_chunk = enriched[0]
        
        # Check enriched metadata
        assert 'has_headers' in enriched_chunk
        assert enriched_chunk['has_headers'] is True
        assert 'parent_section' in enriched_chunk
        assert enriched_chunk['parent_section'] == 'Header'


class TestDocumentProcessor:
    """Test cases for DocumentProcessor class"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
    
    def test_document_type_determination(self):
        """Test document type determination from metadata"""
        test_cases = [
            ({'extraction_method': 'PyPDF2'}, DocumentType.PDF),
            ({'extraction_method': 'python-docx'}, DocumentType.DOCX),
            ({'extraction_method': 'email.parser'}, DocumentType.EMAIL),
            ({'extraction_method': 'unknown'}, DocumentType.PDF),  # Default
            ({}, DocumentType.PDF),  # Default
        ]
        
        for metadata, expected_type in test_cases:
            result = self.processor._determine_document_type(metadata)
            assert result == expected_type
    
    @patch('app.services.document_processor.logger')
    def test_create_text_chunks_smart(self, mock_logger):
        """Test smart text chunking"""
        text = """# Main Title

This is the introduction section with some content.

## Section 1

Content for section 1 with multiple sentences. This should be chunked intelligently.

## Section 2

Content for section 2."""
        
        metadata = {'extraction_method': 'PyPDF2', 'pages': 1}
        
        chunks = self.processor.create_text_chunks(text, metadata)
        
        # Verify chunks were created
        assert len(chunks) > 0
        
        # Verify chunk structure
        for chunk in chunks:
            assert 'chunk_index' in chunk
            assert 'content' in chunk
            assert 'content_hash' in chunk
            assert 'word_count' in chunk
            assert 'char_count' in chunk
            assert 'start_pos' in chunk
            assert 'end_pos' in chunk
            assert 'structure_type' in chunk
            assert 'confidence_score' in chunk
        
        # Verify logging
        mock_logger.info.assert_called()
        assert "smart text chunks" in str(mock_logger.info.call_args)
    
    def test_create_text_chunks_legacy(self):
        """Test legacy chunking method"""
        text = "This is a simple text for testing legacy chunking. " * 50
        metadata = {'extraction_method': 'test'}
        
        chunks = self.processor.create_text_chunks_legacy(text, metadata)
        
        assert len(chunks) > 0
        
        # Verify basic chunk structure
        for chunk in chunks:
            assert 'chunk_index' in chunk
            assert 'content' in chunk
            assert 'content_hash' in chunk
            assert 'word_count' in chunk
            assert 'char_count' in chunk
            assert 'start_pos' in chunk
            assert 'end_pos' in chunk
            assert 'metadata' in chunk


class TestIntegration:
    """Integration tests for smart chunking with different document types"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
    
    def test_pdf_document_chunking(self):
        """Test chunking of PDF-like content"""
        pdf_content = """--- Page 1 ---
INSURANCE POLICY DOCUMENT

SECTION I: COVERAGE DETAILS

This section outlines the coverage provided under this policy. The coverage includes property damage, liability, and personal injury protection.

Coverage A: Property Damage
Maximum coverage limit: $500,000
Deductible: $1,000

Coverage B: Liability Protection
Maximum coverage limit: $1,000,000
No deductible applies

--- Page 2 ---
SECTION II: EXCLUSIONS

The following items are excluded from coverage:
1. Intentional damage
2. War and terrorism
3. Nuclear hazards
4. Wear and tear

SECTION III: CLAIMS PROCESS

To file a claim, contact our claims department at 1-800-CLAIMS.
"""
        
        metadata = {'extraction_method': 'PyPDF2', 'pages': 2}
        chunks = self.processor.create_text_chunks(pdf_content, metadata)
        
        assert len(chunks) > 0
        
        # Verify page information is captured
        page_chunks = [c for c in chunks if c.get('page_number')]
        assert len(page_chunks) > 0
        
        # Verify section information is captured
        section_chunks = [c for c in chunks if c.get('parent_section')]
        assert len(section_chunks) > 0
    
    def test_docx_document_chunking(self):
        """Test chunking of DOCX-like content"""
        docx_content = """EMPLOYEE HANDBOOK

INTRODUCTION

Welcome to our company. This handbook contains important information about policies and procedures.

WORK SCHEDULE

Standard work hours are 9 AM to 5 PM, Monday through Friday.

Flexible work arrangements may be available upon request and manager approval.

BENEFITS

Health Insurance
We provide comprehensive health insurance coverage for all full-time employees.

Retirement Plan
We offer a 401(k) plan with company matching up to 4% of salary.

CONDUCT POLICIES

Professional Behavior
All employees are expected to maintain professional conduct at all times.
"""
        
        metadata = {'extraction_method': 'python-docx', 'paragraphs': 8}
        chunks = self.processor.create_text_chunks(docx_content, metadata)
        
        assert len(chunks) > 0
        
        # Verify structure types are identified
        structure_types = {c.get('structure_type') for c in chunks}
        assert len(structure_types) > 0
        
        # Verify confidence scores are calculated
        confidence_scores = [c.get('confidence_score', 0) for c in chunks]
        assert all(0 <= score <= 1 for score in confidence_scores)
    
    def test_email_document_chunking(self):
        """Test chunking of email-like content"""
        email_content = """Subject: Policy Renewal Notice
From: insurance@company.com
To: customer@email.com
Date: 2024-01-15

Dear Valued Customer,

Your insurance policy is due for renewal on February 1, 2024.

RENEWAL DETAILS

Policy Number: POL-123456
Current Premium: $1,200
Renewal Premium: $1,250

COVERAGE SUMMARY

Your policy includes:
- Property coverage: $500,000
- Liability coverage: $1,000,000
- Personal property: $100,000

ACTION REQUIRED

Please review the attached renewal documents and contact us if you have any questions.

To renew your policy, you can:
1. Call us at 1-800-RENEW
2. Visit our website
3. Reply to this email

Thank you for choosing our insurance services.

Best regards,
Customer Service Team
"""
        
        metadata = {'extraction_method': 'email.parser', 'subject': 'Policy Renewal Notice'}
        chunks = self.processor.create_text_chunks(email_content, metadata)
        
        assert len(chunks) > 0
        
        # Verify email-specific processing
        header_chunks = [c for c in chunks if c.get('has_headers')]
        assert len(header_chunks) > 0
        
        # Verify list detection
        list_chunks = [c for c in chunks if c.get('has_lists')]
        assert len(list_chunks) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])