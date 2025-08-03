"""
Unit tests for enhanced metadata extraction functionality
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from app.services.document_processor import DocumentProcessor, DocumentType
import tempfile
import os


class TestEnhancedMetadataExtraction:
    """Test cases for enhanced metadata extraction"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
    
    def test_analyze_pdf_page_content(self):
        """Test PDF page content analysis"""
        page_text = """SECTION I: COVERAGE DETAILS

This section outlines the coverage provided under this policy.

Coverage A: Property Damage
Maximum coverage limit: $500,000

Name | Age | City
John | 25  | NYC
Jane | 30  | LA

1. Intentional damage
2. War and terrorism
"""
        
        result = self.processor._analyze_pdf_page_content(page_text, 1)
        
        assert result['page_number'] == 1
        assert result['char_count'] > 0
        assert result['word_count'] > 0
        assert result['line_count'] > 0
        assert result['has_headers'] is True
        assert result['has_tables'] is True
        assert result['has_lists'] is True
        assert result['header_count'] >= 1
        assert result['table_line_count'] >= 2
        assert result['list_item_count'] >= 2
    
    def test_analyze_pdf_page_content_empty(self):
        """Test PDF page content analysis with empty content"""
        result = self.processor._analyze_pdf_page_content("", 1)
        
        assert result['page_number'] == 1
        assert result['char_count'] == 0
        assert result['word_count'] == 0
        assert result['line_count'] == 0
        assert result['has_headers'] is False
        assert result['has_tables'] is False
        assert result['has_lists'] is False
    
    def test_extract_pdf_structure_metadata(self):
        """Test PDF structure metadata extraction"""
        pdf_text = """--- Page 1 ---
# MAIN TITLE

## Section 1
Content of section 1.

## Section 2
Content of section 2.

--- Page 2 ---
### Subsection 2.1
More content here.
"""
        
        result = self.processor._extract_pdf_structure_metadata(pdf_text)
        
        assert 'total_headers' in result
        assert 'total_sections' in result
        assert 'total_paragraphs' in result
        assert 'header_hierarchy' in result
        assert 'section_lengths' in result
        assert 'avg_section_length' in result
        assert result['total_headers'] >= 3
        assert result['header_hierarchy']['max_level'] >= 1
    
    def test_analyze_header_hierarchy(self):
        """Test header hierarchy analysis"""
        headers = [
            {'level': 1, 'text': 'Main Title'},
            {'level': 2, 'text': 'Section 1'},
            {'level': 2, 'text': 'Section 2'},
            {'level': 3, 'text': 'Subsection 2.1'}
        ]
        
        result = self.processor._analyze_header_hierarchy(headers)
        
        assert result['levels'] == [1, 2, 3]
        assert result['max_level'] == 3
        assert result['total_headers'] == 4
        assert result['hierarchy_depth'] == 3
        assert result['level_counts'][1] == 1
        assert result['level_counts'][2] == 2
        assert result['level_counts'][3] == 1
    
    def test_analyze_header_hierarchy_empty(self):
        """Test header hierarchy analysis with empty headers"""
        result = self.processor._analyze_header_hierarchy([])
        
        assert result['levels'] == []
        assert result['max_level'] == 0
        assert result['total_headers'] == 0
    
    def test_calculate_structure_score(self):
        """Test document structure score calculation"""
        from app.services.document_processor import DocumentStructure
        
        # Well-structured document
        good_structure = DocumentStructure(
            headers=[
                {'level': 1, 'text': 'Title'},
                {'level': 2, 'text': 'Section 1'},
                {'level': 2, 'text': 'Section 2'}
            ],
            paragraphs=[{'text': 'Para 1'}, {'text': 'Para 2'}],
            tables=[{'text': 'Table 1'}],
            sections=[
                {'length': 100},
                {'length': 120},
                {'length': 110}
            ],
            page_breaks=[500]
        )
        
        score = self.processor._calculate_structure_score(good_structure)
        assert 0.5 <= score <= 1.0  # Should be high for well-structured document
        
        # Poorly structured document
        poor_structure = DocumentStructure(
            headers=[],
            paragraphs=[],
            tables=[],
            sections=[],
            page_breaks=[]
        )
        
        poor_score = self.processor._calculate_structure_score(poor_structure)
        assert poor_score < score  # Should be lower than well-structured
    
    @patch('app.services.document_processor.DocxDocument')
    def test_analyze_docx_paragraph(self, mock_docx):
        """Test DOCX paragraph analysis"""
        # Mock paragraph
        mock_paragraph = Mock()
        mock_paragraph.text = "This is a test paragraph with some content."
        mock_paragraph.style.name = "Normal"
        
        # Mock runs for formatting check
        mock_run = Mock()
        mock_run.bold = False
        mock_run.italic = False
        mock_run.underline = False
        mock_paragraph.runs = [mock_run]
        
        result = self.processor._analyze_docx_paragraph(mock_paragraph, 0)
        
        assert result['index'] == 0
        assert result['style'] == "Normal"
        assert result['text_length'] > 0
        assert result['word_count'] > 0
        assert result['is_header'] is False
        assert result['is_list_item'] is False
        assert result['is_empty'] is False
        assert result['has_formatting'] is False
    
    def test_analyze_docx_paragraph_header(self):
        """Test DOCX paragraph analysis for headers"""
        mock_paragraph = Mock()
        mock_paragraph.text = "MAIN SECTION TITLE"
        mock_paragraph.style.name = "Heading 1"
        mock_paragraph.runs = []
        
        result = self.processor._analyze_docx_paragraph(mock_paragraph, 0)
        
        assert result['is_header'] is True
        assert result['style'] == "Heading 1"
    
    def test_analyze_docx_table(self):
        """Test DOCX table analysis"""
        # Mock table structure
        mock_table = Mock()
        
        # Mock rows and cells
        mock_cell1 = Mock()
        mock_cell1.text = "Name"
        mock_cell2 = Mock()
        mock_cell2.text = "Age"
        mock_cell3 = Mock()
        mock_cell3.text = "John"
        mock_cell4 = Mock()
        mock_cell4.text = "25"
        
        mock_row1 = Mock()
        mock_row1.cells = [mock_cell1, mock_cell2]
        mock_row2 = Mock()
        mock_row2.cells = [mock_cell3, mock_cell4]
        
        mock_table.rows = [mock_row1, mock_row2]
        mock_table.columns = [Mock(), Mock()]
        
        result = self.processor._analyze_docx_table(mock_table, 0)
        
        assert result['index'] == 0
        assert result['rows'] == 2
        assert result['columns'] == 2
        assert result['total_cells'] == 4
        assert result['non_empty_cells'] == 4
        assert result['total_characters'] > 0
        assert result['total_words'] > 0
    
    def test_table_has_header_row(self):
        """Test table header row detection"""
        # Mock table with header row
        mock_table = Mock()
        mock_cell1 = Mock()
        mock_cell1.text = "NAME"
        mock_cell2 = Mock()
        mock_cell2.text = "AGE"
        
        mock_row = Mock()
        mock_row.cells = [mock_cell1, mock_cell2]
        mock_table.rows = [mock_row]
        
        result = self.processor._table_has_header_row(mock_table)
        assert result is True
        
        # Mock table without header row
        mock_cell1.text = "john"
        mock_cell2.text = "25"
        
        result = self.processor._table_has_header_row(mock_table)
        assert result is False
    
    def test_is_numeric_table(self):
        """Test numeric table detection"""
        # Numeric table
        numeric_cells = ["100", "$50.00", "25%", "1,234.56"]
        result = self.processor._is_numeric_table(numeric_cells)
        assert result is True
        
        # Text table
        text_cells = ["John", "Manager", "New York", "Active"]
        result = self.processor._is_numeric_table(text_cells)
        assert result is False
        
        # Mixed table (exactly 50% numeric, should be False)
        mixed_cells = ["John", "25", "Manager", "$50,000"]
        result = self.processor._is_numeric_table(mixed_cells)
        assert result is False  # Exactly 50% is not > 50%
        
        # Mostly numeric table (should be True)
        mostly_numeric = ["John", "25", "30", "$50,000"]
        result = self.processor._is_numeric_table(mostly_numeric)
        assert result is True  # 75% have numeric content
    
    def test_analyze_email_part(self):
        """Test email part analysis"""
        mock_part = Mock()
        mock_part.get_content_type.return_value = "text/plain"
        mock_part.get_filename.return_value = None
        mock_part.get_content_charset.return_value = "utf-8"
        mock_part.get.return_value = ""
        mock_part.get_payload.return_value = b"Test content"
        mock_part.items.return_value = [("Content-Type", "text/plain")]
        
        result = self.processor._analyze_email_part(mock_part, 0)
        
        assert result['index'] == 0
        assert result['content_type'] == "text/plain"
        assert result['filename'] is None
        assert result['charset'] == "utf-8"
        assert result['is_attachment'] is False
        assert result['content_length'] > 0
    
    def test_extract_email_structure_metadata(self):
        """Test email structure metadata extraction"""
        email_text = """Subject: Test Email
From: sender@example.com
To: recipient@example.com
Date: 2024-01-15

Dear Recipient,

This is the main content of the email.

IMPORTANT NOTICE

Please review the attached document.

> This is quoted content from previous email.
> More quoted content here.

Best regards,
Sender Name
"""
        
        result = self.processor._extract_email_structure_metadata(email_text)
        
        assert 'total_headers' in result
        assert 'total_sections' in result
        assert 'has_signature' in result
        assert 'has_quoted_content' in result
        assert 'quoted_content_lines' in result
        assert 'body_line_count' in result
        assert 'document_structure_score' in result
        
        assert result['has_signature'] is True
        assert result['has_quoted_content'] is True
        assert result['quoted_content_lines'] >= 2


class TestIntegratedMetadataExtraction:
    """Integration tests for metadata extraction with different document types"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.processor = DocumentProcessor()
    
    @patch('app.services.document_processor.PyPDF2.PdfReader')
    @patch('builtins.open')
    @patch('tempfile.NamedTemporaryFile')
    @patch('os.unlink')
    def test_pdf_metadata_extraction_integration(self, mock_unlink, mock_temp, mock_open, mock_pdf_reader):
        """Test integrated PDF metadata extraction"""
        # Mock PDF reader
        mock_reader_instance = Mock()
        mock_reader_instance.metadata = {
            '/Title': 'Test Document',
            '/Author': 'Test Author',
            '/Subject': 'Test Subject'
        }
        
        # Mock pages
        mock_page = Mock()
        mock_page.extract_text.return_value = "Test page content with headers and tables."
        mock_reader_instance.pages = [mock_page]
        
        mock_pdf_reader.return_value = mock_reader_instance
        
        # Mock file operations
        mock_temp_file = Mock()
        mock_temp_file.name = "test.pdf"
        mock_temp.return_value.__enter__.return_value = mock_temp_file
        
        file_content = b"fake pdf content"
        text, metadata = self.processor.extract_text_from_pdf(file_content)
        
        # Verify enhanced metadata
        assert metadata['document_type'] == 'pdf'
        assert metadata['title'] == 'Test Document'
        assert metadata['author'] == 'Test Author'
        assert metadata['subject'] == 'Test Subject'
        assert metadata['pages'] == 1
        assert 'page_metadata' in metadata
        assert 'total_headers' in metadata
        assert 'header_hierarchy' in metadata
        assert len(metadata['page_metadata']) == 1
    
    def test_email_metadata_extraction_integration(self):
        """Test integrated email metadata extraction"""
        email_content = b"""Subject: Policy Update Notification
From: insurance@company.com
To: customer@email.com
Cc: manager@company.com
Date: Mon, 15 Jan 2024 10:30:00 +0000
Message-ID: <12345@company.com>

Dear Customer,

We are writing to inform you about important policy updates.

POLICY CHANGES

1. Coverage Limits
The new coverage limits are as follows.

2. Premium Adjustments
Premium adjustments will take effect next month.

Best regards,
Customer Service Team

--
Company Name
Phone: 1-800-INSURANCE
"""
        
        text, metadata = self.processor.extract_text_from_email(email_content)
        
        # Verify enhanced metadata
        assert metadata['document_type'] == 'email'
        assert metadata['subject'] == 'Policy Update Notification'
        assert metadata['from'] == 'insurance@company.com'
        assert metadata['to'] == 'customer@email.com'
        assert metadata['cc'] == 'manager@company.com'
        assert metadata['message_id'] == '<12345@company.com>'
        assert 'body_parts' in metadata
        assert 'total_body_length' in metadata
        assert 'has_signature' in metadata
        assert 'has_quoted_content' in metadata
        assert metadata['has_signature'] is True
        assert len(metadata['body_parts']) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])