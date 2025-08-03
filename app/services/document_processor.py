"""
Document processing service for handling PDFs, DOCX, and email files
"""

import os
import hashlib
import tempfile
from typing import List, Dict, Any, Optional, Tuple
from urllib.parse import urlparse
import requests
from pathlib import Path

# Document processing libraries
import PyPDF2
from docx import Document as DocxDocument
import email
from email import policy
from email.parser import BytesParser

from ..core.config import settings
from ..core.logging import logger

class DocumentProcessor:
    """Service for processing various document formats"""
    
    def __init__(self):
        self.max_file_size = settings.MAX_FILE_SIZE
        self.allowed_extensions = settings.ALLOWED_EXTENSIONS.split(',')
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
    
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
        Extract text from PDF file
        
        Args:
            file_content: PDF file content as bytes
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file.flush()
                
                # Extract text using PyPDF2
                text_content = ""
                metadata = {"pages": 0, "extraction_method": "PyPDF2"}
                
                with open(temp_file.name, 'rb') as pdf_file:
                    pdf_reader = PyPDF2.PdfReader(pdf_file)
                    metadata["pages"] = len(pdf_reader.pages)
                    
                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text()
                        if page_text.strip():
                            text_content += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                
                # Clean up temporary file
                os.unlink(temp_file.name)
                
                if not text_content.strip():
                    raise ValueError("No text content could be extracted from PDF")
                
                logger.info(f"Extracted {len(text_content)} characters from {metadata['pages']} pages")
                return text_content.strip(), metadata
                
        except Exception as e:
            logger.error(f"Failed to extract text from PDF: {str(e)}")
            raise ValueError(f"Failed to process PDF: {str(e)}")
    
    def extract_text_from_docx(self, file_content: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from DOCX file
        
        Args:
            file_content: DOCX file content as bytes
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(suffix='.docx', delete=False) as temp_file:
                temp_file.write(file_content)
                temp_file.flush()
                
                # Extract text using python-docx
                doc = DocxDocument(temp_file.name)
                
                text_content = ""
                paragraph_count = 0
                
                for paragraph in doc.paragraphs:
                    if paragraph.text.strip():
                        text_content += paragraph.text + "\n\n"
                        paragraph_count += 1
                
                # Clean up temporary file
                os.unlink(temp_file.name)
                
                metadata = {
                    "paragraphs": paragraph_count,
                    "extraction_method": "python-docx"
                }
                
                if not text_content.strip():
                    raise ValueError("No text content could be extracted from DOCX")
                
                logger.info(f"Extracted {len(text_content)} characters from {paragraph_count} paragraphs")
                return text_content.strip(), metadata
                
        except Exception as e:
            logger.error(f"Failed to extract text from DOCX: {str(e)}")
            raise ValueError(f"Failed to process DOCX: {str(e)}")
    
    def extract_text_from_email(self, file_content: bytes) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text from email file
        
        Args:
            file_content: Email file content as bytes
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        try:
            # Parse email
            parser = BytesParser(policy=policy.default)
            email_message = parser.parsebytes(file_content)
            
            # Extract metadata
            metadata = {
                "subject": email_message.get("Subject", ""),
                "from": email_message.get("From", ""),
                "to": email_message.get("To", ""),
                "date": email_message.get("Date", ""),
                "extraction_method": "email.parser"
            }
            
            # Extract text content
            text_content = ""
            
            # Add headers
            text_content += f"Subject: {metadata['subject']}\n"
            text_content += f"From: {metadata['from']}\n"
            text_content += f"To: {metadata['to']}\n"
            text_content += f"Date: {metadata['date']}\n\n"
            
            # Extract body
            if email_message.is_multipart():
                for part in email_message.walk():
                    if part.get_content_type() == "text/plain":
                        body = part.get_content()
                        if body:
                            text_content += body + "\n\n"
            else:
                body = email_message.get_content()
                if body:
                    text_content += body
            
            if not text_content.strip():
                raise ValueError("No text content could be extracted from email")
            
            logger.info(f"Extracted {len(text_content)} characters from email")
            return text_content.strip(), metadata
            
        except Exception as e:
            logger.error(f"Failed to extract text from email: {str(e)}")
            raise ValueError(f"Failed to process email: {str(e)}")
    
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
    
    def create_text_chunks(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split text into chunks for embedding
        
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
        
        logger.info(f"Created {len(chunks)} text chunks")
        return chunks

# Global instance
document_processor = DocumentProcessor()
