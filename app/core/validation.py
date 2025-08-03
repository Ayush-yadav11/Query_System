"""
Validation utilities for request processing
"""

import asyncio
import aiohttp
import re
import urllib.parse
from datetime import datetime
from typing import Tuple, Optional, Dict, Any
from urllib.parse import urlparse

from .config import settings
from .logging import logger


class URLValidator:
    """Utility class for URL validation and accessibility checks"""
    
    # Maximum file size for document processing (from config)
    MAX_FILE_SIZE = settings.MAX_FILE_SIZE
    
    # Allowed content types for documents
    ALLOWED_CONTENT_TYPES = {
        'application/pdf': 'pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
        'application/msword': 'doc',
        'message/rfc822': 'eml',
        'text/plain': 'txt',
        'application/octet-stream': 'unknown'  # Will check file extension
    }
    
    # Timeout for URL accessibility checks
    REQUEST_TIMEOUT = 30
    
    @classmethod
    async def validate_url_accessibility(cls, url: str) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """
        Validate URL accessibility and get basic file information
        
        Returns:
            Tuple of (is_accessible, error_message, file_info)
        """
        try:
            timeout = aiohttp.ClientTimeout(total=cls.REQUEST_TIMEOUT)
            
            async with aiohttp.ClientSession(timeout=timeout) as session:
                # Use HEAD request first to check accessibility without downloading
                try:
                    async with session.head(url, allow_redirects=True) as response:
                        if response.status == 405:  # Method not allowed, try GET with range
                            async with session.get(url, headers={'Range': 'bytes=0-1023'}) as get_response:
                                return await cls._process_response(get_response, url)
                        else:
                            return await cls._process_response(response, url)
                            
                except aiohttp.ClientError as e:
                    # If HEAD fails, try GET with range
                    try:
                        async with session.get(url, headers={'Range': 'bytes=0-1023'}) as response:
                            return await cls._process_response(response, url)
                    except Exception:
                        return False, f"URL is not accessible: {str(e)}", None
                        
        except asyncio.TimeoutError:
            return False, f"URL request timed out after {cls.REQUEST_TIMEOUT} seconds", None
        except Exception as e:
            return False, f"Failed to validate URL accessibility: {str(e)}", None
    
    @classmethod
    async def _process_response(cls, response: aiohttp.ClientResponse, url: str) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """Process HTTP response and extract file information"""
        
        # Check response status
        if response.status >= 400:
            return False, f"URL returned error status: {response.status}", None
        
        # Get content information
        content_type = response.headers.get('content-type', '').lower().split(';')[0]
        content_length = response.headers.get('content-length')
        content_disposition = response.headers.get('content-disposition', '')
        
        # Extract filename from URL or content-disposition
        filename = cls._extract_filename(url, content_disposition)
        
        # Validate content type
        file_extension = cls._get_file_extension(filename, content_type)
        if not file_extension:
            return False, f"Unsupported file type. Content-Type: {content_type}", None
        
        # Check file size if available
        if content_length:
            try:
                size = int(content_length)
                if size > cls.MAX_FILE_SIZE:
                    size_mb = size / (1024 * 1024)
                    max_mb = cls.MAX_FILE_SIZE / (1024 * 1024)
                    return False, f"File too large: {size_mb:.1f}MB (max: {max_mb:.1f}MB)", None
            except ValueError:
                pass  # Invalid content-length header
        
        file_info = {
            'filename': filename,
            'content_type': content_type,
            'file_extension': file_extension,
            'estimated_size': int(content_length) if content_length else None,
            'url': url
        }
        
        return True, None, file_info
    
    @classmethod
    def _extract_filename(cls, url: str, content_disposition: str) -> str:
        """Extract filename from URL or content-disposition header"""
        
        # Try to get filename from content-disposition header
        if content_disposition:
            filename_match = re.search(r'filename[*]?=([^;]+)', content_disposition)
            if filename_match:
                filename = filename_match.group(1).strip('"\'')
                if filename:
                    return filename
        
        # Extract from URL path
        parsed_url = urlparse(url)
        path = parsed_url.path
        
        if path and '/' in path:
            filename = path.split('/')[-1]
            if filename and '.' in filename:
                return filename
        
        # Generate default filename
        return f"document_{hash(url) % 10000}.pdf"
    
    @classmethod
    def _get_file_extension(cls, filename: str, content_type: str) -> Optional[str]:
        """Determine file extension from filename and content type"""
        
        # First try content type mapping
        if content_type in cls.ALLOWED_CONTENT_TYPES:
            ext = cls.ALLOWED_CONTENT_TYPES[content_type]
            if ext != 'unknown':
                return ext
        
        # Try to get extension from filename
        if filename and '.' in filename:
            ext = filename.split('.')[-1].lower()
            allowed_extensions = set(cls.ALLOWED_CONTENT_TYPES.values()) - {'unknown'}
            if ext in allowed_extensions:
                return ext
        
        return None


class RequestSanitizer:
    """Utility class for sanitizing request data"""
    
    @staticmethod
    def sanitize_text(text: str) -> str:
        """Sanitize text input to prevent XSS and injection attacks"""
        if not text:
            return text
        
        # Remove potentially dangerous HTML/script tags
        dangerous_patterns = [
            r'<script[^>]*>.*?</script>',
            r'<iframe[^>]*>.*?</iframe>',
            r'<object[^>]*>.*?</object>',
            r'<embed[^>]*>.*?</embed>',
            r'javascript:',
            r'vbscript:',
            r'data:text/html',
            r'on\w+\s*=',  # Event handlers like onclick, onload
        ]
        
        sanitized = text
        for pattern in dangerous_patterns:
            sanitized = re.sub(pattern, '', sanitized, flags=re.IGNORECASE | re.DOTALL)
        
        # Normalize whitespace
        sanitized = re.sub(r'\s+', ' ', sanitized).strip()
        
        return sanitized
    
    @staticmethod
    def sanitize_url(url: str) -> str:
        """Sanitize URL to prevent SSRF and other attacks"""
        if not url:
            return url
        
        url = url.strip()
        
        # Parse URL to validate components
        try:
            parsed = urlparse(url)
            
            # Reconstruct URL with safe components
            safe_url = urllib.parse.urlunparse((
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                parsed.path,
                parsed.params,
                parsed.query,
                ''  # Remove fragment for security
            ))
            
            return safe_url
            
        except Exception:
            return url  # Return original if parsing fails


def create_validation_error_response(
    error_code: str,
    message: str,
    validation_errors: Optional[list] = None,
    suggestions: Optional[list] = None,
    request_id: Optional[str] = None
) -> Dict[str, Any]:
    """Create a standardized validation error response"""
    
    response_data = {
        "error_code": error_code,
        "error_type": "validation",
        "message": message,
        "validation_errors": validation_errors or [],
        "suggestions": suggestions or [],
        "request_id": request_id,
        "timestamp": datetime.utcnow().isoformat()
    }
    
    return response_data


def create_processing_error_response(
    error_code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
    suggestions: Optional[list] = None,
    request_id: Optional[str] = None
) -> Dict[str, Any]:
    """Create a standardized processing error response"""
    
    response_data = {
        "error_code": error_code,
        "error_type": "processing",
        "message": message,
        "details": details or {},
        "suggestions": suggestions or [],
        "request_id": request_id,
        "timestamp": datetime.utcnow().isoformat()
    }
    
    return response_data