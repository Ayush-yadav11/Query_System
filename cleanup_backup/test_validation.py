#!/usr/bin/env python3
"""
Simple test script to verify the enhanced validation is working
"""

import asyncio
import sys
import os

# Add the app directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

from app.models.schemas import HackRXRequest
from app.core.validation import URLValidator, RequestSanitizer
from pydantic import ValidationError

async def test_validation():
    """Test the enhanced validation functionality"""
    
    print("Testing HackRX Request Validation...")
    print("=" * 50)
    
    # Test 1: Valid request
    print("\n1. Testing valid request:")
    try:
        valid_request = HackRXRequest(
            documents="https://example.com/document.pdf",
            questions=["What is this document about?", "Who is the author?"]
        )
        print("✅ Valid request passed validation")
    except ValidationError as e:
        print(f"❌ Valid request failed: {e}")
    
    # Test 2: Invalid URL
    print("\n2. Testing invalid URL:")
    try:
        invalid_url_request = HackRXRequest(
            documents="not-a-url",
            questions=["What is this document about?"]
        )
        print("❌ Invalid URL should have failed validation")
    except ValidationError as e:
        print(f"✅ Invalid URL correctly rejected: {e.errors()[0]['msg']}")
    
    # Test 3: Empty questions
    print("\n3. Testing empty questions:")
    try:
        empty_questions_request = HackRXRequest(
            documents="https://example.com/document.pdf",
            questions=[]
        )
        print("❌ Empty questions should have failed validation")
    except ValidationError as e:
        print(f"✅ Empty questions correctly rejected: {e.errors()[0]['msg']}")
    
    # Test 4: Too many questions
    print("\n4. Testing too many questions:")
    try:
        too_many_questions = ["Question " + str(i) for i in range(51)]
        many_questions_request = HackRXRequest(
            documents="https://example.com/document.pdf",
            questions=too_many_questions
        )
        print("❌ Too many questions should have failed validation")
    except ValidationError as e:
        print(f"✅ Too many questions correctly rejected: {e.errors()[0]['msg']}")
    
    # Test 5: Malicious content
    print("\n5. Testing malicious content detection:")
    try:
        malicious_request = HackRXRequest(
            documents="https://example.com/document.pdf",
            questions=["<script>alert('xss')</script>What is this?"]
        )
        print("❌ Malicious content should have failed validation")
    except ValidationError as e:
        print(f"✅ Malicious content correctly rejected: {e.errors()[0]['msg']}")
    
    # Test 6: URL sanitization
    print("\n6. Testing URL sanitization:")
    original_url = "  HTTPS://EXAMPLE.COM/Document.PDF#fragment  "
    sanitized = RequestSanitizer.sanitize_url(original_url)
    print(f"Original: '{original_url}'")
    print(f"Sanitized: '{sanitized}'")
    
    # Test 7: Text sanitization
    print("\n7. Testing text sanitization:")
    malicious_text = "What is <script>alert('xss')</script> this document about?"
    sanitized_text = RequestSanitizer.sanitize_text(malicious_text)
    print(f"Original: '{malicious_text}'")
    print(f"Sanitized: '{sanitized_text}'")
    
    print("\n" + "=" * 50)
    print("Validation tests completed!")

if __name__ == "__main__":
    asyncio.run(test_validation())