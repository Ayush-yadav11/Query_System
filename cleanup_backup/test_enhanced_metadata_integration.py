"""
Integration test for enhanced metadata extraction
"""

import asyncio
from app.services.document_processor import DocumentProcessor


async def test_enhanced_metadata_integration():
    """Test enhanced metadata extraction with realistic document content"""
    
    processor = DocumentProcessor()
    
    # Test with comprehensive PDF-like content
    pdf_content = """--- Page 1 ---
COMPREHENSIVE INSURANCE POLICY DOCUMENT

EXECUTIVE SUMMARY

This document outlines the complete terms and conditions of your insurance policy.

SECTION I: COVERAGE DETAILS

Coverage A: Property Damage
- Maximum limit: $500,000
- Deductible: $1,000
- Effective date: January 1, 2024

Coverage B: Liability Protection
- Maximum limit: $1,000,000
- No deductible applies
- Includes legal defense costs

--- Page 2 ---
SECTION II: PREMIUM INFORMATION

Premium Schedule:
Policy Type    | Annual Premium | Payment Terms
Basic Coverage | $1,200        | Monthly
Enhanced       | $1,800        | Quarterly
Premium Plus   | $2,400        | Annual

SECTION III: CLAIMS PROCESS

To file a claim:
1. Contact claims department immediately
2. Provide policy number and incident details
3. Submit required documentation
4. Await claim adjuster assignment

--- Page 3 ---
SECTION IV: EXCLUSIONS

The following are excluded from coverage:
• Intentional damage or criminal acts
• War, terrorism, and nuclear hazards
• Normal wear and tear
• Pre-existing conditions

CONTACT INFORMATION

Customer Service: 1-800-INSURANCE
Claims Hotline: 1-800-CLAIMS-24
Website: www.insurance-company.com
"""
    
    metadata = {
        'extraction_method': 'PyPDF2',
        'pages': 3,
        'filename': 'comprehensive_policy.pdf'
    }
    
    # Test enhanced metadata extraction
    chunks = processor.create_text_chunks(pdf_content, metadata)
    
    print(f"Created {len(chunks)} chunks with enhanced metadata")
    print("\n=== ENHANCED METADATA ANALYSIS ===")
    
    # Analyze the enhanced metadata
    for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
        print(f"\nChunk {i + 1}:")
        print(f"  Structure Type: {chunk.get('structure_type', 'N/A')}")
        print(f"  Section Title: {chunk.get('section_title', 'N/A')}")
        print(f"  Page Number: {chunk.get('page_number', 'N/A')}")
        print(f"  Parent Section: {chunk.get('parent_section', 'N/A')}")
        print(f"  Section Level: {chunk.get('section_level', 'N/A')}")
        print(f"  Word Count: {chunk['word_count']}")
        print(f"  Confidence Score: {chunk.get('confidence_score', 0):.2f}")
        print(f"  Has Headers: {chunk.get('has_headers', False)}")
        print(f"  Has Tables: {chunk.get('has_tables', False)}")
        print(f"  Has Lists: {chunk.get('has_lists', False)}")
        print(f"  Overlap Previous: {chunk.get('overlap_with_previous', 0)}")
        print(f"  Overlap Next: {chunk.get('overlap_with_next', 0)}")
        print(f"  Content Preview: {chunk['content'][:100]}...")
    
    # Test with DOCX-like content
    print("\n\n=== TESTING DOCX-LIKE CONTENT ===")
    
    docx_content = """EMPLOYEE HANDBOOK
EFFECTIVE DATE: JANUARY 2024

TABLE OF CONTENTS

1. Introduction
2. Employment Policies
3. Benefits and Compensation
4. Code of Conduct

SECTION 1: INTRODUCTION

Welcome to our company! This handbook contains important information about our policies and procedures.

Our Mission
To provide excellent service while maintaining the highest standards of integrity.

Our Values
- Integrity in all business dealings
- Respect for all employees and customers
- Innovation and continuous improvement
- Environmental responsibility

SECTION 2: EMPLOYMENT POLICIES

Work Schedule
Standard work hours are 9:00 AM to 5:00 PM, Monday through Friday.

Flexible Work Arrangements
Remote work options are available with manager approval.

Time Off Policy
Employee Type | Vacation Days | Sick Days | Personal Days
Full-time     | 15           | 10        | 3
Part-time     | 7            | 5         | 1
Contract      | 0            | 0         | 0

SECTION 3: BENEFITS AND COMPENSATION

Health Insurance
We provide comprehensive health insurance for all full-time employees.

Retirement Plan
401(k) plan with company matching up to 4% of salary.
"""
    
    docx_metadata = {
        'extraction_method': 'python-docx',
        'paragraphs': 15,
        'filename': 'employee_handbook.docx'
    }
    
    docx_chunks = processor.create_text_chunks(docx_content, docx_metadata)
    
    print(f"Created {len(docx_chunks)} DOCX chunks")
    
    # Show structure analysis
    for i, chunk in enumerate(docx_chunks[:2]):
        print(f"\nDOCX Chunk {i + 1}:")
        print(f"  Structure Type: {chunk.get('structure_type', 'N/A')}")
        print(f"  Section Title: {chunk.get('section_title', 'N/A')}")
        print(f"  Has Headers: {chunk.get('has_headers', False)}")
        print(f"  Has Tables: {chunk.get('has_tables', False)}")
        print(f"  Has Lists: {chunk.get('has_lists', False)}")
        print(f"  Confidence: {chunk.get('confidence_score', 0):.2f}")
    
    # Test with email content
    print("\n\n=== TESTING EMAIL CONTENT ===")
    
    email_content = """Subject: Important Policy Update - Action Required
From: policy-updates@insurance.com
To: customer@email.com
Cc: account-manager@insurance.com
Date: 2024-01-15

Dear Valued Customer,

We are writing to inform you about important updates to your insurance policy effective February 1, 2024.

POLICY CHANGES SUMMARY

Coverage Increases:
• Property damage coverage increased to $750,000
• Liability coverage increased to $1,500,000
• Personal property coverage increased to $150,000

Premium Adjustments:
Your new annual premium will be $1,350 (previously $1,200).

REQUIRED ACTIONS

Please review the attached policy documents and:
1. Confirm your contact information is current
2. Update your beneficiary information if needed
3. Contact us with any questions by January 31, 2024

CONTACT INFORMATION

Questions? Contact us at:
- Phone: 1-800-POLICY-HELP
- Email: customer-service@insurance.com
- Online: www.insurance.com/customer-portal

Thank you for choosing our insurance services.

Best regards,
Customer Service Team

--
Insurance Company
123 Insurance Way
Policy City, PC 12345
"""
    
    email_metadata = {
        'extraction_method': 'email.parser',
        'subject': 'Important Policy Update - Action Required',
        'filename': 'policy_update.eml'
    }
    
    email_chunks = processor.create_text_chunks(email_content, email_metadata)
    
    print(f"Created {len(email_chunks)} email chunks")
    
    for i, chunk in enumerate(email_chunks[:2]):
        print(f"\nEmail Chunk {i + 1}:")
        print(f"  Structure Type: {chunk.get('structure_type', 'N/A')}")
        print(f"  Section Title: {chunk.get('section_title', 'N/A')}")
        print(f"  Has Headers: {chunk.get('has_headers', False)}")
        print(f"  Has Lists: {chunk.get('has_lists', False)}")
        print(f"  Confidence: {chunk.get('confidence_score', 0):.2f}")
    
    print("\n=== VERIFICATION ===")
    
    # Verify all chunks have enhanced metadata
    all_chunks = chunks + docx_chunks + email_chunks
    
    required_fields = [
        'chunk_index', 'content', 'content_hash', 'word_count', 'char_count',
        'start_pos', 'end_pos', 'structure_type', 'confidence_score'
    ]
    
    enhanced_fields = [
        'has_headers', 'has_tables', 'has_lists', 'overlap_with_previous', 'overlap_with_next'
    ]
    
    for chunk in all_chunks:
        # Check required fields
        for field in required_fields:
            assert field in chunk, f"Missing required field: {field}"
        
        # Check enhanced fields
        for field in enhanced_fields:
            assert field in chunk, f"Missing enhanced field: {field}"
        
        # Verify confidence score is valid
        assert 0.0 <= chunk['confidence_score'] <= 1.0, f"Invalid confidence score: {chunk['confidence_score']}"
    
    print(f"✅ All {len(all_chunks)} chunks have required and enhanced metadata fields")
    print("✅ All confidence scores are within valid range [0.0, 1.0]")
    print("✅ Enhanced metadata extraction integration test passed!")


if __name__ == "__main__":
    asyncio.run(test_enhanced_metadata_integration())