"""
Integration test to verify smart chunking works with the existing system
"""

import asyncio
from app.services.document_processor import DocumentProcessor


async def test_document_processor_integration():
    """Test that the document processor works with smart chunking"""
    
    processor = DocumentProcessor()
    
    # Test with sample PDF-like content
    sample_text = """--- Page 1 ---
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
    
    metadata = {
        'extraction_method': 'PyPDF2',
        'pages': 2,
        'filename': 'test_policy.pdf'
    }
    
    # Test smart chunking
    chunks = processor.create_text_chunks(sample_text, metadata)
    
    print(f"Created {len(chunks)} chunks")
    
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i}:")
        print(f"  Structure Type: {chunk.get('structure_type', 'N/A')}")
        print(f"  Section Title: {chunk.get('section_title', 'N/A')}")
        print(f"  Page Number: {chunk.get('page_number', 'N/A')}")
        print(f"  Word Count: {chunk['word_count']}")
        print(f"  Confidence: {chunk.get('confidence_score', 'N/A'):.2f}")
        print(f"  Has Headers: {chunk.get('has_headers', 'N/A')}")
        print(f"  Content Preview: {chunk['content'][:100]}...")
    
    # Verify chunks have expected properties
    assert len(chunks) > 0, "Should create at least one chunk"
    
    for chunk in chunks:
        # Verify required fields
        assert 'chunk_index' in chunk
        assert 'content' in chunk
        assert 'content_hash' in chunk
        assert 'word_count' in chunk
        assert 'char_count' in chunk
        assert 'start_pos' in chunk
        assert 'end_pos' in chunk
        
        # Verify enhanced fields
        assert 'structure_type' in chunk
        assert 'confidence_score' in chunk
        assert 0.0 <= chunk['confidence_score'] <= 1.0
    
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_document_processor_integration())