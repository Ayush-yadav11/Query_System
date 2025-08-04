#!/usr/bin/env python3
"""
Test script to upload and query a specific document
"""

import requests
import json
import time
import os
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
API_TOKEN = "fb09ecb260add577da26a74cd05b4d9446f4ee55ba2a5e112e951e6b689a7f02"
DOCUMENT_PATH = "/Users/shubhankarvyas/quary-system/Arogya Sanjeevani Policy - CIN - U10200WB1906GOI001713 1.pdf"

def test_document_upload_and_query():
    """Test uploading and querying the Arogya Sanjeevani Policy document"""
    
    print("🏥 Testing Arogya Sanjeevani Policy Document")
    print("=" * 60)
    
    # Check if document exists
    if not os.path.exists(DOCUMENT_PATH):
        print(f"❌ Document not found: {DOCUMENT_PATH}")
        return False
    
    print(f"✅ Document found: {Path(DOCUMENT_PATH).name}")
    print(f"📄 File size: {os.path.getsize(DOCUMENT_PATH) / (1024*1024):.2f} MB")
    
    # Headers for API requests
    headers = {
        "Authorization": f"Bearer {API_TOKEN}"
    }
    
    # Step 1: Check server health
    print("\n🔍 Step 1: Checking server health...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=10)
        if response.status_code == 200:
            print("✅ Server is healthy")
        else:
            print(f"❌ Server health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to server: {str(e)}")
        print("💡 Make sure the server is running: python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
        return False
    
    # Step 2: Upload the document
    print("\n📤 Step 2: Uploading document...")
    try:
        with open(DOCUMENT_PATH, 'rb') as file:
            files = {
                'file': (Path(DOCUMENT_PATH).name, file, 'application/pdf')
            }
            
            response = requests.post(
                f"{BASE_URL}/api/v1/documents/upload",
                headers=headers,
                files=files,
                timeout=120  # 2 minutes timeout for large files
            )
        
        if response.status_code == 200:
            upload_result = response.json()
            document_id = upload_result.get('document_id')
            print(f"✅ Document uploaded successfully!")
            print(f"   Document ID: {document_id}")
            print(f"   Chunks created: {upload_result.get('chunk_count', 'N/A')}")
            print(f"   Processing time: {upload_result.get('processing_time', 'N/A'):.2f}s")
        else:
            print(f"❌ Upload failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Upload error: {str(e)}")
        return False
    
    # Step 3: Wait for processing (if needed)
    print("\n⏳ Step 3: Waiting for document processing...")
    time.sleep(5)  # Give some time for embeddings to be generated
    
    # Step 4: Test queries
    print("\n❓ Step 4: Testing queries...")
    
    # Define test questions for insurance policy
    test_questions = [
        "What is the sum insured for this policy?",
        "What are the key benefits covered under this policy?",
        "What is the waiting period for pre-existing diseases?",
        "What are the exclusions in this policy?",
        "What is the premium amount?",
        "What is the policy term?",
        "What is the entry age for this policy?",
        "What are the claim procedures?",
        "What is covered under hospitalization?",
        "What is the renewal process?"
    ]
    
    successful_queries = 0
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n🔍 Query {i}: {question}")
        
        try:
            query_data = {
                "question": question
            }
            
            response = requests.post(
                f"{BASE_URL}/api/v1/search/query",
                headers={**headers, "Content-Type": "application/json"},
                json=query_data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result.get('answer', 'No answer provided')
                confidence = result.get('confidence_score', 0)
                processing_time = result.get('processing_time', 0)
                
                print(f"✅ Answer (Confidence: {confidence:.2f}):")
                print(f"   {answer[:200]}{'...' if len(answer) > 200 else ''}")
                print(f"   Processing time: {processing_time:.2f}s")
                
                successful_queries += 1
            else:
                print(f"❌ Query failed: {response.status_code}")
                print(f"   Error: {response.text}")
                
        except Exception as e:
            print(f"❌ Query error: {str(e)}")
        
        # Small delay between queries
        time.sleep(2)
    
    # Step 5: Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary")
    print("=" * 60)
    print(f"✅ Document uploaded: {Path(DOCUMENT_PATH).name}")
    print(f"✅ Successful queries: {successful_queries}/{len(test_questions)}")
    print(f"✅ Success rate: {(successful_queries/len(test_questions)*100):.1f}%")
    
    if successful_queries > 0:
        print("\n🎉 Your document query system is working!")
        print("💡 You can now ask any questions about your insurance policy")
        return True
    else:
        print("\n❌ No queries were successful. Check the logs for issues.")
        return False

def interactive_query_mode():
    """Interactive mode to ask custom questions"""
    print("\n🤖 Interactive Query Mode")
    print("=" * 40)
    print("Ask questions about your Arogya Sanjeevani Policy!")
    print("Type 'quit' to exit")
    
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            query_data = {"question": question}
            
            print("🔍 Searching...")
            response = requests.post(
                f"{BASE_URL}/api/v1/search/query",
                headers=headers,
                json=query_data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                answer = result.get('answer', 'No answer provided')
                confidence = result.get('confidence_score', 0)
                
                print(f"\n🤖 Answer (Confidence: {confidence:.2f}):")
                print(f"{answer}")
                
                # Show sources if available
                sources = result.get('source_chunks', [])
                if sources:
                    print(f"\n📚 Sources: {len(sources)} relevant sections found")
            else:
                print(f"❌ Query failed: {response.status_code}")
                print(f"Error: {response.text}")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    print("🚀 Document Testing Script")
    print("=" * 60)
    
    # Run the test
    success = test_document_upload_and_query()
    
    if success:
        # Offer interactive mode
        while True:
            choice = input("\n🤔 Would you like to ask custom questions? (y/n): ").strip().lower()
            if choice in ['y', 'yes']:
                interactive_query_mode()
                break
            elif choice in ['n', 'no']:
                print("👋 Test complete!")
                break
            else:
                print("Please enter 'y' or 'n'")
    else:
        print("\n💡 Troubleshooting tips:")
        print("1. Make sure the server is running")
        print("2. Check if the document path is correct")
        print("3. Verify your API token")
        print("4. Check server logs for errors")