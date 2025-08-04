#!/usr/bin/env python3
"""
Test script to verify Gemini API connection and functionality
"""

import os
import asyncio
from dotenv import load_dotenv
import google.generativeai as genai

async def test_gemini_connection():
    """Test connection to Gemini API"""
    load_dotenv()
    
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro")
    
    print("🤖 Gemini API Connection Test")
    print("=" * 50)
    
    if not api_key:
        print("❌ GEMINI_API_KEY not found in .env file")
        return False
    
    print(f"✅ API Key: {api_key[:8]}...{api_key[-4:]}")
    print(f"✅ Model: {model_name}")
    
    try:
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Test text generation
        print("\n🔄 Testing text generation...")
        model = genai.GenerativeModel(model_name)
        
        test_prompt = "Say 'Hello! Gemini is working perfectly!' and explain what you are."
        
        response = await asyncio.to_thread(
            model.generate_content,
            test_prompt,
            generation_config=genai.GenerationConfig(
                max_output_tokens=200,
                temperature=0.1,
            )
        )
        
        if response.text:
            print(f"✅ Text Generation Success!")
            print(f"   Response: {response.text[:100]}...")
        else:
            print("❌ Text generation returned empty response")
            return False
        
        # Test embeddings
        print("\n🔄 Testing embeddings...")
        embedding_model = "models/embedding-001"
        
        test_text = "This is a test document for embedding generation."
        
        embedding_response = await asyncio.to_thread(
            genai.embed_content,
            model=embedding_model,
            content=test_text,
            task_type="retrieval_document"
        )
        
        # Handle different response formats
        if isinstance(embedding_response, dict) and 'embedding' in embedding_response:
            embedding = embedding_response['embedding']
        else:
            embedding = embedding_response.embedding if hasattr(embedding_response, 'embedding') else embedding_response
        
        if embedding and len(embedding) > 0:
            print(f"✅ Embedding Generation Success!")
            print(f"   Embedding dimension: {len(embedding)}")
            print(f"   First 5 values: {embedding[:5]}")
        else:
            print("❌ Embedding generation failed")
            return False
        
        print("\n🎉 All Gemini API tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Gemini API test failed: {str(e)}")
        
        # Provide specific error guidance
        error_str = str(e).lower()
        if "quota" in error_str or "429" in error_str:
            print("\n💡 Quota Error Solutions:")
            print("   1. Wait for quota to reset (usually hourly)")
            print("   2. Check your billing settings in Google AI Studio")
            print("   3. Try using gemini-1.5-flash (lower quota usage)")
        elif "api key" in error_str or "401" in error_str:
            print("\n💡 API Key Error Solutions:")
            print("   1. Verify your API key in Google AI Studio")
            print("   2. Make sure the API key is correctly copied")
            print("   3. Check if the API key has proper permissions")
        elif "model" in error_str:
            print("\n💡 Model Error Solutions:")
            print("   1. Try using 'gemini-1.5-pro' instead")
            print("   2. Check available models in Google AI Studio")
        
        return False

async def test_app_integration():
    """Test integration with the app's LLM service"""
    print("\n🔧 Testing App Integration")
    print("=" * 30)
    
    try:
        # Import app components
        from app.core.config import settings
        from app.services.llm_service import LLMService
        from app.services.embedding_service import EmbeddingService
        
        print("✅ App imports successful")
        
        # Test LLM service initialization
        llm_service = LLMService()
        print("✅ LLM service initialized")
        
        # Test embedding service initialization
        embedding_service = EmbeddingService()
        print("✅ Embedding service initialized")
        
        # Test a simple query
        test_chunks = [
            {
                "content": "This is a test document about artificial intelligence and machine learning.",
                "metadata": {"source": "test.txt", "page": 1},
                "similarity_score": 0.95
            }
        ]
        
        print("\n🔄 Testing query processing...")
        result = await llm_service.process_query(
            question="What is this document about?",
            context_chunks=test_chunks
        )
        
        if result and "answer" in result:
            print("✅ Query processing successful!")
            print(f"   Answer: {result['answer'][:100]}...")
        else:
            print("❌ Query processing failed")
            return False
        
        print("\n🎉 App integration test passed!")
        return True
        
    except Exception as e:
        print(f"❌ App integration test failed: {str(e)}")
        return False

async def main():
    """Run all tests"""
    print("🚀 Comprehensive Gemini Test Suite")
    print("=" * 60)
    
    # Test basic connection
    connection_ok = await test_gemini_connection()
    
    if connection_ok:
        # Test app integration
        integration_ok = await test_app_integration()
        
        if integration_ok:
            print("\n" + "=" * 60)
            print("🎉 ALL TESTS PASSED! Your Gemini setup is working perfectly!")
            print("\nYou can now run your application:")
            print("   python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
        else:
            print("\n" + "=" * 60)
            print("⚠️  Basic connection works, but app integration has issues")
    else:
        print("\n" + "=" * 60)
        print("❌ Basic connection failed. Fix the API connection first.")

if __name__ == "__main__":
    asyncio.run(main())