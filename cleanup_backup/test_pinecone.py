#!/usr/bin/env python3
"""
Test script to verify Pinecone connection
"""

import os
from dotenv import load_dotenv

def test_pinecone_connection():
    """Test connection to Pinecone"""
    load_dotenv()
    
    api_key = os.getenv("PINECONE_API_KEY")
    environment = os.getenv("PINECONE_ENVIRONMENT")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    use_faiss = os.getenv("USE_FAISS", "true").lower() == "true"
    
    print("🔍 Pinecone Configuration Check")
    print("=" * 40)
    
    if use_faiss:
        print("❌ USE_FAISS is set to true")
        print("   Set USE_FAISS=false to use Pinecone")
        return False
    
    if not api_key or api_key == "paste_your_pinecone_api_key_here":
        print("❌ PINECONE_API_KEY not set")
        print("   Get your API key from https://app.pinecone.io/")
        return False
    
    if not environment or environment == "paste_your_pinecone_environment_here":
        print("❌ PINECONE_ENVIRONMENT not set")
        print("   Check your environment in Pinecone console")
        return False
    
    if not index_name:
        print("❌ PINECONE_INDEX_NAME not set")
        return False
    
    print(f"✅ API Key: {api_key[:8]}...{api_key[-4:]}")
    print(f"✅ Environment: {environment}")
    print(f"✅ Index Name: {index_name}")
    
    # Test actual connection
    try:
        import pinecone
        
        pinecone.init(
            api_key=api_key,
            environment=environment
        )
        
        # List indexes to verify connection
        indexes = pinecone.list_indexes()
        print(f"✅ Connected to Pinecone successfully!")
        print(f"   Available indexes: {indexes}")
        
        if index_name in indexes:
            print(f"✅ Index '{index_name}' exists and is ready!")
            
            # Get index stats
            index = pinecone.Index(index_name)
            stats = index.describe_index_stats()
            print(f"   Index stats: {stats}")
            
        else:
            print(f"❌ Index '{index_name}' not found")
            print(f"   Available indexes: {indexes}")
            print("   Create the index in Pinecone console with:")
            print("   - Name: document-search")
            print("   - Dimensions: 768")
            print("   - Metric: cosine")
            return False
        
        return True
        
    except ImportError:
        print("❌ pinecone-client not installed")
        print("   Run: pip install pinecone-client")
        return False
    except Exception as e:
        print(f"❌ Pinecone connection failed: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_pinecone_connection()
    
    if success:
        print("\n🎉 Pinecone setup is complete!")
        print("   You can now run your application")
    else:
        print("\n❌ Please fix the issues above")
        print("   Check the Pinecone setup guide")