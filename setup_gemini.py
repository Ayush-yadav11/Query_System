#!/usr/bin/env python3
"""
Setup script for Gemini configuration
"""

import os
import sys
from pathlib import Path

def check_env_file():
    """Check if .env file exists and has required variables"""
    env_path = Path(".env")
    if not env_path.exists():
        print("❌ .env file not found!")
        print("Please copy .env.example to .env and fill in the values")
        return False
    
    required_vars = [
        "GEMINI_API_KEY",
        "SECRET_KEY",
        "DATABASE_URL"
    ]
    
    missing_vars = []
    with open(env_path) as f:
        content = f.read()
        for var in required_vars:
            if f"{var}=" not in content or f"{var}=your_" in content:
                missing_vars.append(var)
    
    if missing_vars:
        print(f"❌ Missing or incomplete environment variables: {', '.join(missing_vars)}")
        print("Please update your .env file with actual values")
        return False
    
    print("✅ .env file looks good!")
    return True

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import google.generativeai
        print("✅ google-generativeai is installed")
    except ImportError:
        print("❌ google-generativeai not found")
        print("Run: pip install -r requirements.txt")
        return False
    
    try:
        import fastapi
        print("✅ FastAPI is installed")
    except ImportError:
        print("❌ FastAPI not found")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True

def test_gemini_connection():
    """Test connection to Gemini API"""
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        import google.generativeai as genai
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key.startswith("your_"):
            print("❌ GEMINI_API_KEY not properly configured")
            return False
        
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-pro')
        
        # Test with a simple prompt
        response = model.generate_content("Say 'Hello, Gemini is working!'")
        print(f"✅ Gemini API connection successful: {response.text.strip()}")
        return True
        
    except Exception as e:
        print(f"❌ Gemini API connection failed: {str(e)}")
        return False

def create_data_directory():
    """Create data directory for FAISS if needed"""
    data_dir = Path("data")
    if not data_dir.exists():
        data_dir.mkdir()
        print("✅ Created data directory for FAISS")
    else:
        print("✅ Data directory exists")

def main():
    print("🚀 Gemini Setup Checker")
    print("=" * 50)
    
    all_good = True
    
    # Check .env file
    if not check_env_file():
        all_good = False
    
    # Check dependencies
    if not check_dependencies():
        all_good = False
    
    # Create data directory
    create_data_directory()
    
    # Test Gemini connection
    if all_good and not test_gemini_connection():
        all_good = False
    
    print("\n" + "=" * 50)
    if all_good:
        print("🎉 Setup complete! You can now run the application:")
        print("   python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000")
        print("\nAPI docs will be available at: http://localhost:8000/docs")
    else:
        print("❌ Setup incomplete. Please fix the issues above.")
        print("\nFor detailed setup instructions, see: GEMINI_SETUP_GUIDE.md")

if __name__ == "__main__":
    main()