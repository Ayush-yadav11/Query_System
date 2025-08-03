#!/bin/bash

# Test script for the LLM-Powered Query Retrieval System

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Please run ./setup.sh first."
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

echo "🧪 Running validation tests..."
python test_validation.py

echo ""
echo "🧪 Running pytest tests..."
pytest -v

echo ""
echo "🔍 Running code quality checks..."
echo "Running flake8..."
flake8 app/ --max-line-length=120 --ignore=E203,W503

echo ""
echo "Running black (dry-run)..."
black --check app/

echo ""
echo "✅ All tests and checks completed!"