#!/usr/bin/env python3
"""
Simple test runner for the core test suite
"""

import subprocess
import sys
from pathlib import Path

# Core test files in order of importance
CORE_TESTS = [
    "test_document_processor_comprehensive.py",
    "test_embedding_service_comprehensive.py", 
    "test_vector_database_comprehensive.py",
    "test_llm_service_comprehensive.py",
    "test_caching.py",
    "test_validation.py",
    "test_error_recovery.py",
    "test_parallel_processing.py",
    "test_hackrx_endpoint_integration.py",
    "test_integration_comprehensive.py"
]

def run_test(test_file: str) -> bool:
    """Run a single test file"""
    print(f"\n{'='*60}")
    print(f"Running: {test_file}")
    print('='*60)
    
    try:
        result = subprocess.run([
            sys.executable, "-m", "pytest", test_file, "-v"
        ], capture_output=False, text=True)
        
        success = result.returncode == 0
        print(f"✅ {test_file} - PASSED" if success else f"❌ {test_file} - FAILED")
        return success
        
    except Exception as e:
        print(f"❌ {test_file} - ERROR: {e}")
        return False

def main():
    """Run all core tests"""
    print("🚀 Starting Core Test Suite")
    print(f"Running {len(CORE_TESTS)} test files...")
    
    results = {}
    for test_file in CORE_TESTS:
        if Path(test_file).exists():
            results[test_file] = run_test(test_file)
        else:
            print(f"⚠️  {test_file} - SKIPPED (file not found)")
            results[test_file] = None
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print('='*60)
    
    passed = sum(1 for r in results.values() if r is True)
    failed = sum(1 for r in results.values() if r is False)
    skipped = sum(1 for r in results.values() if r is None)
    
    for test_file, result in results.items():
        status = "✅ PASSED" if result is True else "❌ FAILED" if result is False else "⚠️  SKIPPED"
        print(f"{status} - {test_file}")
    
    print(f"\nResults: {passed} passed, {failed} failed, {skipped} skipped")
    
    if failed > 0:
        sys.exit(1)
    else:
        print("🎉 All tests passed!")

if __name__ == "__main__":
    main()