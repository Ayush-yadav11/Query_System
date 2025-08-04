#!/usr/bin/env python3
"""
Comprehensive test runner for core services unit tests
"""

import subprocess
import sys
import time
from pathlib import Path

def run_test_file(test_file: str, description: str) -> bool:
    """Run a specific test file and return success status"""
    print(f"\n{'='*60}")
    print(f"Running {description}")
    print(f"{'='*60}")
    
    try:
        start_time = time.time()
        result = subprocess.run([
            sys.executable, "-m", "pytest", test_file, "-v", "--tb=short"
        ], capture_output=True, text=True, timeout=300)
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"Duration: {duration:.2f} seconds")
        
        if result.returncode == 0:
            print(f"✅ {description} - PASSED")
            # Print summary of passed tests
            lines = result.stdout.split('\n')
            summary_line = [line for line in lines if 'passed' in line and 'warning' in line]
            if summary_line:
                print(f"   {summary_line[-1]}")
            return True
        else:
            print(f"❌ {description} - FAILED")
            print("STDOUT:")
            print(result.stdout)
            print("STDERR:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} - TIMEOUT (>300s)")
        return False
    except Exception as e:
        print(f"💥 {description} - ERROR: {str(e)}")
        return False

def main():
    """Run all core service tests"""
    print("🧪 Running Comprehensive Core Services Unit Tests")
    print("=" * 60)
    
    test_files = [
        ("test_document_processor_comprehensive.py", "Document Processor Tests"),
        ("test_embedding_service_comprehensive.py", "Embedding Service Tests"),
        ("test_llm_service_comprehensive.py", "LLM Service Tests"),
        ("test_vector_database_comprehensive.py", "Vector Database Tests"),
    ]
    
    results = []
    total_start_time = time.time()
    
    for test_file, description in test_files:
        if Path(test_file).exists():
            success = run_test_file(test_file, description)
            results.append((description, success))
        else:
            print(f"⚠️  {test_file} not found - SKIPPED")
            results.append((description, False))
    
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    # Print final summary
    print(f"\n{'='*60}")
    print("📊 FINAL TEST SUMMARY")
    print(f"{'='*60}")
    
    passed_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    for description, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{description:<40} {status}")
    
    print(f"\nTotal Duration: {total_duration:.2f} seconds")
    print(f"Tests Passed: {passed_count}/{total_count}")
    
    if passed_count == total_count:
        print("🎉 ALL TESTS PASSED!")
        return 0
    else:
        print(f"💔 {total_count - passed_count} TEST(S) FAILED")
        return 1

if __name__ == "__main__":
    sys.exit(main())