#!/usr/bin/env python3
"""
Comprehensive test runner for all HackRX endpoint tests
"""

import subprocess
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple

class TestSuite:
    """Represents a test suite with metadata"""
    
    def __init__(self, name: str, file_path: str, description: str, 
                 category: str, estimated_time: int = 60):
        self.name = name
        self.file_path = file_path
        self.description = description
        self.category = category
        self.estimated_time = estimated_time  # seconds
        self.result = None
        self.duration = 0
        self.output = ""
        self.error_output = ""

class ComprehensiveTestRunner:
    """Comprehensive test runner for all test suites"""
    
    def __init__(self):
        self.test_suites = self._define_test_suites()
        self.results = {}
        self.total_start_time = None
        self.total_end_time = None
    
    def _define_test_suites(self) -> List[TestSuite]:
        """Define all test suites"""
        return [
            # Unit Tests
            TestSuite(
                name="Document Processor Unit Tests",
                file_path="test_document_processor_comprehensive.py",
                description="Comprehensive unit tests for document processing service",
                category="unit",
                estimated_time=45
            ),
            TestSuite(
                name="Embedding Service Unit Tests", 
                file_path="test_embedding_service_comprehensive.py",
                description="Comprehensive unit tests for embedding service",
                category="unit",
                estimated_time=60
            ),
            TestSuite(
                name="LLM Service Unit Tests",
                file_path="test_llm_service_comprehensive.py", 
                description="Comprehensive unit tests for LLM service",
                category="unit",
                estimated_time=50
            ),
            TestSuite(
                name="Vector Database Unit Tests",
                file_path="test_vector_database_comprehensive.py",
                description="Comprehensive unit tests for vector database service", 
                category="unit",
                estimated_time=40
            ),
            
            # Integration Tests
            TestSuite(
                name="End-to-End Integration Tests",
                file_path="test_integration_comprehensive.py",
                description="Complete pipeline integration tests with sample documents",
                category="integration", 
                estimated_time=120
            ),
            
            # Performance Tests
            TestSuite(
                name="Performance Benchmarks",
                file_path="test_performance_benchmarks.py",
                description="Performance benchmarking tests for all services",
                category="performance",
                estimated_time=180
            ),
            TestSuite(
                name="Load Testing",
                file_path="test_load_testing.py", 
                description="Load testing for concurrent request handling",
                category="load",
                estimated_time=150
            ),
            
            # Existing Enhanced Tests
            TestSuite(
                name="Enhanced Metadata Integration",
                file_path="test_enhanced_metadata_integration.py",
                description="Enhanced metadata extraction integration tests",
                category="integration",
                estimated_time=30
            ),
            TestSuite(
                name="Hybrid Similarity Scoring",
                file_path="test_hybrid_similarity_scoring.py", 
                description="Hybrid similarity scoring tests",
                category="unit",
                estimated_time=25
            ),
            TestSuite(
                name="Error Recovery",
                file_path="test_error_recovery.py",
                description="Error handling and recovery mechanism tests", 
                category="integration",
                estimated_time=35
            ),
            TestSuite(
                name="Smart Chunking",
                file_path="test_smart_chunking.py",
                description="Smart text chunking strategy tests",
                category="unit", 
                estimated_time=30
            ),
            TestSuite(
                name="Caching Integration",
                file_path="test_caching.py",
                description="Caching mechanism tests",
                category="integration",
                estimated_time=40
            ),
            TestSuite(
                name="LLM Integration",
                file_path="test_llm_integration.py",
                description="LLM service integration tests",
                category="integration",
                estimated_time=35
            ),
            TestSuite(
                name="Parallel Processing",
                file_path="test_parallel_processing.py",
                description="Parallel processing capability tests",
                category="performance",
                estimated_time=45
            )
        ]
    
    def run_test_suite(self, test_suite: TestSuite) -> bool:
        """Run a single test suite"""
        if not Path(test_suite.file_path).exists():
            test_suite.result = "SKIPPED"
            test_suite.output = f"Test file {test_suite.file_path} not found"
            return False
        
        print(f"\n{'='*80}")
        print(f"🧪 Running: {test_suite.name}")
        print(f"📁 File: {test_suite.file_path}")
        print(f"📝 Description: {test_suite.description}")
        print(f"⏱️  Estimated time: {test_suite.estimated_time}s")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            # Run pytest with appropriate flags
            cmd = [
                sys.executable, "-m", "pytest", 
                test_suite.file_path,
                "-v",
                "--tb=short",
                "--disable-warnings"
            ]
            
            # Add specific flags for different test types
            if test_suite.category in ["performance", "load"]:
                cmd.extend(["-s", "--timeout=300"])  # Allow output and longer timeout
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=test_suite.estimated_time + 60  # Add buffer time
            )
            
            test_suite.duration = time.time() - start_time
            test_suite.output = result.stdout
            test_suite.error_output = result.stderr
            
            if result.returncode == 0:
                test_suite.result = "PASSED"
                print(f"✅ {test_suite.name} - PASSED ({test_suite.duration:.1f}s)")
                return True
            else:
                test_suite.result = "FAILED"
                print(f"❌ {test_suite.name} - FAILED ({test_suite.duration:.1f}s)")
                print(f"STDOUT: {result.stdout[-500:]}")  # Last 500 chars
                print(f"STDERR: {result.stderr[-500:]}")  # Last 500 chars
                return False
                
        except subprocess.TimeoutExpired:
            test_suite.duration = time.time() - start_time
            test_suite.result = "TIMEOUT"
            test_suite.output = f"Test timed out after {test_suite.estimated_time + 60}s"
            print(f"⏰ {test_suite.name} - TIMEOUT ({test_suite.duration:.1f}s)")
            return False
            
        except Exception as e:
            test_suite.duration = time.time() - start_time
            test_suite.result = "ERROR"
            test_suite.output = f"Error running test: {str(e)}"
            print(f"💥 {test_suite.name} - ERROR: {str(e)}")
            return False
    
    def run_category(self, category: str) -> Dict[str, Any]:
        """Run all tests in a specific category"""
        category_suites = [suite for suite in self.test_suites if suite.category == category]
        
        if not category_suites:
            return {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
        
        print(f"\n🏷️  Running {category.upper()} tests ({len(category_suites)} suites)")
        
        results = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "timeout": 0, "error": 0}
        
        for suite in category_suites:
            success = self.run_test_suite(suite)
            results["total"] += 1
            
            if suite.result == "PASSED":
                results["passed"] += 1
            elif suite.result == "FAILED":
                results["failed"] += 1
            elif suite.result == "SKIPPED":
                results["skipped"] += 1
            elif suite.result == "TIMEOUT":
                results["timeout"] += 1
            elif suite.result == "ERROR":
                results["error"] += 1
        
        return results
    
    def run_all_tests(self, categories: List[str] = None) -> Dict[str, Any]:
        """Run all tests or specific categories"""
        if categories is None:
            categories = ["unit", "integration", "performance", "load"]
        
        print("🚀 Starting Comprehensive Test Suite")
        print(f"📊 Categories to run: {', '.join(categories)}")
        
        total_estimated_time = sum(
            suite.estimated_time 
            for suite in self.test_suites 
            if suite.category in categories
        )
        print(f"⏱️  Estimated total time: {total_estimated_time // 60}m {total_estimated_time % 60}s")
        
        self.total_start_time = time.time()
        
        category_results = {}
        
        for category in categories:
            category_results[category] = self.run_category(category)
        
        self.total_end_time = time.time()
        
        return self._generate_final_report(category_results)
    
    def _generate_final_report(self, category_results: Dict[str, Dict]) -> Dict[str, Any]:
        """Generate comprehensive final report"""
        total_duration = self.total_end_time - self.total_start_time
        
        # Aggregate results
        total_stats = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "timeout": 0, "error": 0}
        for category_result in category_results.values():
            for key in total_stats:
                total_stats[key] += category_result.get(key, 0)
        
        # Calculate success rate
        success_rate = total_stats["passed"] / total_stats["total"] if total_stats["total"] > 0 else 0
        
        # Print comprehensive report
        print(f"\n{'='*80}")
        print("📊 COMPREHENSIVE TEST SUITE RESULTS")
        print(f"{'='*80}")
        print(f"⏱️  Total Duration: {total_duration // 60:.0f}m {total_duration % 60:.1f}s")
        print(f"📈 Overall Success Rate: {success_rate:.1%}")
        print(f"📊 Total Tests: {total_stats['total']}")
        print(f"✅ Passed: {total_stats['passed']}")
        print(f"❌ Failed: {total_stats['failed']}")
        print(f"⏭️  Skipped: {total_stats['skipped']}")
        print(f"⏰ Timeout: {total_stats['timeout']}")
        print(f"💥 Error: {total_stats['error']}")
        
        print(f"\n📋 RESULTS BY CATEGORY:")
        for category, results in category_results.items():
            if results["total"] > 0:
                cat_success_rate = results["passed"] / results["total"]
                print(f"  {category.upper():<12}: {results['passed']}/{results['total']} "
                      f"({cat_success_rate:.1%}) - "
                      f"✅{results['passed']} ❌{results['failed']} "
                      f"⏭️{results['skipped']} ⏰{results['timeout']} 💥{results['error']}")
        
        print(f"\n📝 DETAILED RESULTS:")
        for suite in self.test_suites:
            if suite.result:
                status_emoji = {
                    "PASSED": "✅",
                    "FAILED": "❌", 
                    "SKIPPED": "⏭️",
                    "TIMEOUT": "⏰",
                    "ERROR": "💥"
                }.get(suite.result, "❓")
                
                print(f"  {status_emoji} {suite.name:<40} "
                      f"{suite.result:<8} ({suite.duration:.1f}s)")
        
        # Generate recommendations
        recommendations = self._generate_recommendations(total_stats, category_results)
        if recommendations:
            print(f"\n💡 RECOMMENDATIONS:")
            for rec in recommendations:
                print(f"  • {rec}")
        
        # Final status
        if success_rate >= 0.95:
            print(f"\n🎉 EXCELLENT! Test suite passed with {success_rate:.1%} success rate")
            final_status = "EXCELLENT"
        elif success_rate >= 0.85:
            print(f"\n👍 GOOD! Test suite passed with {success_rate:.1%} success rate")
            final_status = "GOOD"
        elif success_rate >= 0.70:
            print(f"\n⚠️  ACCEPTABLE! Test suite passed with {success_rate:.1%} success rate")
            final_status = "ACCEPTABLE"
        else:
            print(f"\n🚨 NEEDS ATTENTION! Test suite has low success rate: {success_rate:.1%}")
            final_status = "NEEDS_ATTENTION"
        
        return {
            "final_status": final_status,
            "success_rate": success_rate,
            "total_duration": total_duration,
            "total_stats": total_stats,
            "category_results": category_results,
            "recommendations": recommendations,
            "detailed_results": [
                {
                    "name": suite.name,
                    "result": suite.result,
                    "duration": suite.duration,
                    "category": suite.category
                }
                for suite in self.test_suites if suite.result
            ]
        }
    
    def _generate_recommendations(self, total_stats: Dict, category_results: Dict) -> List[str]:
        """Generate recommendations based on test results"""
        recommendations = []
        
        if total_stats["failed"] > 0:
            recommendations.append(f"Fix {total_stats['failed']} failing tests before deployment")
        
        if total_stats["timeout"] > 0:
            recommendations.append(f"Investigate {total_stats['timeout']} tests that timed out - may indicate performance issues")
        
        if total_stats["error"] > 0:
            recommendations.append(f"Fix {total_stats['error']} tests with errors - may indicate setup or configuration issues")
        
        # Category-specific recommendations
        for category, results in category_results.items():
            if results["total"] > 0:
                success_rate = results["passed"] / results["total"]
                if success_rate < 0.8:
                    recommendations.append(f"Focus on improving {category} tests (only {success_rate:.1%} success rate)")
        
        if total_stats["skipped"] > total_stats["total"] * 0.2:
            recommendations.append("High number of skipped tests - ensure all test files are present and properly configured")
        
        return recommendations
    
    def save_results_json(self, results: Dict, filename: str = "test_results.json"):
        """Save results to JSON file"""
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"📄 Results saved to {filename}")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Comprehensive Test Runner for HackRX Endpoint")
    parser.add_argument(
        "--categories", 
        nargs="+", 
        choices=["unit", "integration", "performance", "load"],
        default=["unit", "integration"],
        help="Test categories to run (default: unit integration)"
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save results to JSON file"
    )
    parser.add_argument(
        "--quick",
        action="store_true", 
        help="Run only unit and integration tests (skip performance/load)"
    )
    
    args = parser.parse_args()
    
    if args.quick:
        categories = ["unit", "integration"]
    else:
        categories = args.categories
    
    runner = ComprehensiveTestRunner()
    results = runner.run_all_tests(categories)
    
    if args.save_results:
        runner.save_results_json(results)
    
    # Exit with appropriate code
    if results["success_rate"] >= 0.85:
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())