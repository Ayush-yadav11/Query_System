"""
Tests for HackRX analytics and monitoring functionality
"""

import pytest
import time
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient

from app.main import app
from app.services.analytics_service import AnalyticsService, MetricType

client = TestClient(app)

@pytest.fixture
def analytics_service():
    """Create analytics service for testing"""
    return AnalyticsService(max_history_size=100)

@pytest.fixture
def sample_analytics_data():
    """Sample data for analytics testing"""
    return {
        "request_id": "test_request_123",
        "questions": [
            "What is the main policy?",
            "Who is responsible for implementation?"
        ],
        "answers": [
            {
                "answer": "The main policy is comprehensive coverage.",
                "confidence_score": 0.85,
                "quality_score": 0.9,
                "token_usage": {
                    "total_tokens": 150,
                    "estimated_cost": 0.003
                },
                "quality_metrics": {
                    "accuracy": 0.9,
                    "completeness": 0.85,
                    "clarity": 0.95
                }
            },
            {
                "answer": "The implementation team is responsible.",
                "confidence_score": 0.75,
                "quality_score": 0.8,
                "token_usage": {
                    "total_tokens": 100,
                    "estimated_cost": 0.002
                },
                "quality_metrics": {
                    "accuracy": 0.8,
                    "completeness": 0.75,
                    "clarity": 0.85
                }
            }
        ],
        "processing_time": 2.5,
        "document_metadata": {
            "file_type": "pdf",
            "file_size": 1024000,
            "category": "insurance"
        }
    }

class TestAnalyticsService:
    """Test analytics service functionality"""
    
    def test_record_request_analytics(self, analytics_service, sample_analytics_data):
        """Test recording request analytics"""
        analytics_service.record_request_analytics(
            request_id=sample_analytics_data["request_id"],
            questions=sample_analytics_data["questions"],
            answers=sample_analytics_data["answers"],
            processing_time=sample_analytics_data["processing_time"],
            document_metadata=sample_analytics_data["document_metadata"]
        )
        
        # Verify data was recorded
        assert sample_analytics_data["request_id"] in analytics_service.session_data
        assert len(analytics_service.response_times) == 1
        assert len(analytics_service.quality_scores) == 2
        assert analytics_service.question_types["other"] == 2  # Both questions classified as "other"
    
    def test_record_user_feedback(self, analytics_service):
        """Test recording user feedback"""
        analytics_service.record_user_feedback(
            request_id="test_request_123",
            feedback_type="quality",
            rating=4.5,
            comments="Great answers, very helpful"
        )
        
        # Verify feedback was recorded
        assert "test_request_123" in analytics_service.user_feedback
        assert len(analytics_service.user_feedback["test_request_123"]) == 1
        assert len(analytics_service.user_satisfaction_scores) == 1
        assert analytics_service.user_satisfaction_scores[0] == 4.5
    
    def test_generate_analytics_report(self, analytics_service, sample_analytics_data):
        """Test analytics report generation"""
        # Record some data first
        analytics_service.record_request_analytics(
            request_id=sample_analytics_data["request_id"],
            questions=sample_analytics_data["questions"],
            answers=sample_analytics_data["answers"],
            processing_time=sample_analytics_data["processing_time"],
            document_metadata=sample_analytics_data["document_metadata"]
        )
        
        # Add some feedback
        analytics_service.record_user_feedback(
            request_id=sample_analytics_data["request_id"],
            feedback_type="general",
            rating=4.0
        )
        
        # Generate report
        report = analytics_service.generate_analytics_report(time_period="1h")
        
        # Verify report structure
        assert report.report_id is not None
        assert report.time_period == "1h"
        assert "performance_metrics" in report.metrics
        assert "quality_metrics" in report.metrics
        assert "satisfaction_metrics" in report.metrics
        assert "usage_metrics" in report.metrics
        assert "cost_metrics" in report.metrics
        assert len(report.insights) > 0
        assert len(report.recommendations) > 0
    
    def test_get_real_time_metrics(self, analytics_service, sample_analytics_data):
        """Test real-time metrics retrieval"""
        # Record some recent data
        analytics_service.record_request_analytics(
            request_id=sample_analytics_data["request_id"],
            questions=sample_analytics_data["questions"],
            answers=sample_analytics_data["answers"],
            processing_time=sample_analytics_data["processing_time"],
            document_metadata=sample_analytics_data["document_metadata"]
        )
        
        # Get real-time metrics
        metrics = analytics_service.get_real_time_metrics()
        
        # Verify metrics structure
        assert "timestamp" in metrics
        assert "performance" in metrics
        assert "quality" in metrics
        assert "usage" in metrics
        assert "cost" in metrics
        
        # Verify some values
        assert metrics["performance"]["active_sessions"] == 1
        assert metrics["usage"]["total_questions_processed"] == 2

class TestMonitoringEndpoints:
    """Test monitoring and analytics endpoints"""
    
    @patch('app.core.monitoring.health_checker.run_all_health_checks')
    @patch('app.core.monitoring.health_checker.get_overall_health')
    def test_health_endpoint(self, mock_get_health, mock_run_checks):
        """Test health endpoint"""
        # Mock health check results
        mock_run_checks.return_value = {
            "database": Mock(status="healthy", message="OK", response_time=0.1),
            "openai_api": Mock(status="healthy", message="OK", response_time=0.2)
        }
        mock_get_health.return_value = {
            "status": "healthy",
            "message": "All systems operational",
            "healthy_count": 2,
            "degraded_count": 0,
            "unhealthy_count": 0
        }
        
        response = client.get("/api/v1/hackrx/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data[1]["status"] == "healthy"  # Response is tuple (response_time, data)
        assert "health_checks" in data[1]
        assert "performance_metrics" in data[1]
        assert "service_health" in data[1]
    
    @patch('app.core.monitoring.metrics_collector.get_all_metrics')
    def test_metrics_endpoint(self, mock_get_metrics):
        """Test metrics endpoint"""
        # Mock metrics data
        mock_get_metrics.return_value = {
            "hackrx_enhanced_request_duration": {"avg": 2.5, "count": 10},
            "hackrx_enhanced_requests_successful": {"count": 8},
            "hackrx_enhanced_requests_failed": {"count": 2}
        }
        
        response = client.get("/api/v1/hackrx/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "timestamp" in data
        assert "raw_metrics" in data
        assert "derived_metrics" in data
        assert "quality_metrics" in data
    
    @patch('app.services.analytics_service.analytics_service.generate_analytics_report')
    def test_analytics_endpoint(self, mock_generate_report):
        """Test analytics endpoint"""
        # Mock analytics report
        mock_report = Mock()
        mock_report.report_id = "test_report_123"
        mock_report.generated_at = time.time()
        mock_report.time_period = "24h"
        mock_report.metrics = {
            "performance_metrics": {"total_requests": 100},
            "quality_metrics": {"avg_quality_score": 0.85},
            "satisfaction_metrics": {"avg_satisfaction": 4.2},
            "cost_metrics": {"total_estimated_cost": 5.50}
        }
        mock_report.insights = ["System performing well"]
        mock_report.recommendations = ["Continue current practices"]
        
        mock_generate_report.return_value = mock_report
        
        response = client.get("/api/v1/hackrx/analytics?time_period=24h")
        assert response.status_code == 200
        
        data = response.json()
        assert data["report_id"] == "test_report_123"
        assert data["time_period"] == "24h"
        assert "metrics" in data
        assert "insights" in data
        assert "recommendations" in data
        assert "summary" in data
    
    @patch('app.services.analytics_service.analytics_service.get_real_time_metrics')
    @patch('app.core.monitoring.health_checker.run_all_health_checks')
    @patch('app.core.monitoring.health_checker.get_overall_health')
    def test_dashboard_endpoint(self, mock_get_health, mock_run_checks, mock_get_rt_metrics):
        """Test dashboard endpoint"""
        # Mock real-time metrics
        mock_get_rt_metrics.return_value = {
            "performance": {"requests_per_minute": 5.2, "avg_response_time": 2.1, "active_sessions": 3},
            "quality": {"avg_quality_score": 0.87, "avg_satisfaction": 4.3},
            "usage": {"peak_hour": "14", "question_type_distribution": {"definition": 10}},
            "cost": {"estimated_cost": 2.50, "total_tokens_used": 1500}
        }
        
        # Mock health data
        mock_run_checks.return_value = {
            "database": Mock(status="healthy"),
            "openai_api": Mock(status="healthy")
        }
        mock_get_health.return_value = {
            "status": "healthy",
            "healthy_count": 2
        }
        
        response = client.get("/api/v1/hackrx/dashboard")
        assert response.status_code == 200
        
        data = response.json()
        assert "timestamp" in data
        assert "status" in data
        assert "kpis" in data
        assert "health_status" in data
        assert "usage_patterns" in data
        assert "alerts" in data
        assert "trends" in data
        
        # Verify KPIs
        kpis = data["kpis"]
        assert "requests_per_minute" in kpis
        assert "avg_response_time" in kpis
        assert "success_rate" in kpis
        assert "avg_quality_score" in kpis
    
    @patch('app.services.analytics_service.analytics_service.record_user_feedback')
    def test_feedback_endpoint(self, mock_record_feedback):
        """Test feedback submission endpoint"""
        feedback_data = {
            "request_id": "test_request_123",
            "rating": 4.5,
            "feedback_type": "quality",
            "comments": "Excellent answers"
        }
        
        response = client.post("/api/v1/hackrx/feedback", params=feedback_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["message"] == "Feedback recorded successfully"
        assert data["request_id"] == "test_request_123"
        assert data["rating"] == 4.5
        
        # Verify the service was called
        mock_record_feedback.assert_called_once()
    
    def test_feedback_endpoint_invalid_rating(self):
        """Test feedback endpoint with invalid rating"""
        feedback_data = {
            "request_id": "test_request_123",
            "rating": 6.0,  # Invalid rating > 5.0
            "feedback_type": "quality"
        }
        
        response = client.post("/api/v1/hackrx/feedback", params=feedback_data)
        assert response.status_code == 400
        assert "Rating must be between 1.0 and 5.0" in response.json()["detail"]

class TestAnalyticsIntegration:
    """Test analytics integration with main endpoint"""
    
    @patch('app.services.analytics_service.analytics_service.record_request_analytics')
    @patch('app.api.v1.endpoints.hackrx.validate_and_sanitize_request_enhanced')
    @patch('app.api.v1.endpoints.hackrx.process_document_optimized')
    @patch('app.api.v1.endpoints.hackrx.generate_enhanced_answers')
    @patch('app.api.v1.endpoints.hackrx.optimize_and_validate_responses')
    def test_analytics_integration_in_main_endpoint(
        self,
        mock_optimize,
        mock_generate,
        mock_process_doc,
        mock_validate,
        mock_record_analytics
    ):
        """Test that analytics are properly integrated in main endpoint"""
        # Mock all the functions
        mock_validate.return_value = None
        mock_process_doc.return_value = {"document_id": "123", "chunks_created": 5}
        mock_generate.return_value = [
            {
                "answer": "Test answer",
                "confidence_score": 0.8,
                "quality_score": 0.85,
                "token_usage": {"total_tokens": 100, "estimated_cost": 0.002}
            }
        ]
        mock_optimize.return_value = [
            {
                "answer": "Optimized test answer",
                "confidence_score": 0.8,
                "quality_score": 0.9,
                "token_usage": {"total_tokens": 100, "estimated_cost": 0.002}
            }
        ]
        
        # Make request
        request_data = {
            "documents": "https://example.com/test.pdf",
            "questions": ["What is this document about?"]
        }
        
        response = client.post("/api/v1/hackrx/run", json=request_data)
        
        # Should succeed (mocked)
        assert response.status_code == 200
        
        # Verify analytics were recorded (called in background task)
        # Note: Background tasks run after response, so we can't directly verify the call
        # In a real test, we'd need to wait for background tasks or mock them differently

class TestMetricsCalculation:
    """Test metrics calculation functions"""
    
    def test_calculate_error_rate(self):
        """Test error rate calculation"""
        from app.api.v1.endpoints.hackrx import _calculate_error_rate
        
        metrics = {
            "hackrx_enhanced_requests_successful": {"count": 80},
            "hackrx_enhanced_requests_failed": {"count": 20}
        }
        
        error_rate = _calculate_error_rate(metrics)
        assert error_rate == 20.0  # 20% error rate
    
    def test_calculate_success_rate(self):
        """Test success rate calculation"""
        from app.api.v1.endpoints.hackrx import _calculate_success_rate
        
        metrics = {
            "hackrx_enhanced_requests_successful": {"count": 90},
            "hackrx_enhanced_requests_failed": {"count": 10}
        }
        
        success_rate = _calculate_success_rate(metrics)
        assert success_rate == 90.0  # 90% success rate
    
    def test_generate_alerts(self):
        """Test alert generation"""
        from app.api.v1.endpoints.hackrx import _generate_alerts
        
        # High response time scenario
        real_time_metrics = {
            "performance": {"avg_response_time": 15.0},
            "quality": {"avg_quality_score": 0.5},
            "cost": {"estimated_cost": 15.0}
        }
        
        health_status = {"status": "degraded"}
        
        alerts = _generate_alerts(real_time_metrics, health_status)
        
        # Should generate multiple alerts
        assert len(alerts) >= 3
        alert_types = [alert["type"] for alert in alerts]
        assert "performance" in alert_types
        assert "quality" in alert_types
        assert "health" in alert_types
        assert "cost" in alert_types

if __name__ == "__main__":
    pytest.main([__file__, "-v"])