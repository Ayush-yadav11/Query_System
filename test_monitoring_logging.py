"""
Tests for monitoring and logging functionality
"""

import pytest
import asyncio
import time
import json
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import Dict, Any

from app.core.monitoring import (
    MetricsCollector,
    SystemMonitor,
    HealthChecker,
    HealthCheckResult,
    MetricType
)
from app.core.logging import (
    StructuredFormatter,
    CorrelationFilter,
    PerformanceLogger,
    set_correlation_id,
    get_correlation_id,
    generate_correlation_id
)

class TestMetricsCollector:
    """Test cases for MetricsCollector"""
    
    @pytest.fixture
    def metrics_collector(self):
        """Create a fresh MetricsCollector instance"""
        return MetricsCollector(max_history_size=100)
    
    def test_record_metric(self, metrics_collector):
        """Test basic metric recording"""
        metrics_collector.record_metric("test_metric", 42.0, MetricType.GAUGE)
        
        assert "test_metric" in metrics_collector.metrics
        assert len(metrics_collector.metrics["test_metric"]) == 1
        assert metrics_collector.metrics["test_metric"][0].value == 42.0
    
    def test_increment_counter(self, metrics_collector):
        """Test counter increment"""
        metrics_collector.increment_counter("test_counter", 5.0)
        metrics_collector.increment_counter("test_counter", 3.0)
        
        assert len(metrics_collector.metrics["test_counter"]) == 2
        assert metrics_collector.metrics["test_counter"][0].value == 5.0
        assert metrics_collector.metrics["test_counter"][1].value == 3.0
    
    def test_set_gauge(self, metrics_collector):
        """Test gauge setting"""
        metrics_collector.set_gauge("test_gauge", 100.0, {"label": "test"})
        
        metric = metrics_collector.metrics["test_gauge"][0]
        assert metric.value == 100.0
        assert metric.labels == {"label": "test"}
    
    def test_record_timer(self, metrics_collector):
        """Test timer recording"""
        metrics_collector.record_timer("test_timer", 1.5)
        
        assert metrics_collector.metrics["test_timer"][0].value == 1.5
    
    def test_get_metric_summary(self, metrics_collector):
        """Test metric summary calculation"""
        # Record some test data
        for i in range(5):
            metrics_collector.record_metric("test_summary", float(i + 1))
        
        summary = metrics_collector.get_metric_summary("test_summary")
        
        assert summary["count"] == 5
        assert summary["avg"] == 3.0  # (1+2+3+4+5)/5
        assert summary["min"] == 1.0
        assert summary["max"] == 5.0
        assert summary["sum"] == 15.0
    
    def test_get_metric_summary_empty(self, metrics_collector):
        """Test metric summary for non-existent metric"""
        summary = metrics_collector.get_metric_summary("nonexistent")
        
        assert summary["count"] == 0
        assert summary["avg"] == 0
        assert summary["min"] == 0
        assert summary["max"] == 0
    
    def test_record_request_lifecycle(self, metrics_collector):
        """Test request lifecycle recording"""
        request_id = "test_request_123"
        
        # Start request
        metrics_collector.record_request_start(request_id)
        assert metrics_collector.active_requests == 1
        assert metrics_collector.request_count == 1
        
        # End request successfully
        metrics_collector.record_request_end(request_id, 1.5, True)
        assert metrics_collector.active_requests == 0
        assert metrics_collector.total_processing_time == 1.5
    
    def test_record_token_usage(self, metrics_collector):
        """Test token usage recording"""
        metrics_collector.record_token_usage("embedding", 1000, 0.002)
        
        assert metrics_collector.total_tokens_used == 1000
        assert metrics_collector.total_cost == 0.002
        assert metrics_collector.token_usage_by_operation["embedding"] == 1000
    
    def test_record_error(self, metrics_collector):
        """Test error recording"""
        metrics_collector.record_error("network_error", "api_call")
        
        assert metrics_collector.error_counts_by_type["network_error"] == 1
    
    def test_record_recovery_attempt(self, metrics_collector):
        """Test recovery attempt recording"""
        metrics_collector.record_recovery_attempt("api_call", "retry", True)
        
        key = "api_call_retry"
        assert metrics_collector.recovery_attempts[key] == 1
    
    def test_history_size_limit(self, metrics_collector):
        """Test that history size is limited"""
        # Record more metrics than the limit
        for i in range(150):
            metrics_collector.record_metric("test_limit", float(i))
        
        # Should be limited to max_history_size (100)
        assert len(metrics_collector.metrics["test_limit"]) == 100
        # Should keep the most recent values
        assert metrics_collector.metrics["test_limit"][-1].value == 149.0

class TestSystemMonitor:
    """Test cases for SystemMonitor"""
    
    @pytest.fixture
    def system_monitor(self):
        """Create a SystemMonitor instance"""
        metrics_collector = MetricsCollector()
        return SystemMonitor(metrics_collector)
    
    @pytest.mark.asyncio
    async def test_start_stop_monitoring(self, system_monitor):
        """Test starting and stopping monitoring"""
        assert not system_monitor.monitoring_active
        
        await system_monitor.start_monitoring()
        assert system_monitor.monitoring_active
        assert system_monitor.monitoring_task is not None
        
        await system_monitor.stop_monitoring()
        assert not system_monitor.monitoring_active
    
    @pytest.mark.asyncio
    async def test_collect_system_metrics(self, system_monitor):
        """Test system metrics collection"""
        with patch('psutil.cpu_percent', return_value=25.0), \
             patch('psutil.virtual_memory') as mock_memory, \
             patch('psutil.disk_usage') as mock_disk, \
             patch('psutil.net_io_counters') as mock_network, \
             patch('psutil.Process') as mock_process:
            
            # Mock system info
            mock_memory.return_value = Mock(percent=60.0, available=4000000000)
            mock_disk.return_value = Mock(percent=45.0, free=100000000000)
            mock_network.return_value = Mock(bytes_sent=1000000, bytes_recv=2000000)
            
            mock_process_instance = Mock()
            mock_process_instance.memory_info.return_value = Mock(rss=500000000)
            mock_process_instance.cpu_percent.return_value = 15.0
            mock_process.return_value = mock_process_instance
            
            await system_monitor._collect_system_metrics()
            
            # Check that metrics were recorded
            metrics = system_monitor.metrics_collector.metrics
            assert "system_cpu_percent" in metrics
            assert "system_memory_percent" in metrics
            assert "system_disk_percent" in metrics
            assert "process_memory_rss" in metrics

class TestHealthChecker:
    """Test cases for HealthChecker"""
    
    @pytest.fixture
    def health_checker(self):
        """Create a HealthChecker instance"""
        return HealthChecker()
    
    def test_register_health_check(self, health_checker):
        """Test health check registration"""
        def dummy_check():
            return True
        
        health_checker.register_health_check("test_check", dummy_check)
        assert "test_check" in health_checker.health_checks
    
    @pytest.mark.asyncio
    async def test_run_health_check_success(self, health_checker):
        """Test successful health check"""
        def healthy_check():
            return {"status": "healthy", "message": "All good"}
        
        health_checker.register_health_check("test_check", healthy_check)
        result = await health_checker.run_health_check("test_check")
        
        assert isinstance(result, HealthCheckResult)
        assert result.name == "test_check"
        assert result.status == "healthy"
        assert result.message == "All good"
        assert result.response_time > 0
    
    @pytest.mark.asyncio
    async def test_run_health_check_failure(self, health_checker):
        """Test failed health check"""
        def failing_check():
            raise Exception("Check failed")
        
        health_checker.register_health_check("failing_check", failing_check)
        result = await health_checker.run_health_check("failing_check")
        
        assert result.status == "unhealthy"
        assert "Check failed" in result.message
    
    @pytest.mark.asyncio
    async def test_run_health_check_async(self, health_checker):
        """Test async health check"""
        async def async_check():
            await asyncio.sleep(0.01)
            return True
        
        health_checker.register_health_check("async_check", async_check)
        result = await health_checker.run_health_check("async_check")
        
        assert result.status == "healthy"
        assert result.response_time > 0.01
    
    @pytest.mark.asyncio
    async def test_run_all_health_checks(self, health_checker):
        """Test running all health checks"""
        def check1():
            return True
        
        def check2():
            return {"status": "degraded", "message": "Slow response"}
        
        health_checker.register_health_check("check1", check1)
        health_checker.register_health_check("check2", check2)
        
        results = await health_checker.run_all_health_checks()
        
        assert len(results) == 2
        assert "check1" in results
        assert "check2" in results
        assert results["check1"].status == "healthy"
        assert results["check2"].status == "degraded"
    
    def test_get_overall_health_healthy(self, health_checker):
        """Test overall health when all checks are healthy"""
        health_checker.last_results = {
            "check1": HealthCheckResult("check1", "healthy", "OK", 0.1, time.time()),
            "check2": HealthCheckResult("check2", "healthy", "OK", 0.2, time.time())
        }
        
        overall = health_checker.get_overall_health()
        
        assert overall["status"] == "healthy"
        assert overall["healthy_count"] == 2
        assert overall["unhealthy_count"] == 0
        assert overall["degraded_count"] == 0
    
    def test_get_overall_health_degraded(self, health_checker):
        """Test overall health when some checks are degraded"""
        health_checker.last_results = {
            "check1": HealthCheckResult("check1", "healthy", "OK", 0.1, time.time()),
            "check2": HealthCheckResult("check2", "degraded", "Slow", 0.5, time.time())
        }
        
        overall = health_checker.get_overall_health()
        
        assert overall["status"] == "degraded"
        assert overall["healthy_count"] == 1
        assert overall["degraded_count"] == 1
        assert overall["unhealthy_count"] == 0
    
    def test_get_overall_health_unhealthy(self, health_checker):
        """Test overall health when some checks are unhealthy"""
        health_checker.last_results = {
            "check1": HealthCheckResult("check1", "healthy", "OK", 0.1, time.time()),
            "check2": HealthCheckResult("check2", "unhealthy", "Failed", 0.0, time.time())
        }
        
        overall = health_checker.get_overall_health()
        
        assert overall["status"] == "unhealthy"
        assert overall["healthy_count"] == 1
        assert overall["unhealthy_count"] == 1
        assert overall["degraded_count"] == 0

class TestStructuredFormatter:
    """Test cases for StructuredFormatter"""
    
    def test_format_basic_log(self):
        """Test basic log formatting"""
        formatter = StructuredFormatter()
        
        # Create a log record
        import logging
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        formatted = formatter.format(record)
        log_data = json.loads(formatted)
        
        assert log_data["level"] == "INFO"
        assert log_data["message"] == "Test message"
        assert log_data["logger"] == "test_logger"
        assert log_data["line"] == 42
        assert "timestamp" in log_data
    
    def test_format_with_correlation_id(self):
        """Test log formatting with correlation ID"""
        formatter = StructuredFormatter()
        
        # Set correlation ID
        set_correlation_id("test-correlation-123")
        
        import logging
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        formatted = formatter.format(record)
        log_data = json.loads(formatted)
        
        assert log_data["correlation_id"] == "test-correlation-123"
    
    def test_format_with_exception(self):
        """Test log formatting with exception"""
        formatter = StructuredFormatter()
        
        import logging
        try:
            raise ValueError("Test exception")
        except ValueError:
            import sys
            exc_info = sys.exc_info()
        
        record = logging.LogRecord(
            name="test_logger",
            level=logging.ERROR,
            pathname="test.py",
            lineno=42,
            msg="Error occurred",
            args=(),
            exc_info=exc_info
        )
        
        formatted = formatter.format(record)
        log_data = json.loads(formatted)
        
        assert log_data["level"] == "ERROR"
        assert "exception" in log_data
        assert "Test exception" in log_data["exception"]

class TestCorrelationFilter:
    """Test cases for CorrelationFilter"""
    
    def test_filter_adds_correlation_id(self):
        """Test that filter adds correlation ID to record"""
        correlation_filter = CorrelationFilter()
        
        # Set correlation ID
        set_correlation_id("test-correlation-456")
        
        import logging
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        result = correlation_filter.filter(record)
        
        assert result is True
        assert hasattr(record, 'correlation_id')
        assert record.correlation_id == "test-correlation-456"

class TestPerformanceLogger:
    """Test cases for PerformanceLogger"""
    
    @pytest.fixture
    def performance_logger(self):
        """Create a PerformanceLogger instance"""
        import logging
        logger = logging.getLogger("test_performance")
        return PerformanceLogger(logger)
    
    def test_log_request_start(self, performance_logger):
        """Test request start logging"""
        with patch.object(performance_logger.logger, 'info') as mock_info:
            performance_logger.log_request_start(
                request_id="req-123",
                endpoint="/api/test",
                method="POST",
                user_agent="test-agent",
                ip_address="127.0.0.1"
            )
            
            mock_info.assert_called_once()
            call_args = mock_info.call_args
            assert "Request started" in call_args[0][0]
            assert call_args[1]["extra"]["event_type"] == "request_start"
            assert call_args[1]["extra"]["request_id"] == "req-123"
    
    def test_log_request_end(self, performance_logger):
        """Test request end logging"""
        with patch.object(performance_logger.logger, 'info') as mock_info:
            performance_logger.log_request_end(
                request_id="req-123",
                status_code=200,
                processing_time=1.5,
                response_size=1024
            )
            
            mock_info.assert_called_once()
            call_args = mock_info.call_args
            assert "Request completed" in call_args[0][0]
            assert call_args[1]["extra"]["event_type"] == "request_end"
            assert call_args[1]["extra"]["status_code"] == 200
            assert call_args[1]["extra"]["processing_time"] == 1.5
    
    def test_log_operation_timing(self, performance_logger):
        """Test operation timing logging"""
        with patch.object(performance_logger.logger, 'info') as mock_info:
            performance_logger.log_operation_timing(
                operation_name="test_operation",
                duration=2.5,
                success=True,
                request_id="req-123",
                additional_metrics={"tokens": 100}
            )
            
            mock_info.assert_called_once()
            call_args = mock_info.call_args
            assert "completed" in call_args[0][0]
            assert call_args[1]["extra"]["operation_name"] == "test_operation"
            assert call_args[1]["extra"]["duration"] == 2.5
            assert call_args[1]["extra"]["success"] is True
            assert call_args[1]["extra"]["tokens"] == 100
    
    def test_log_token_usage(self, performance_logger):
        """Test token usage logging"""
        with patch.object(performance_logger.logger, 'info') as mock_info:
            performance_logger.log_token_usage(
                operation_type="embedding",
                model="text-embedding-ada-002",
                prompt_tokens=100,
                completion_tokens=0,
                total_tokens=100,
                estimated_cost=0.0001,
                request_id="req-123"
            )
            
            mock_info.assert_called_once()
            call_args = mock_info.call_args
            assert "Token usage" in call_args[0][0]
            assert call_args[1]["extra"]["event_type"] == "token_usage"
            assert call_args[1]["extra"]["total_tokens"] == 100
            assert call_args[1]["extra"]["estimated_cost"] == 0.0001
    
    def test_log_error_recovery(self, performance_logger):
        """Test error recovery logging"""
        with patch.object(performance_logger.logger, 'warning') as mock_warning:
            performance_logger.log_error_recovery(
                operation_name="api_call",
                error_type="network_error",
                recovery_strategy="retry_with_backoff",
                attempts=3,
                success=True,
                request_id="req-123"
            )
            
            mock_warning.assert_called_once()
            call_args = mock_warning.call_args
            assert "Error recovery" in call_args[0][0]
            assert call_args[1]["extra"]["event_type"] == "error_recovery"
            assert call_args[1]["extra"]["attempts"] == 3
            assert call_args[1]["extra"]["success"] is True

class TestCorrelationIdFunctions:
    """Test cases for correlation ID functions"""
    
    def test_generate_correlation_id(self):
        """Test correlation ID generation"""
        corr_id = generate_correlation_id()
        
        assert isinstance(corr_id, str)
        assert len(corr_id) > 0
        
        # Should generate unique IDs
        corr_id2 = generate_correlation_id()
        assert corr_id != corr_id2
    
    def test_set_get_correlation_id(self):
        """Test setting and getting correlation ID"""
        test_id = "test-correlation-789"
        
        set_correlation_id(test_id)
        retrieved_id = get_correlation_id()
        
        assert retrieved_id == test_id
    
    def test_correlation_id_context_isolation(self):
        """Test that correlation IDs are isolated per context"""
        import asyncio
        
        async def task1():
            set_correlation_id("task1-id")
            await asyncio.sleep(0.01)
            return get_correlation_id()
        
        async def task2():
            set_correlation_id("task2-id")
            await asyncio.sleep(0.01)
            return get_correlation_id()
        
        async def test_isolation():
            results = await asyncio.gather(task1(), task2())
            return results
        
        results = asyncio.run(test_isolation())
        assert results[0] == "task1-id"
        assert results[1] == "task2-id"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])