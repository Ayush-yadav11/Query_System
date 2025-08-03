"""
Comprehensive monitoring and metrics collection system
"""

import time
import asyncio
import psutil
import threading
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum

from .logging import logger, performance_logger
from .config import settings

class MetricType(Enum):
    """Types of metrics"""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    TIMER = "timer"

@dataclass
class MetricValue:
    """Individual metric value"""
    value: float
    timestamp: float
    labels: Dict[str, str] = field(default_factory=dict)

@dataclass
class HealthCheckResult:
    """Result of a health check"""
    name: str
    status: str  # "healthy", "degraded", "unhealthy"
    message: str
    response_time: float
    timestamp: float
    details: Dict[str, Any] = field(default_factory=dict)

class MetricsCollector:
    """Collects and stores application metrics"""
    
    def __init__(self, max_history_size: int = 10000):
        self.metrics: Dict[str, List[MetricValue]] = defaultdict(list)
        self.max_history_size = max_history_size
        self._lock = threading.Lock()
        
        # Performance counters
        self.request_count = 0
        self.error_count = 0
        self.total_processing_time = 0.0
        self.active_requests = 0
        
        # Token usage tracking
        self.total_tokens_used = 0
        self.total_cost = 0.0
        self.token_usage_by_operation = defaultdict(int)
        
        # Error tracking
        self.error_counts_by_type = defaultdict(int)
        self.recovery_attempts = defaultdict(int)
        self.circuit_breaker_states = {}
    
    def record_metric(self, name: str, value: float, metric_type: MetricType = MetricType.GAUGE,
                     labels: Optional[Dict[str, str]] = None):
        """Record a metric value"""
        with self._lock:
            metric_value = MetricValue(
                value=value,
                timestamp=time.time(),
                labels=labels or {}
            )
            
            self.metrics[name].append(metric_value)
            
            # Maintain history size limit
            if len(self.metrics[name]) > self.max_history_size:
                self.metrics[name] = self.metrics[name][-self.max_history_size:]
    
    def increment_counter(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        """Increment a counter metric"""
        self.record_metric(name, value, MetricType.COUNTER, labels)
    
    def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None):
        """Set a gauge metric value"""
        self.record_metric(name, value, MetricType.GAUGE, labels)
    
    def record_timer(self, name: str, duration: float, labels: Optional[Dict[str, str]] = None):
        """Record a timer metric"""
        self.record_metric(name, duration, MetricType.TIMER, labels)
    
    def get_metric_summary(self, name: str, time_window: float = 3600) -> Dict[str, Any]:
        """Get summary statistics for a metric within time window"""
        with self._lock:
            if name not in self.metrics:
                return {"count": 0, "avg": 0, "min": 0, "max": 0}
            
            current_time = time.time()
            recent_values = [
                m.value for m in self.metrics[name]
                if current_time - m.timestamp <= time_window
            ]
            
            if not recent_values:
                return {"count": 0, "avg": 0, "min": 0, "max": 0}
            
            return {
                "count": len(recent_values),
                "avg": sum(recent_values) / len(recent_values),
                "min": min(recent_values),
                "max": max(recent_values),
                "sum": sum(recent_values)
            }
    
    def get_all_metrics(self, time_window: float = 3600) -> Dict[str, Dict[str, Any]]:
        """Get summary of all metrics"""
        return {
            name: self.get_metric_summary(name, time_window)
            for name in self.metrics.keys()
        }
    
    def record_request_start(self, request_id: str):
        """Record request start"""
        self.active_requests += 1
        self.request_count += 1
        self.set_gauge("active_requests", self.active_requests)
        self.increment_counter("total_requests")
    
    def record_request_end(self, request_id: str, processing_time: float, success: bool):
        """Record request completion"""
        self.active_requests = max(0, self.active_requests - 1)
        self.total_processing_time += processing_time
        
        self.set_gauge("active_requests", self.active_requests)
        self.record_timer("request_processing_time", processing_time)
        
        if success:
            self.increment_counter("successful_requests")
        else:
            self.increment_counter("failed_requests")
            self.error_count += 1
    
    def record_token_usage(self, operation_type: str, tokens: int, cost: float):
        """Record token usage"""
        self.total_tokens_used += tokens
        self.total_cost += cost
        self.token_usage_by_operation[operation_type] += tokens
        
        self.set_gauge("total_tokens_used", self.total_tokens_used)
        self.set_gauge("total_cost", self.total_cost)
        self.increment_counter("tokens_used", tokens, {"operation": operation_type})
    
    def record_error(self, error_type: str, operation: str):
        """Record error occurrence"""
        self.error_counts_by_type[error_type] += 1
        self.increment_counter("errors", 1, {"type": error_type, "operation": operation})
    
    def record_recovery_attempt(self, operation: str, strategy: str, success: bool):
        """Record error recovery attempt"""
        key = f"{operation}_{strategy}"
        self.recovery_attempts[key] += 1
        
        self.increment_counter("recovery_attempts", 1, {
            "operation": operation,
            "strategy": strategy,
            "success": str(success)
        })

class SystemMonitor:
    """Monitors system resources and health"""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.monitoring_active = False
        self.monitoring_task = None
        self.monitoring_interval = 30  # seconds
    
    async def start_monitoring(self):
        """Start system monitoring"""
        if self.monitoring_active:
            return
        
        self.monitoring_active = True
        self.monitoring_task = asyncio.create_task(self._monitoring_loop())
        logger.info("System monitoring started")
    
    async def stop_monitoring(self):
        """Stop system monitoring"""
        self.monitoring_active = False
        if self.monitoring_task:
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError:
                pass
        logger.info("System monitoring stopped")
    
    async def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.monitoring_active:
            try:
                await self._collect_system_metrics()
                await asyncio.sleep(self.monitoring_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in monitoring loop: {str(e)}")
                await asyncio.sleep(self.monitoring_interval)
    
    async def _collect_system_metrics(self):
        """Collect system resource metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            self.metrics_collector.set_gauge("system_cpu_percent", cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            self.metrics_collector.set_gauge("system_memory_percent", memory.percent)
            self.metrics_collector.set_gauge("system_memory_available", memory.available)
            
            # Disk usage
            disk = psutil.disk_usage('/')
            self.metrics_collector.set_gauge("system_disk_percent", disk.percent)
            self.metrics_collector.set_gauge("system_disk_free", disk.free)
            
            # Network I/O
            network = psutil.net_io_counters()
            self.metrics_collector.set_gauge("system_network_bytes_sent", network.bytes_sent)
            self.metrics_collector.set_gauge("system_network_bytes_recv", network.bytes_recv)
            
            # Process info
            process = psutil.Process()
            self.metrics_collector.set_gauge("process_memory_rss", process.memory_info().rss)
            self.metrics_collector.set_gauge("process_cpu_percent", process.cpu_percent())
            
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {str(e)}")

class HealthChecker:
    """Performs health checks on system components"""
    
    def __init__(self):
        self.health_checks: Dict[str, Callable] = {}
        self.last_results: Dict[str, HealthCheckResult] = {}
    
    def register_health_check(self, name: str, check_func: Callable):
        """Register a health check function"""
        self.health_checks[name] = check_func
        logger.info(f"Registered health check: {name}")
    
    async def run_health_check(self, name: str) -> HealthCheckResult:
        """Run a specific health check"""
        if name not in self.health_checks:
            return HealthCheckResult(
                name=name,
                status="unhealthy",
                message=f"Health check '{name}' not found",
                response_time=0.0,
                timestamp=time.time()
            )
        
        start_time = time.time()
        try:
            check_func = self.health_checks[name]
            if asyncio.iscoroutinefunction(check_func):
                result = await check_func()
            else:
                result = check_func()
            
            response_time = time.time() - start_time
            
            if isinstance(result, dict):
                health_result = HealthCheckResult(
                    name=name,
                    status=result.get("status", "healthy"),
                    message=result.get("message", "OK"),
                    response_time=response_time,
                    timestamp=time.time(),
                    details=result.get("details", {})
                )
            else:
                health_result = HealthCheckResult(
                    name=name,
                    status="healthy" if result else "unhealthy",
                    message="OK" if result else "Check failed",
                    response_time=response_time,
                    timestamp=time.time()
                )
            
            self.last_results[name] = health_result
            return health_result
            
        except Exception as e:
            response_time = time.time() - start_time
            health_result = HealthCheckResult(
                name=name,
                status="unhealthy",
                message=f"Health check failed: {str(e)}",
                response_time=response_time,
                timestamp=time.time(),
                details={"error": str(e)}
            )
            self.last_results[name] = health_result
            return health_result
    
    async def run_all_health_checks(self) -> Dict[str, HealthCheckResult]:
        """Run all registered health checks"""
        results = {}
        
        for name in self.health_checks.keys():
            results[name] = await self.run_health_check(name)
        
        return results
    
    def get_overall_health(self) -> Dict[str, Any]:
        """Get overall system health status"""
        if not self.last_results:
            return {
                "status": "unknown",
                "message": "No health checks have been run",
                "timestamp": time.time()
            }
        
        unhealthy_checks = [
            name for name, result in self.last_results.items()
            if result.status == "unhealthy"
        ]
        
        degraded_checks = [
            name for name, result in self.last_results.items()
            if result.status == "degraded"
        ]
        
        if unhealthy_checks:
            status = "unhealthy"
            message = f"Unhealthy checks: {', '.join(unhealthy_checks)}"
        elif degraded_checks:
            status = "degraded"
            message = f"Degraded checks: {', '.join(degraded_checks)}"
        else:
            status = "healthy"
            message = "All checks passing"
        
        return {
            "status": status,
            "message": message,
            "timestamp": time.time(),
            "checks": {name: result.status for name, result in self.last_results.items()},
            "unhealthy_count": len(unhealthy_checks),
            "degraded_count": len(degraded_checks),
            "healthy_count": len(self.last_results) - len(unhealthy_checks) - len(degraded_checks)
        }

# Global monitoring instances
metrics_collector = MetricsCollector()
system_monitor = SystemMonitor(metrics_collector)
health_checker = HealthChecker()

# Default health checks
async def database_health_check():
    """Check database connectivity"""
    try:
        from .database import engine
        with engine.connect() as conn:
            conn.execute("SELECT 1")
        return {"status": "healthy", "message": "Database connection OK"}
    except Exception as e:
        return {"status": "unhealthy", "message": f"Database connection failed: {str(e)}"}

async def openai_health_check():
    """Check OpenAI API connectivity"""
    try:
        import openai
        openai.api_key = settings.OPENAI_API_KEY
        
        # Simple API call to check connectivity
        response = await openai.Model.alist()
        return {"status": "healthy", "message": "OpenAI API connection OK"}
    except Exception as e:
        return {"status": "unhealthy", "message": f"OpenAI API connection failed: {str(e)}"}

def system_resources_health_check():
    """Check system resource usage"""
    try:
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        status = "healthy"
        issues = []
        
        if cpu_percent > 90:
            status = "degraded"
            issues.append(f"High CPU usage: {cpu_percent}%")
        
        if memory.percent > 90:
            status = "degraded"
            issues.append(f"High memory usage: {memory.percent}%")
        
        if disk.percent > 90:
            status = "degraded"
            issues.append(f"High disk usage: {disk.percent}%")
        
        if cpu_percent > 95 or memory.percent > 95 or disk.percent > 95:
            status = "unhealthy"
        
        message = "System resources OK" if status == "healthy" else "; ".join(issues)
        
        return {
            "status": status,
            "message": message,
            "details": {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "disk_percent": disk.percent
            }
        }
    except Exception as e:
        return {"status": "unhealthy", "message": f"Failed to check system resources: {str(e)}"}

# Register default health checks
health_checker.register_health_check("database", database_health_check)
health_checker.register_health_check("openai_api", openai_health_check)
health_checker.register_health_check("system_resources", system_resources_health_check)