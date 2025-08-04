"""
Health check and monitoring endpoints
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any, Optional
import time

from app.core.monitoring import health_checker, metrics_collector, system_monitor
from app.core.logging import logger
from app.models.schemas import HealthResponse

router = APIRouter()

@router.get("/health", response_model=Dict[str, Any])
async def get_health_status():
    """
    Get overall system health status
    
    Returns comprehensive health information including:
    - Overall status (healthy/degraded/unhealthy)
    - Individual component health checks
    - System resource usage
    - Recent error rates
    """
    try:
        # Run all health checks
        health_results = await health_checker.run_all_health_checks()
        overall_health = health_checker.get_overall_health()
        
        # Get recent metrics
        metrics_summary = metrics_collector.get_all_metrics(time_window=300)  # Last 5 minutes
        
        # Calculate error rate
        total_requests = metrics_summary.get("total_requests", {}).get("sum", 0)
        failed_requests = metrics_summary.get("failed_requests", {}).get("sum", 0)
        error_rate = (failed_requests / total_requests * 100) if total_requests > 0 else 0
        
        response = {
            "status": overall_health["status"],
            "message": overall_health["message"],
            "timestamp": overall_health["timestamp"],
            "version": "1.0.0",
            "uptime": time.time() - system_monitor.metrics_collector.request_count,  # Approximate
            "health_checks": {
                name: {
                    "status": result.status,
                    "message": result.message,
                    "response_time": result.response_time,
                    "details": result.details
                }
                for name, result in health_results.items()
            },
            "metrics": {
                "active_requests": metrics_collector.active_requests,
                "total_requests": total_requests,
                "error_rate": round(error_rate, 2),
                "avg_response_time": metrics_summary.get("request_processing_time", {}).get("avg", 0),
                "total_tokens_used": metrics_collector.total_tokens_used,
                "total_cost": round(metrics_collector.total_cost, 4)
            }
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "status": "unhealthy",
                "message": f"Health check system failure: {str(e)}",
                "timestamp": time.time()
            }
        )

@router.get("/health/{component}")
async def get_component_health(component: str):
    """
    Get health status for a specific component
    
    Args:
        component: Name of the component to check (database, openai_api, system_resources)
    """
    try:
        result = await health_checker.run_health_check(component)
        
        return {
            "component": component,
            "status": result.status,
            "message": result.message,
            "response_time": result.response_time,
            "timestamp": result.timestamp,
            "details": result.details
        }
        
    except Exception as e:
        logger.error(f"Component health check failed for {component}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "component": component,
                "status": "unhealthy",
                "message": f"Health check failed: {str(e)}",
                "timestamp": time.time()
            }
        )

@router.get("/metrics")
async def get_metrics(time_window: Optional[int] = 3600):
    """
    Get application metrics
    
    Args:
        time_window: Time window in seconds for metrics aggregation (default: 1 hour)
    """
    try:
        metrics_summary = metrics_collector.get_all_metrics(time_window=time_window)
        
        # Add additional computed metrics
        total_requests = metrics_summary.get("total_requests", {}).get("sum", 0)
        failed_requests = metrics_summary.get("failed_requests", {}).get("sum", 0)
        successful_requests = metrics_summary.get("successful_requests", {}).get("sum", 0)
        
        error_rate = (failed_requests / total_requests * 100) if total_requests > 0 else 0
        success_rate = (successful_requests / total_requests * 100) if total_requests > 0 else 0
        
        response = {
            "time_window": time_window,
            "timestamp": time.time(),
            "request_metrics": {
                "total_requests": total_requests,
                "successful_requests": successful_requests,
                "failed_requests": failed_requests,
                "active_requests": metrics_collector.active_requests,
                "success_rate": round(success_rate, 2),
                "error_rate": round(error_rate, 2),
                "avg_response_time": metrics_summary.get("request_processing_time", {}).get("avg", 0),
                "min_response_time": metrics_summary.get("request_processing_time", {}).get("min", 0),
                "max_response_time": metrics_summary.get("request_processing_time", {}).get("max", 0)
            },
            "token_metrics": {
                "total_tokens_used": metrics_collector.total_tokens_used,
                "total_cost": round(metrics_collector.total_cost, 4),
                "tokens_by_operation": dict(metrics_collector.token_usage_by_operation)
            },
            "error_metrics": {
                "total_errors": metrics_collector.error_count,
                "errors_by_type": dict(metrics_collector.error_counts_by_type),
                "recovery_attempts": dict(metrics_collector.recovery_attempts)
            },
            "system_metrics": {
                name: summary for name, summary in metrics_summary.items()
                if name.startswith("system_") or name.startswith("process_")
            },
            "raw_metrics": metrics_summary
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Metrics collection failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to collect metrics",
                "message": str(e),
                "timestamp": time.time()
            }
        )

@router.get("/metrics/{metric_name}")
async def get_specific_metric(metric_name: str, time_window: Optional[int] = 3600):
    """
    Get details for a specific metric
    
    Args:
        metric_name: Name of the metric to retrieve
        time_window: Time window in seconds for metrics aggregation
    """
    try:
        metric_summary = metrics_collector.get_metric_summary(metric_name, time_window)
        
        if metric_summary["count"] == 0:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "Metric not found",
                    "metric_name": metric_name,
                    "available_metrics": list(metrics_collector.metrics.keys())
                }
            )
        
        return {
            "metric_name": metric_name,
            "time_window": time_window,
            "timestamp": time.time(),
            "summary": metric_summary
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get metric {metric_name}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to retrieve metric",
                "metric_name": metric_name,
                "message": str(e)
            }
        )

@router.post("/health/refresh")
async def refresh_health_checks():
    """
    Manually trigger a refresh of all health checks
    """
    try:
        health_results = await health_checker.run_all_health_checks()
        overall_health = health_checker.get_overall_health()
        
        return {
            "message": "Health checks refreshed successfully",
            "timestamp": time.time(),
            "overall_status": overall_health["status"],
            "checks_run": len(health_results),
            "results": {
                name: result.status for name, result in health_results.items()
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to refresh health checks: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to refresh health checks",
                "message": str(e),
                "timestamp": time.time()
            }
        )

@router.get("/status")
async def get_service_status():
    """
    Get basic service status (lightweight health check)
    """
    return {
        "status": "operational",
        "message": "HackRX service is running",
        "timestamp": time.time(),
        "version": "1.0.0",
        "active_requests": metrics_collector.active_requests
    }