"""
Error recovery and graceful degradation mechanisms
"""

import asyncio
import time
import random
from typing import Any, Dict, List, Optional, Callable, Union, Tuple
from enum import Enum
from dataclasses import dataclass, field
from functools import wraps
import traceback

from .logging import logger
from .config import settings

class FailureType(Enum):
    """Types of failures that can occur"""
    NETWORK_ERROR = "network_error"
    API_RATE_LIMIT = "api_rate_limit"
    SERVICE_UNAVAILABLE = "service_unavailable"
    TIMEOUT = "timeout"
    VALIDATION_ERROR = "validation_error"
    PROCESSING_ERROR = "processing_error"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    AUTHENTICATION_ERROR = "authentication_error"
    UNKNOWN_ERROR = "unknown_error"

class RecoveryStrategy(Enum):
    """Recovery strategies for different failure types"""
    RETRY_WITH_BACKOFF = "retry_with_backoff"
    FALLBACK_TO_CACHE = "fallback_to_cache"
    PARTIAL_SUCCESS = "partial_success"
    GRACEFUL_DEGRADATION = "graceful_degradation"
    FAIL_FAST = "fail_fast"
    CIRCUIT_BREAKER = "circuit_breaker"

@dataclass
class FailureContext:
    """Context information about a failure"""
    failure_type: FailureType
    error_message: str
    operation_name: str
    attempt_count: int
    timestamp: float
    request_id: Optional[str] = None
    additional_context: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RecoveryResult:
    """Result of a recovery attempt"""
    success: bool
    result: Any = None
    error: Optional[Exception] = None
    recovery_strategy_used: Optional[RecoveryStrategy] = None
    attempts_made: int = 0
    total_time: float = 0.0
    partial_results: Optional[Dict[str, Any]] = None
    degraded_mode: bool = False

class CircuitBreakerState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered

@dataclass
class CircuitBreaker:
    """Circuit breaker for service protection"""
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    success_threshold: int = 3
    
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    state: CircuitBreakerState = CircuitBreakerState.CLOSED

class ErrorRecoveryService:
    """Service for handling error recovery and graceful degradation"""
    
    def __init__(self):
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self.failure_history: List[FailureContext] = []
        self.max_history_size = 1000
        
        # Default retry configurations
        self.default_retry_config = {
            "max_attempts": 3,
            "base_delay": 1.0,
            "max_delay": 60.0,
            "exponential_base": 2.0,
            "jitter": True
        }
        
        # Service-specific configurations
        self.service_configs = {
            "openai_api": {
                "max_attempts": 5,
                "base_delay": 2.0,
                "max_delay": 120.0,
                "circuit_breaker": True
            },
            "vector_database": {
                "max_attempts": 3,
                "base_delay": 1.0,
                "max_delay": 30.0,
                "circuit_breaker": True
            },
            "document_processing": {
                "max_attempts": 2,
                "base_delay": 0.5,
                "max_delay": 10.0,
                "circuit_breaker": False
            }
        }
    
    def classify_error(self, error: Exception, operation_name: str) -> FailureType:
        """Classify an error to determine appropriate recovery strategy"""
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()
        
        # Network and connection errors
        if any(keyword in error_str for keyword in ['connection', 'network', 'timeout', 'unreachable']):
            return FailureType.NETWORK_ERROR
        
        # API rate limiting
        if any(keyword in error_str for keyword in ['rate limit', 'quota', 'too many requests']):
            return FailureType.API_RATE_LIMIT
        
        # Service unavailable
        if any(keyword in error_str for keyword in ['service unavailable', '503', 'server error', '500']):
            return FailureType.SERVICE_UNAVAILABLE
        
        # Timeout errors
        if 'timeout' in error_str or 'asyncio.timeout' in error_type:
            return FailureType.TIMEOUT
        
        # Validation errors
        if any(keyword in error_str for keyword in ['validation', 'invalid', 'bad request', '400']):
            return FailureType.VALIDATION_ERROR
        
        # Authentication errors
        if any(keyword in error_str for keyword in ['unauthorized', '401', 'authentication', 'api key']):
            return FailureType.AUTHENTICATION_ERROR
        
        # Resource exhaustion
        if any(keyword in error_str for keyword in ['memory', 'disk space', 'resource', 'limit exceeded']):
            return FailureType.RESOURCE_EXHAUSTED
        
        # Processing errors
        if any(keyword in error_str for keyword in ['processing', 'parse', 'format']):
            return FailureType.PROCESSING_ERROR
        
        return FailureType.UNKNOWN_ERROR
    
    def get_recovery_strategy(self, failure_type: FailureType, operation_name: str) -> RecoveryStrategy:
        """Determine the appropriate recovery strategy for a failure type"""
        strategy_map = {
            FailureType.NETWORK_ERROR: RecoveryStrategy.RETRY_WITH_BACKOFF,
            FailureType.API_RATE_LIMIT: RecoveryStrategy.RETRY_WITH_BACKOFF,
            FailureType.SERVICE_UNAVAILABLE: RecoveryStrategy.CIRCUIT_BREAKER,
            FailureType.TIMEOUT: RecoveryStrategy.RETRY_WITH_BACKOFF,
            FailureType.VALIDATION_ERROR: RecoveryStrategy.FAIL_FAST,
            FailureType.PROCESSING_ERROR: RecoveryStrategy.GRACEFUL_DEGRADATION,
            FailureType.RESOURCE_EXHAUSTED: RecoveryStrategy.GRACEFUL_DEGRADATION,
            FailureType.AUTHENTICATION_ERROR: RecoveryStrategy.FAIL_FAST,
            FailureType.UNKNOWN_ERROR: RecoveryStrategy.RETRY_WITH_BACKOFF
        }
        
        return strategy_map.get(failure_type, RecoveryStrategy.FAIL_FAST)
    
    def calculate_backoff_delay(self, attempt: int, config: Dict[str, Any]) -> float:
        """Calculate exponential backoff delay with jitter"""
        base_delay = config.get("base_delay", self.default_retry_config["base_delay"])
        max_delay = config.get("max_delay", self.default_retry_config["max_delay"])
        exponential_base = config.get("exponential_base", self.default_retry_config["exponential_base"])
        jitter = config.get("jitter", self.default_retry_config["jitter"])
        
        # Calculate exponential backoff
        delay = base_delay * (exponential_base ** (attempt - 1))
        delay = min(delay, max_delay)
        
        # Add jitter to prevent thundering herd
        if jitter:
            delay = delay * (0.5 + random.random() * 0.5)
        
        return delay
    
    def get_circuit_breaker(self, service_name: str) -> CircuitBreaker:
        """Get or create circuit breaker for a service"""
        if service_name not in self.circuit_breakers:
            self.circuit_breakers[service_name] = CircuitBreaker()
        return self.circuit_breakers[service_name]
    
    def should_allow_request(self, service_name: str) -> bool:
        """Check if request should be allowed based on circuit breaker state"""
        cb = self.get_circuit_breaker(service_name)
        current_time = time.time()
        
        if cb.state == CircuitBreakerState.CLOSED:
            return True
        elif cb.state == CircuitBreakerState.OPEN:
            if current_time - cb.last_failure_time >= cb.recovery_timeout:
                cb.state = CircuitBreakerState.HALF_OPEN
                cb.success_count = 0
                return True
            return False
        elif cb.state == CircuitBreakerState.HALF_OPEN:
            return True
        
        return False
    
    def record_success(self, service_name: str):
        """Record successful operation for circuit breaker"""
        cb = self.get_circuit_breaker(service_name)
        
        if cb.state == CircuitBreakerState.HALF_OPEN:
            cb.success_count += 1
            if cb.success_count >= cb.success_threshold:
                cb.state = CircuitBreakerState.CLOSED
                cb.failure_count = 0
        elif cb.state == CircuitBreakerState.CLOSED:
            cb.failure_count = max(0, cb.failure_count - 1)
    
    def record_failure(self, service_name: str):
        """Record failed operation for circuit breaker"""
        cb = self.get_circuit_breaker(service_name)
        cb.failure_count += 1
        cb.last_failure_time = time.time()
        
        if cb.failure_count >= cb.failure_threshold:
            cb.state = CircuitBreakerState.OPEN
        elif cb.state == CircuitBreakerState.HALF_OPEN:
            cb.state = CircuitBreakerState.OPEN
    
    async def execute_with_recovery(
        self,
        operation: Callable,
        operation_name: str,
        service_name: str = "default",
        request_id: Optional[str] = None,
        fallback_operation: Optional[Callable] = None,
        partial_success_handler: Optional[Callable] = None,
        **kwargs
    ) -> RecoveryResult:
        """
        Execute an operation with comprehensive error recovery
        
        Args:
            operation: The operation to execute
            operation_name: Name of the operation for logging
            service_name: Name of the service for circuit breaker
            request_id: Request ID for tracking
            fallback_operation: Fallback operation if main operation fails
            partial_success_handler: Handler for partial success scenarios
            **kwargs: Arguments to pass to the operation
        
        Returns:
            RecoveryResult with operation outcome
        """
        start_time = time.time()
        config = self.service_configs.get(service_name, self.default_retry_config)
        max_attempts = config.get("max_attempts", self.default_retry_config["max_attempts"])
        
        # Check circuit breaker
        cb = self.get_circuit_breaker(service_name)
        if cb.state == CircuitBreakerState.OPEN and not self.should_allow_request(service_name):
            logger.warning(f"Circuit breaker OPEN for service {service_name}, operation {operation_name}")
            if fallback_operation:
                try:
                    result = await fallback_operation(**kwargs)
                    return RecoveryResult(
                        success=True,
                        result=result,
                        recovery_strategy_used=RecoveryStrategy.FALLBACK_TO_CACHE,
                        attempts_made=0,
                        total_time=time.time() - start_time,
                        degraded_mode=True
                    )
                except Exception as fallback_error:
                    logger.error(f"Fallback operation failed: {str(fallback_error)}")
            
            return RecoveryResult(
                success=False,
                error=Exception(f"Service {service_name} is unavailable (circuit breaker OPEN)"),
                recovery_strategy_used=RecoveryStrategy.CIRCUIT_BREAKER,
                attempts_made=0,
                total_time=time.time() - start_time
            )
        
        last_error = None
        
        for attempt in range(1, max_attempts + 1):
            try:
                logger.debug(f"Executing {operation_name} (attempt {attempt}/{max_attempts})")
                
                result = await operation(**kwargs)
                
                # Record success for circuit breaker
                self.record_success(service_name)
                
                return RecoveryResult(
                    success=True,
                    result=result,
                    attempts_made=attempt,
                    total_time=time.time() - start_time
                )
                
            except Exception as error:
                last_error = error
                failure_type = self.classify_error(error, operation_name)
                recovery_strategy = self.get_recovery_strategy(failure_type, operation_name)
                
                # Record failure context
                failure_context = FailureContext(
                    failure_type=failure_type,
                    error_message=str(error),
                    operation_name=operation_name,
                    attempt_count=attempt,
                    timestamp=time.time(),
                    request_id=request_id,
                    additional_context={"service_name": service_name}
                )
                self.record_failure_context(failure_context)
                
                logger.warning(f"Operation {operation_name} failed (attempt {attempt}/{max_attempts}): {str(error)}")
                
                # Handle different recovery strategies
                if recovery_strategy == RecoveryStrategy.FAIL_FAST:
                    break
                elif recovery_strategy == RecoveryStrategy.PARTIAL_SUCCESS and partial_success_handler:
                    try:
                        partial_result = await partial_success_handler(error, **kwargs)
                        return RecoveryResult(
                            success=True,
                            result=partial_result,
                            recovery_strategy_used=RecoveryStrategy.PARTIAL_SUCCESS,
                            attempts_made=attempt,
                            total_time=time.time() - start_time,
                            partial_results=partial_result,
                            degraded_mode=True
                        )
                    except Exception as partial_error:
                        logger.error(f"Partial success handler failed: {str(partial_error)}")
                
                # If not the last attempt, wait before retrying
                if attempt < max_attempts:
                    delay = self.calculate_backoff_delay(attempt, config)
                    logger.debug(f"Waiting {delay:.2f}s before retry")
                    await asyncio.sleep(delay)
        
        # All attempts failed, record failure for circuit breaker
        self.record_failure(service_name)
        
        # Try fallback operation if available
        if fallback_operation:
            try:
                logger.info(f"Attempting fallback operation for {operation_name}")
                result = await fallback_operation(**kwargs)
                return RecoveryResult(
                    success=True,
                    result=result,
                    recovery_strategy_used=RecoveryStrategy.FALLBACK_TO_CACHE,
                    attempts_made=max_attempts,
                    total_time=time.time() - start_time,
                    degraded_mode=True
                )
            except Exception as fallback_error:
                logger.error(f"Fallback operation failed: {str(fallback_error)}")
        
        return RecoveryResult(
            success=False,
            error=last_error,
            attempts_made=max_attempts,
            total_time=time.time() - start_time
        )
    
    def record_failure_context(self, context: FailureContext):
        """Record failure context for analysis"""
        self.failure_history.append(context)
        
        # Maintain history size limit
        if len(self.failure_history) > self.max_history_size:
            self.failure_history = self.failure_history[-self.max_history_size:]
    
    def get_failure_statistics(self, time_window: float = 3600) -> Dict[str, Any]:
        """Get failure statistics for the specified time window"""
        current_time = time.time()
        recent_failures = [
            f for f in self.failure_history 
            if current_time - f.timestamp <= time_window
        ]
        
        if not recent_failures:
            return {"total_failures": 0, "failure_rate": 0.0}
        
        failure_types = {}
        operations = {}
        
        for failure in recent_failures:
            failure_types[failure.failure_type.value] = failure_types.get(failure.failure_type.value, 0) + 1
            operations[failure.operation_name] = operations.get(failure.operation_name, 0) + 1
        
        return {
            "total_failures": len(recent_failures),
            "failure_rate": len(recent_failures) / (time_window / 60),  # failures per minute
            "failure_types": failure_types,
            "operations": operations,
            "time_window": time_window
        }

# Global error recovery service instance
error_recovery_service = ErrorRecoveryService()

def with_recovery(
    operation_name: str,
    service_name: str = "default",
    fallback_operation: Optional[Callable] = None,
    partial_success_handler: Optional[Callable] = None
):
    """
    Decorator for adding error recovery to async functions
    
    Args:
        operation_name: Name of the operation for logging
        service_name: Name of the service for circuit breaker
        fallback_operation: Fallback operation if main operation fails
        partial_success_handler: Handler for partial success scenarios
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            request_id = kwargs.get('request_id')
            
            async def operation(**op_kwargs):
                return await func(*args, **op_kwargs)
            
            result = await error_recovery_service.execute_with_recovery(
                operation=operation,
                operation_name=operation_name,
                service_name=service_name,
                request_id=request_id,
                fallback_operation=fallback_operation,
                partial_success_handler=partial_success_handler,
                **kwargs
            )
            
            if result.success:
                return result.result
            else:
                raise result.error
        
        return wrapper
    return decorator