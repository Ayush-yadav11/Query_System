"""
Token usage monitoring and optimization utilities
"""

import time
import tiktoken
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from threading import Lock
import json

from .config import settings
from .logging import logger


@dataclass
class TokenUsage:
    """Token usage tracking for a single operation"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    model: str = ""
    operation_type: str = ""  # 'embedding', 'completion', 'chat'
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost": self.estimated_cost,
            "model": self.model,
            "operation_type": self.operation_type,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class TokenBudget:
    """Token budget management for cost control"""
    daily_limit: int = 100000  # Default daily token limit
    hourly_limit: int = 10000  # Default hourly token limit
    current_daily_usage: int = 0
    current_hourly_usage: int = 0
    last_reset_daily: datetime = field(default_factory=datetime.utcnow)
    last_reset_hourly: datetime = field(default_factory=datetime.utcnow)
    
    def reset_if_needed(self) -> None:
        """Reset counters if time periods have elapsed"""
        now = datetime.utcnow()
        
        # Reset daily counter
        if now.date() > self.last_reset_daily.date():
            self.current_daily_usage = 0
            self.last_reset_daily = now
            logger.info("Daily token usage counter reset")
        
        # Reset hourly counter
        if now - self.last_reset_hourly >= timedelta(hours=1):
            self.current_hourly_usage = 0
            self.last_reset_hourly = now
            logger.info("Hourly token usage counter reset")
    
    def can_consume(self, tokens: int) -> Tuple[bool, str]:
        """Check if tokens can be consumed within budget"""
        self.reset_if_needed()
        
        if self.current_daily_usage + tokens > self.daily_limit:
            return False, f"Daily token limit exceeded. Current: {self.current_daily_usage}, Limit: {self.daily_limit}"
        
        if self.current_hourly_usage + tokens > self.hourly_limit:
            return False, f"Hourly token limit exceeded. Current: {self.current_hourly_usage}, Limit: {self.hourly_limit}"
        
        return True, "Within budget"
    
    def consume(self, tokens: int) -> None:
        """Consume tokens from budget"""
        self.reset_if_needed()
        self.current_daily_usage += tokens
        self.current_hourly_usage += tokens
    
    def get_remaining(self) -> Dict[str, int]:
        """Get remaining tokens in budget"""
        self.reset_if_needed()
        return {
            "daily_remaining": max(0, self.daily_limit - self.current_daily_usage),
            "hourly_remaining": max(0, self.hourly_limit - self.current_hourly_usage)
        }


class TokenCounter:
    """Accurate token counting using tiktoken"""
    
    def __init__(self):
        self._encoders = {}
        self._lock = Lock()
    
    def _get_encoder(self, model: str) -> tiktoken.Encoding:
        """Get or create encoder for model"""
        with self._lock:
            if model not in self._encoders:
                try:
                    # Map model names to encoding names
                    encoding_map = {
                        "gpt-4": "cl100k_base",
                        "gpt-4-turbo": "cl100k_base",
                        "gpt-4-turbo-preview": "cl100k_base",
                        "gpt-3.5-turbo": "cl100k_base",
                        "text-embedding-ada-002": "cl100k_base",
                        "text-embedding-3-small": "cl100k_base",
                        "text-embedding-3-large": "cl100k_base"
                    }
                    
                    # Get encoding name
                    encoding_name = encoding_map.get(model, "cl100k_base")
                    self._encoders[model] = tiktoken.get_encoding(encoding_name)
                    
                except Exception as e:
                    logger.warning(f"Failed to get encoder for {model}, using cl100k_base: {e}")
                    self._encoders[model] = tiktoken.get_encoding("cl100k_base")
            
            return self._encoders[model]
    
    def count_tokens(self, text: str, model: str = "gpt-4-turbo-preview") -> int:
        """Count tokens in text for specific model"""
        if not text:
            return 0
        
        try:
            encoder = self._get_encoder(model)
            return len(encoder.encode(text))
        except Exception as e:
            logger.error(f"Error counting tokens: {e}")
            # Fallback to rough estimation
            return len(text) // 4
    
    def count_tokens_for_messages(self, messages: List[Dict[str, str]], model: str = "gpt-4-turbo-preview") -> int:
        """Count tokens for chat completion messages"""
        try:
            encoder = self._get_encoder(model)
            
            # Token counting for chat completion format
            # Based on OpenAI's token counting guide
            tokens_per_message = 3  # every message follows <|start|>{role/name}\n{content}<|end|>\n
            tokens_per_name = 1  # if there's a name, the role is omitted
            
            num_tokens = 0
            for message in messages:
                num_tokens += tokens_per_message
                for key, value in message.items():
                    num_tokens += len(encoder.encode(value))
                    if key == "name":
                        num_tokens += tokens_per_name
            
            num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
            return num_tokens
            
        except Exception as e:
            logger.error(f"Error counting tokens for messages: {e}")
            # Fallback estimation
            total_text = " ".join([msg.get("content", "") for msg in messages])
            return len(total_text) // 4
    
    def estimate_completion_tokens(self, prompt_tokens: int, max_tokens: Optional[int] = None) -> int:
        """Estimate completion tokens based on prompt"""
        if max_tokens:
            return min(max_tokens, prompt_tokens // 2)  # Conservative estimate
        return prompt_tokens // 4  # Very conservative estimate


class TokenMonitor:
    """Comprehensive token usage monitoring and optimization"""
    
    # Token pricing (per 1K tokens) - update these based on current OpenAI pricing
    PRICING = {
        "gpt-4-turbo-preview": {"input": 0.01, "output": 0.03},
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
        "text-embedding-ada-002": {"input": 0.0001, "output": 0.0},
        "text-embedding-3-small": {"input": 0.00002, "output": 0.0},
        "text-embedding-3-large": {"input": 0.00013, "output": 0.0}
    }
    
    def __init__(self):
        self.counter = TokenCounter()
        self.budget = TokenBudget()
        self.usage_history: List[TokenUsage] = []
        self._lock = Lock()
        
        # Load budget settings from config if available
        self._load_budget_settings()
    
    def _load_budget_settings(self) -> None:
        """Load budget settings from configuration"""
        try:
            # Try to get budget settings from environment or config
            daily_limit = getattr(settings, 'TOKEN_DAILY_LIMIT', 100000)
            hourly_limit = getattr(settings, 'TOKEN_HOURLY_LIMIT', 10000)
            
            self.budget.daily_limit = daily_limit
            self.budget.hourly_limit = hourly_limit
            
            logger.info(f"Token budget initialized - Daily: {daily_limit}, Hourly: {hourly_limit}")
        except Exception as e:
            logger.warning(f"Failed to load budget settings, using defaults: {e}")
    
    def estimate_tokens(self, text: str, model: str = "gpt-4-turbo-preview") -> int:
        """Estimate tokens for text"""
        return self.counter.count_tokens(text, model)
    
    def estimate_tokens_for_messages(self, messages: List[Dict[str, str]], model: str = "gpt-4-turbo-preview") -> int:
        """Estimate tokens for chat messages"""
        return self.counter.count_tokens_for_messages(messages, model)
    
    def calculate_cost(self, usage: TokenUsage) -> float:
        """Calculate estimated cost for token usage"""
        pricing = self.PRICING.get(usage.model, {"input": 0.01, "output": 0.03})
        
        input_cost = (usage.prompt_tokens / 1000) * pricing["input"]
        output_cost = (usage.completion_tokens / 1000) * pricing["output"]
        
        return input_cost + output_cost
    
    def check_budget(self, estimated_tokens: int) -> Tuple[bool, str]:
        """Check if operation is within budget"""
        return self.budget.can_consume(estimated_tokens)
    
    def record_usage(self, prompt_tokens: int, completion_tokens: int = 0, 
                    model: str = "gpt-4-turbo-preview", operation_type: str = "completion") -> TokenUsage:
        """Record token usage"""
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=model,
            operation_type=operation_type
        )
        
        usage.estimated_cost = self.calculate_cost(usage)
        
        with self._lock:
            self.usage_history.append(usage)
            self.budget.consume(usage.total_tokens)
            
            # Keep only recent history (last 1000 entries)
            if len(self.usage_history) > 1000:
                self.usage_history = self.usage_history[-1000:]
        
        logger.debug(f"Recorded token usage: {usage.total_tokens} tokens, ${usage.estimated_cost:.4f}")
        return usage
    
    def get_usage_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get usage statistics for specified time period"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        with self._lock:
            recent_usage = [u for u in self.usage_history if u.timestamp >= cutoff_time]
        
        if not recent_usage:
            return {
                "total_tokens": 0,
                "total_cost": 0.0,
                "operations_count": 0,
                "average_tokens_per_operation": 0,
                "by_model": {},
                "by_operation_type": {},
                "budget_status": self.budget.get_remaining()
            }
        
        total_tokens = sum(u.total_tokens for u in recent_usage)
        total_cost = sum(u.estimated_cost for u in recent_usage)
        
        # Group by model
        by_model = {}
        for usage in recent_usage:
            if usage.model not in by_model:
                by_model[usage.model] = {"tokens": 0, "cost": 0.0, "count": 0}
            by_model[usage.model]["tokens"] += usage.total_tokens
            by_model[usage.model]["cost"] += usage.estimated_cost
            by_model[usage.model]["count"] += 1
        
        # Group by operation type
        by_operation_type = {}
        for usage in recent_usage:
            if usage.operation_type not in by_operation_type:
                by_operation_type[usage.operation_type] = {"tokens": 0, "cost": 0.0, "count": 0}
            by_operation_type[usage.operation_type]["tokens"] += usage.total_tokens
            by_operation_type[usage.operation_type]["cost"] += usage.estimated_cost
            by_operation_type[usage.operation_type]["count"] += 1
        
        return {
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "operations_count": len(recent_usage),
            "average_tokens_per_operation": total_tokens / len(recent_usage) if recent_usage else 0,
            "by_model": by_model,
            "by_operation_type": by_operation_type,
            "budget_status": self.budget.get_remaining(),
            "time_period_hours": hours
        }
    
    def optimize_text_for_tokens(self, text: str, max_tokens: int, model: str = "gpt-4-turbo-preview") -> str:
        """Optimize text to fit within token limit while preserving meaning"""
        current_tokens = self.estimate_tokens(text, model)
        
        if current_tokens <= max_tokens:
            return text
        
        # Calculate target length based on token ratio
        ratio = max_tokens / current_tokens
        target_length = int(len(text) * ratio * 0.9)  # 10% buffer
        
        # Try to truncate at sentence boundaries
        sentences = text.split('. ')
        truncated = ""
        
        for sentence in sentences:
            test_text = truncated + sentence + ". "
            if self.estimate_tokens(test_text, model) > max_tokens:
                break
            truncated = test_text
        
        # If no complete sentences fit, truncate by characters
        if not truncated:
            truncated = text[:target_length]
            # Try to end at word boundary
            last_space = truncated.rfind(' ')
            if last_space > target_length * 0.8:
                truncated = truncated[:last_space]
        
        logger.info(f"Optimized text from {current_tokens} to {self.estimate_tokens(truncated, model)} tokens")
        return truncated.strip()
    
    def get_budget_status(self) -> Dict[str, Any]:
        """Get current budget status"""
        remaining = self.budget.get_remaining()
        return {
            "daily_limit": self.budget.daily_limit,
            "hourly_limit": self.budget.hourly_limit,
            "daily_used": self.budget.current_daily_usage,
            "hourly_used": self.budget.current_hourly_usage,
            "daily_remaining": remaining["daily_remaining"],
            "hourly_remaining": remaining["hourly_remaining"],
            "daily_percentage_used": (self.budget.current_daily_usage / self.budget.daily_limit) * 100,
            "hourly_percentage_used": (self.budget.current_hourly_usage / self.budget.hourly_limit) * 100
        }
    
    def export_usage_data(self, hours: int = 24) -> str:
        """Export usage data as JSON"""
        stats = self.get_usage_stats(hours)
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        with self._lock:
            recent_usage = [u.to_dict() for u in self.usage_history if u.timestamp >= cutoff_time]
        
        export_data = {
            "export_timestamp": datetime.utcnow().isoformat(),
            "time_period_hours": hours,
            "summary": stats,
            "detailed_usage": recent_usage
        }
        
        return json.dumps(export_data, indent=2)


# Global token monitor instance
token_monitor = TokenMonitor()