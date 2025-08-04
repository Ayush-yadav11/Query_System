"""
Analytics service for business metrics tracking and insights
"""

import time
import json
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum
import statistics

from ..core.logging import logger
from ..core.monitoring import metrics_collector

class MetricType(Enum):
    """Types of business metrics"""
    ACCURACY = "accuracy"
    SATISFACTION = "satisfaction"
    PERFORMANCE = "performance"
    USAGE = "usage"
    QUALITY = "quality"
    COST = "cost"

@dataclass
class BusinessMetric:
    """Business metric data structure"""
    metric_type: MetricType
    value: float
    timestamp: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)

@dataclass
class AnalyticsReport:
    """Analytics report structure"""
    report_id: str
    generated_at: float
    time_period: str
    metrics: Dict[str, Any]
    insights: List[str]
    recommendations: List[str]

class AnalyticsService:
    """Service for comprehensive analytics and business metrics"""
    
    def __init__(self, max_history_size: int = 50000):
        self.metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=max_history_size))
        self.session_data: Dict[str, Dict[str, Any]] = {}
        self.user_feedback: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        # Accuracy tracking
        self.accuracy_samples = deque(maxlen=1000)
        self.confidence_samples = deque(maxlen=1000)
        
        # Performance tracking
        self.response_times = deque(maxlen=1000)
        self.token_usage_history = deque(maxlen=1000)
        
        # Quality tracking
        self.quality_scores = deque(maxlen=1000)
        self.user_satisfaction_scores = deque(maxlen=1000)
        
        # Usage patterns
        self.question_types = defaultdict(int)
        self.document_types = defaultdict(int)
        self.peak_usage_hours = defaultdict(int)
        
        logger.info("AnalyticsService initialized")
    
    def record_request_analytics(
        self,
        request_id: str,
        questions: List[str],
        answers: List[Dict[str, Any]],
        processing_time: float,
        document_metadata: Dict[str, Any],
        user_metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Record comprehensive analytics for a request
        """
        try:
            timestamp = time.time()
            
            # Record session data
            self.session_data[request_id] = {
                "timestamp": timestamp,
                "question_count": len(questions),
                "processing_time": processing_time,
                "document_type": document_metadata.get("file_type", "unknown"),
                "document_size": document_metadata.get("file_size", 0),
                "user_metadata": user_metadata or {}
            }
            
            # Analyze questions
            self._analyze_questions(questions, timestamp)
            
            # Analyze answers
            self._analyze_answers(answers, timestamp)
            
            # Record performance metrics
            self._record_performance_metrics(processing_time, answers, timestamp)
            
            # Record usage patterns
            self._record_usage_patterns(questions, document_metadata, timestamp)
            
            logger.info(f"Recorded analytics for request {request_id}")
            
        except Exception as e:
            logger.error(f"Failed to record request analytics: {str(e)}", exc_info=True)
    
    def record_user_feedback(
        self,
        request_id: str,
        feedback_type: str,
        rating: float,
        comments: Optional[str] = None,
        specific_answers: Optional[List[int]] = None
    ):
        """
        Record user feedback for satisfaction tracking
        """
        try:
            feedback_data = {
                "request_id": request_id,
                "feedback_type": feedback_type,
                "rating": rating,
                "comments": comments,
                "specific_answers": specific_answers,
                "timestamp": time.time()
            }
            
            self.user_feedback[request_id].append(feedback_data)
            self.user_satisfaction_scores.append(rating)
            
            # Record as business metric
            self._record_business_metric(
                MetricType.SATISFACTION,
                rating,
                {"feedback_type": feedback_type, "request_id": request_id}
            )
            
            logger.info(f"Recorded user feedback for request {request_id}: {rating}/5.0")
            
        except Exception as e:
            logger.error(f"Failed to record user feedback: {str(e)}", exc_info=True)
    
    def generate_analytics_report(
        self,
        time_period: str = "24h",
        include_insights: bool = True
    ) -> AnalyticsReport:
        """
        Generate comprehensive analytics report
        """
        try:
            report_id = f"analytics_{int(time.time())}"
            current_time = time.time()
            
            # Calculate time window
            if time_period == "1h":
                time_window = 3600
            elif time_period == "24h":
                time_window = 86400
            elif time_period == "7d":
                time_window = 604800
            else:
                time_window = 86400  # Default to 24h
            
            cutoff_time = current_time - time_window
            
            # Generate metrics
            metrics = self._generate_comprehensive_metrics(cutoff_time)
            
            # Generate insights
            insights = []
            recommendations = []
            
            if include_insights:
                insights = self._generate_insights(metrics)
                recommendations = self._generate_recommendations(metrics)
            
            report = AnalyticsReport(
                report_id=report_id,
                generated_at=current_time,
                time_period=time_period,
                metrics=metrics,
                insights=insights,
                recommendations=recommendations
            )
            
            logger.info(f"Generated analytics report {report_id} for period {time_period}")
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate analytics report: {str(e)}", exc_info=True)
            # Return empty report
            return AnalyticsReport(
                report_id="error",
                generated_at=time.time(),
                time_period=time_period,
                metrics={},
                insights=["Report generation failed"],
                recommendations=["Check system logs for errors"]
            )
    
    def get_real_time_metrics(self) -> Dict[str, Any]:
        """
        Get real-time metrics for monitoring dashboard
        """
        try:
            current_time = time.time()
            
            # Recent performance (last 5 minutes)
            recent_cutoff = current_time - 300
            recent_response_times = [
                rt for rt in self.response_times 
                if rt > recent_cutoff
            ]
            
            # Recent quality scores
            recent_quality = [
                qs for qs in self.quality_scores
                if qs > recent_cutoff
            ]
            
            # Recent satisfaction
            recent_satisfaction = [
                ss for ss in self.user_satisfaction_scores
                if ss > recent_cutoff
            ]
            
            return {
                "timestamp": current_time,
                "performance": {
                    "avg_response_time": statistics.mean(recent_response_times) if recent_response_times else 0,
                    "requests_per_minute": len(recent_response_times) / 5,  # 5-minute window
                    "active_sessions": len(self.session_data)
                },
                "quality": {
                    "avg_quality_score": statistics.mean(recent_quality) if recent_quality else 0,
                    "avg_satisfaction": statistics.mean(recent_satisfaction) if recent_satisfaction else 0,
                    "total_feedback_count": sum(len(feedback) for feedback in self.user_feedback.values())
                },
                "usage": {
                    "total_questions_processed": sum(self.question_types.values()),
                    "unique_document_types": len(self.document_types),
                    "peak_hour": max(self.peak_usage_hours, key=self.peak_usage_hours.get) if self.peak_usage_hours else "N/A"
                },
                "cost": {
                    "total_tokens_used": sum(usage.get("total_tokens", 0) for usage in self.token_usage_history),
                    "estimated_cost": sum(usage.get("estimated_cost", 0) for usage in self.token_usage_history)
                }
            }
            
        except Exception as e:
            logger.error(f"Failed to get real-time metrics: {str(e)}", exc_info=True)
            return {"error": "Failed to retrieve metrics"}
    
    def _analyze_questions(self, questions: List[str], timestamp: float):
        """Analyze question patterns and types"""
        for question in questions:
            question_lower = question.lower()
            
            # Classify question type
            if any(word in question_lower for word in ['what', 'define', 'definition']):
                self.question_types['definition'] += 1
            elif any(word in question_lower for word in ['how', 'process', 'procedure']):
                self.question_types['procedure'] += 1
            elif any(word in question_lower for word in ['why', 'reason', 'because']):
                self.question_types['explanation'] += 1
            elif any(word in question_lower for word in ['when', 'date', 'time']):
                self.question_types['temporal'] += 1
            elif any(word in question_lower for word in ['who', 'responsible', 'contact']):
                self.question_types['person'] += 1
            else:
                self.question_types['other'] += 1
    
    def _analyze_answers(self, answers: List[Dict[str, Any]], timestamp: float):
        """Analyze answer quality and characteristics"""
        for answer in answers:
            # Record confidence scores
            confidence = answer.get("confidence_score", 0)
            self.confidence_samples.append(confidence)
            
            # Record quality scores
            quality_score = answer.get("quality_score", 0)
            if quality_score > 0:
                self.quality_scores.append(quality_score)
            
            # Record accuracy metrics (if available)
            accuracy = answer.get("accuracy_score", 0)
            if accuracy > 0:
                self.accuracy_samples.append(accuracy)
    
    def _record_performance_metrics(self, processing_time: float, answers: List[Dict[str, Any]], timestamp: float):
        """Record performance-related metrics"""
        self.response_times.append(processing_time)
        
        # Record token usage
        total_tokens = sum(answer.get("token_usage", {}).get("total_tokens", 0) for answer in answers)
        total_cost = sum(answer.get("token_usage", {}).get("estimated_cost", 0) for answer in answers)
        
        if total_tokens > 0:
            self.token_usage_history.append({
                "timestamp": timestamp,
                "total_tokens": total_tokens,
                "estimated_cost": total_cost,
                "tokens_per_second": total_tokens / processing_time if processing_time > 0 else 0
            })
    
    def _record_usage_patterns(self, questions: List[str], document_metadata: Dict[str, Any], timestamp: float):
        """Record usage patterns for trend analysis"""
        # Document type tracking
        doc_type = document_metadata.get("file_type", "unknown")
        self.document_types[doc_type] += 1
        
        # Peak usage hour tracking
        hour = datetime.fromtimestamp(timestamp).hour
        self.peak_usage_hours[hour] += 1
    
    def _record_business_metric(self, metric_type: MetricType, value: float, metadata: Dict[str, Any]):
        """Record a business metric"""
        metric = BusinessMetric(
            metric_type=metric_type,
            value=value,
            timestamp=time.time(),
            metadata=metadata
        )
        
        self.metrics_history[metric_type.value].append(metric)
    
    def _generate_comprehensive_metrics(self, cutoff_time: float) -> Dict[str, Any]:
        """Generate comprehensive metrics for the time period"""
        # Filter data by time window
        recent_response_times = [rt for rt in self.response_times if rt > cutoff_time]
        recent_quality_scores = [qs for qs in self.quality_scores if qs > cutoff_time]
        recent_satisfaction = [ss for ss in self.user_satisfaction_scores if ss > cutoff_time]
        recent_token_usage = [tu for tu in self.token_usage_history if tu["timestamp"] > cutoff_time]
        
        return {
            "performance_metrics": {
                "total_requests": len(recent_response_times),
                "avg_response_time": statistics.mean(recent_response_times) if recent_response_times else 0,
                "median_response_time": statistics.median(recent_response_times) if recent_response_times else 0,
                "p95_response_time": statistics.quantiles(recent_response_times, n=20)[18] if len(recent_response_times) > 20 else 0,
                "min_response_time": min(recent_response_times) if recent_response_times else 0,
                "max_response_time": max(recent_response_times) if recent_response_times else 0
            },
            "quality_metrics": {
                "avg_quality_score": statistics.mean(recent_quality_scores) if recent_quality_scores else 0,
                "quality_score_distribution": self._calculate_distribution(recent_quality_scores),
                "avg_confidence": statistics.mean(self.confidence_samples) if self.confidence_samples else 0,
                "high_quality_percentage": len([q for q in recent_quality_scores if q >= 0.8]) / len(recent_quality_scores) * 100 if recent_quality_scores else 0
            },
            "satisfaction_metrics": {
                "avg_satisfaction": statistics.mean(recent_satisfaction) if recent_satisfaction else 0,
                "satisfaction_distribution": self._calculate_distribution(recent_satisfaction),
                "total_feedback_count": len(recent_satisfaction),
                "positive_feedback_percentage": len([s for s in recent_satisfaction if s >= 4.0]) / len(recent_satisfaction) * 100 if recent_satisfaction else 0
            },
            "usage_metrics": {
                "question_type_distribution": dict(self.question_types),
                "document_type_distribution": dict(self.document_types),
                "peak_usage_hours": dict(self.peak_usage_hours),
                "total_questions_processed": sum(self.question_types.values())
            },
            "cost_metrics": {
                "total_tokens_used": sum(tu["total_tokens"] for tu in recent_token_usage),
                "total_estimated_cost": sum(tu["estimated_cost"] for tu in recent_token_usage),
                "avg_tokens_per_request": statistics.mean([tu["total_tokens"] for tu in recent_token_usage]) if recent_token_usage else 0,
                "cost_per_request": statistics.mean([tu["estimated_cost"] for tu in recent_token_usage]) if recent_token_usage else 0
            }
        }
    
    def _calculate_distribution(self, values: List[float]) -> Dict[str, int]:
        """Calculate distribution of values into buckets"""
        if not values:
            return {}
        
        # Create 5 buckets (0-1, 1-2, 2-3, 3-4, 4-5 for ratings or 0-0.2, 0.2-0.4, etc. for scores)
        max_val = max(values)
        if max_val <= 1.0:
            # Scores (0-1)
            buckets = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
            for val in values:
                if val < 0.2:
                    buckets["0.0-0.2"] += 1
                elif val < 0.4:
                    buckets["0.2-0.4"] += 1
                elif val < 0.6:
                    buckets["0.4-0.6"] += 1
                elif val < 0.8:
                    buckets["0.6-0.8"] += 1
                else:
                    buckets["0.8-1.0"] += 1
        else:
            # Ratings (1-5)
            buckets = {"1-2": 0, "2-3": 0, "3-4": 0, "4-5": 0}
            for val in values:
                if val < 2:
                    buckets["1-2"] += 1
                elif val < 3:
                    buckets["2-3"] += 1
                elif val < 4:
                    buckets["3-4"] += 1
                else:
                    buckets["4-5"] += 1
        
        return buckets
    
    def _generate_insights(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate insights based on metrics"""
        insights = []
        
        # Performance insights
        perf = metrics["performance_metrics"]
        if perf["avg_response_time"] > 10:
            insights.append("Average response time is above 10 seconds - consider optimization")
        elif perf["avg_response_time"] < 2:
            insights.append("Excellent response times - system is performing well")
        
        # Quality insights
        quality = metrics["quality_metrics"]
        if quality["avg_quality_score"] > 0.8:
            insights.append("High answer quality maintained across requests")
        elif quality["avg_quality_score"] < 0.6:
            insights.append("Answer quality below target - review LLM prompts and context selection")
        
        # Satisfaction insights
        satisfaction = metrics["satisfaction_metrics"]
        if satisfaction["avg_satisfaction"] > 4.0:
            insights.append("Users are highly satisfied with the service")
        elif satisfaction["avg_satisfaction"] < 3.0:
            insights.append("User satisfaction is low - investigate common issues")
        
        # Usage insights
        usage = metrics["usage_metrics"]
        most_common_question = max(usage["question_type_distribution"], key=usage["question_type_distribution"].get)
        insights.append(f"Most common question type: {most_common_question}")
        
        # Cost insights
        cost = metrics["cost_metrics"]
        if cost["cost_per_request"] > 0.10:
            insights.append("High cost per request - consider token optimization")
        
        return insights
    
    def _generate_recommendations(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Performance recommendations
        perf = metrics["performance_metrics"]
        if perf["avg_response_time"] > 5:
            recommendations.append("Implement caching for frequently asked questions")
            recommendations.append("Consider parallel processing for multiple questions")
        
        # Quality recommendations
        quality = metrics["quality_metrics"]
        if quality["avg_quality_score"] < 0.7:
            recommendations.append("Review and improve prompt engineering")
            recommendations.append("Enhance context selection algorithms")
        
        # Cost recommendations
        cost = metrics["cost_metrics"]
        if cost["cost_per_request"] > 0.05:
            recommendations.append("Implement token usage optimization")
            recommendations.append("Use caching to reduce redundant API calls")
        
        # Usage recommendations
        usage = metrics["usage_metrics"]
        if usage["total_questions_processed"] > 1000:
            recommendations.append("Consider implementing rate limiting for high-volume users")
        
        return recommendations

# Global analytics service instance
analytics_service = AnalyticsService()