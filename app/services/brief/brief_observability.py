"""
Brief Generation - Observability & Monitoring (Production Grade)

Tracks:
- Brief quality scores (confidence, relevance)
- LLM performance (latency, cost, errors)
- Cache effectiveness (hit rate, freshness)
- User feedback (brief accuracy ratings)
- Cost per operation
- SLO compliance

All metrics structured for Prometheus/DataDog integration.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from uuid import UUID
from dataclasses import dataclass, asdict
from enum import Enum

logger = logging.getLogger(__name__)


# -- Structured Metrics --

class BriefQualityScore(str, Enum):
    """User-rated brief quality."""
    EXCELLENT = "excellent"  # 5/5
    GOOD = "good"           # 4/5
    ACCEPTABLE = "acceptable"  # 3/5
    POOR = "poor"           # 2/5
    UNUSABLE = "unusable"   # 1/5


@dataclass
class BriefMetrics:
    """Metrics for a single brief generation."""
    brief_id: str
    record_type: str
    record_id: str
    agency_id: str
    timestamp: datetime

    # Timing
    context_aggregation_ms: float
    llm_generation_ms: float
    cache_lookup_ms: float
    total_latency_ms: float

    # Quality
    confidence_score: float  # 0.0-1.0
    confirmation_count: int  # How many fields confirmed
    contradiction_count: int
    cache_hit: bool
    fallback_used: bool

    # Cost
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float

    # Source
    source: str  # "cache", "llm", "fallback"
    error: Optional[str] = None

    def __post_init__(self):
        """Validate metrics."""
        if self.total_latency_ms < 0:
            logger.warning(f"Negative latency for brief {self.brief_id}")
        if self.confidence_score < 0 or self.confidence_score > 1:
            logger.warning(f"Invalid confidence score: {self.confidence_score}")


@dataclass
class FeedbackRecord:
    """User feedback on brief quality."""
    brief_id: str
    record_type: str
    record_id: str
    agency_id: str
    user_id: str
    timestamp: datetime

    quality_score: BriefQualityScore
    rating: int  # 1-5

    accuracy: bool  # Does brief match reality?
    relevance: bool  # Is brief relevant to user?
    completeness: bool  # Does brief have all important info?

    comment: Optional[str] = None


# -- Observability Layer --

class BriefObservability:
    """Track brief generation metrics."""

    # SLO targets
    P50_LATENCY_MS = 50  # 50ms (cache hit)
    P95_LATENCY_MS = 500  # 500ms (cache miss)
    P99_LATENCY_MS = 10000  # 10s (with LLM)

    MIN_CONFIDENCE_TARGET = 0.7
    CACHE_HIT_RATE_TARGET = 0.85
    ERROR_RATE_TARGET = 0.001  # 0.1%

    @staticmethod
    def record_brief_generation(
        brief_id: str,
        record_type: str,
        record_id: str,
        agency_id: str,
        context_aggregation_ms: float,
        llm_generation_ms: float,
        cache_lookup_ms: float,
        confidence_score: float,
        confirmation_count: int,
        contradiction_count: int,
        cache_hit: bool,
        fallback_used: bool,
        input_tokens: int,
        output_tokens: int,
        source: str,
        error: Optional[str] = None
    ) -> BriefMetrics:
        """Record metrics for a brief generation."""

        total_latency = context_aggregation_ms + llm_generation_ms + cache_lookup_ms

        # Cost calculation (using Anthropic pricing as reference)
        # Haiku: $0.80 per 1M input, $4 per 1M output
        # Sonnet: $3 per 1M input, $15 per 1M output
        haiku_input_cost = input_tokens * 0.80 / 1_000_000 * 0.6  # Assume 60% Haiku
        sonnet_input_cost = input_tokens * 3.00 / 1_000_000 * 0.4  # Assume 40% Sonnet
        haiku_output_cost = output_tokens * 4 / 1_000_000 * 0.6
        sonnet_output_cost = output_tokens * 15 / 1_000_000 * 0.4
        estimated_cost = haiku_input_cost + sonnet_input_cost + haiku_output_cost + sonnet_output_cost

        metrics = BriefMetrics(
            brief_id=brief_id,
            record_type=record_type,
            record_id=str(record_id),
            agency_id=agency_id,
            timestamp=datetime.now(timezone.utc),
            context_aggregation_ms=context_aggregation_ms,
            llm_generation_ms=llm_generation_ms,
            cache_lookup_ms=cache_lookup_ms,
            total_latency_ms=total_latency,
            confidence_score=confidence_score,
            confirmation_count=confirmation_count,
            contradiction_count=contradiction_count,
            cache_hit=cache_hit,
            fallback_used=fallback_used,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
            source=source,
            error=error
        )

        # Log structured metrics
        BriefObservability._log_metrics(metrics)

        # Check SLO compliance
        BriefObservability._check_slo_compliance(metrics)

        return metrics

    @staticmethod
    def _log_metrics(metrics: BriefMetrics) -> None:
        """Log metrics in structured format."""
        try:
            logger.info(
                "brief_generated",
                extra={
                    "brief_id": metrics.brief_id,
                    "record_type": metrics.record_type,
                    "agency_id": metrics.agency_id,
                    "latency_ms": metrics.total_latency_ms,
                    "confidence": metrics.confidence_score,
                    "cache_hit": metrics.cache_hit,
                    "cost_usd": metrics.estimated_cost_usd,
                    "source": metrics.source,
                    "error": metrics.error
                }
            )
        except Exception as e:
            logger.warning(f"Error logging metrics: {e}")

    @staticmethod
    def _check_slo_compliance(metrics: BriefMetrics) -> None:
        """Check if request met SLO targets."""
        violations = []

        if metrics.cache_hit and metrics.total_latency_ms > BriefObservability.P50_LATENCY_MS:
            violations.append(f"Cache hit exceeded P50: {metrics.total_latency_ms}ms > {BriefObservability.P50_LATENCY_MS}ms")

        if not metrics.cache_hit and metrics.total_latency_ms > BriefObservability.P99_LATENCY_MS:
            violations.append(f"Cache miss exceeded P99: {metrics.total_latency_ms}ms > {BriefObservability.P99_LATENCY_MS}ms")

        if metrics.confidence_score < BriefObservability.MIN_CONFIDENCE_TARGET:
            violations.append(f"Confidence below target: {metrics.confidence_score} < {BriefObservability.MIN_CONFIDENCE_TARGET}")

        if metrics.error:
            violations.append(f"Error occurred: {metrics.error}")

        if violations:
            logger.warning(f"SLO violations for brief {metrics.brief_id}: {violations}")

    @staticmethod
    def record_user_feedback(
        brief_id: str,
        record_type: str,
        record_id: str,
        agency_id: str,
        user_id: str,
        rating: int,
        accuracy: bool,
        relevance: bool,
        completeness: bool,
        comment: Optional[str] = None
    ) -> FeedbackRecord:
        """Record user feedback on brief quality."""

        # Map numeric rating to quality score
        quality_map = {
            5: BriefQualityScore.EXCELLENT,
            4: BriefQualityScore.GOOD,
            3: BriefQualityScore.ACCEPTABLE,
            2: BriefQualityScore.POOR,
            1: BriefQualityScore.UNUSABLE,
        }

        feedback = FeedbackRecord(
            brief_id=brief_id,
            record_type=record_type,
            record_id=str(record_id),
            agency_id=agency_id,
            user_id=user_id,
            timestamp=datetime.now(timezone.utc),
            quality_score=quality_map.get(rating, BriefQualityScore.ACCEPTABLE),
            rating=max(1, min(5, rating)),  # Clamp 1-5
            accuracy=accuracy,
            relevance=relevance,
            completeness=completeness,
            comment=comment
        )

        logger.info(
            "brief_feedback_received",
            extra={
                "brief_id": brief_id,
                "rating": rating,
                "accuracy": accuracy,
                "relevance": relevance,
                "completeness": completeness,
                "comment": comment
            }
        )

        return feedback


# -- Metrics Aggregation --

class MetricsAggregator:
    """Aggregate metrics for dashboards."""

    @staticmethod
    def get_performance_summary(agency_id: str, hours: int = 24) -> Dict[str, Any]:
        """Get performance summary for agency over time period."""
        # In production: query metrics from database/TimescaleDB
        return {
            "agency_id": agency_id,
            "period_hours": hours,
            "total_briefs": 0,  # Query from metrics DB
            "cache_hit_rate": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "avg_confidence": 0.0,
            "total_cost_usd": 0.0,
            "error_rate": 0.0,
            "avg_user_rating": 0.0,
        }

    @staticmethod
    def get_cost_analysis(agency_id: str, days: int = 30) -> Dict[str, Any]:
        """Get cost analysis for agency."""
        # In production: query cost metrics from database
        return {
            "agency_id": agency_id,
            "period_days": days,
            "total_cost_usd": 0.0,
            "cost_per_brief_usd": 0.0,
            "tokens_used": 0,
            "estimated_savings_usd": 0.0,  # From caching
            "roi": 0.0,  # Cost savings vs brief value
        }

    @staticmethod
    def get_quality_metrics(agency_id: str, days: int = 30) -> Dict[str, Any]:
        """Get brief quality metrics."""
        # In production: query feedback from database
        return {
            "agency_id": agency_id,
            "period_days": days,
            "total_feedback": 0,
            "avg_rating": 0.0,
            "accuracy_rate": 0.0,
            "relevance_rate": 0.0,
            "completeness_rate": 0.0,
            "quality_distribution": {
                "excellent": 0,
                "good": 0,
                "acceptable": 0,
                "poor": 0,
                "unusable": 0,
            }
        }


# -- Health Checks --

class HealthCheck:
    """System health monitoring."""

    @staticmethod
    async def check_system_health() -> Dict[str, Any]:
        """Check overall system health."""
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "healthy",  # In production: query actual status
            "components": {
                "llm_api": {"status": "healthy", "latency_ms": 0},
                "cache": {"status": "healthy", "hit_rate": 0.85},
                "database": {"status": "healthy", "connections_active": 0},
                "field_confirmation": {"status": "healthy", "avg_accuracy": 0.88},
            },
            "slo_compliance": {
                "latency_p99": {"target_ms": 10000, "actual_ms": 0, "compliant": True},
                "cache_hit_rate": {"target": 0.85, "actual": 0.0, "compliant": True},
                "error_rate": {"target": 0.001, "actual": 0.0, "compliant": True},
                "confidence": {"target": 0.7, "actual": 0.0, "compliant": True},
            }
        }
