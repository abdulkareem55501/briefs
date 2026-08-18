"""
Record Brief - REST API Endpoints (Production Grade)

Four endpoints: get/regenerate briefs, view cache statistics, health check.
All endpoints include timeout protection, fallback handling, and proper error responses.
"""

import logging
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field

# ✅ FIXED: Removed _FIXED suffix from import paths
from app.services.ai_brief.brief_llm_pipeline import (
    BriefGenerator,
    safe_generate_brief,
    get_brief_generator,
    LLMPipelineError
)
from app.services.ai_brief.brief_context_queries import ContextQueries
from app.services.ai_brief.brief_context_cache import BriefContextCache
from app.config import settings
from app.database.dependencies import get_db

logger = logging.getLogger(__name__)


# -- Response Models --

class BriefResponse(BaseModel):
    """API response for brief generation."""
    brief_text: str = Field(..., description="Generated brief text")
    record_type: str = Field(..., description="Type of record (lead, landlord, etc)")
    record_id: str = Field(..., description="UUID of record")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cache_hit: bool = Field(default=False, description="Whether brief was from cache")
    confidence: float = Field(default=0.85, description="Confidence in generated brief")


class BriefStatsResponse(BaseModel):
    """Cache statistics response."""
    cache_hit_rate: float = Field(..., description="Percentage of cache hits (0-100)")
    cached_briefs_count: int = Field(..., description="Total briefs in cache")
    estimated_cost_savings: float = Field(..., description="Estimated cost saved vs always generating")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(default="healthy")
    version: str = Field(default="1.0.0")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# -- Input Validation --

VALID_RECORD_TYPES = {'lead', 'landlord', 'tenant', 'service_provider', 'property'}


def validate_record_type(record_type: str) -> str:
    """Validate record type parameter."""
    if record_type.lower() not in VALID_RECORD_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid record_type. Must be one of: {', '.join(VALID_RECORD_TYPES)}"
        )
    return record_type.lower()


# -- Router Setup --

router = APIRouter(
    prefix="/api/v1/briefs",
    tags=["briefs"],
    responses={404: {"description": "Record not found"}}
)


# -- Endpoint 1: GET Brief (with caching) --

@router.get(
    "/{record_type}/{record_id}",
    response_model=BriefResponse,
    summary="Get or generate brief",
    description="Get cached brief or generate new one"
)
async def get_brief(
    record_type: str,
    record_id: str,
    db: AsyncSession = Depends(get_db),
    generator: BriefGenerator = Depends(get_brief_generator)
) -> BriefResponse:
    """
    Get brief for a record (with caching).

    Flow:
    1. Validate record_type and record_id
    2. Check Redis cache
    3. If miss: aggregate context, generate brief, cache it
    4. Return with cache_hit flag
    """
    try:
        record_type = validate_record_type(record_type)

        try:
            record_id_uuid = UUID(record_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid record_id format: {record_id}"
            )

        cache = BriefContextCache()
        cached_brief = await cache.get(record_type, record_id_uuid)
        if cached_brief:
            logger.info(f"Cache hit for {record_type}:{record_id}")
            return BriefResponse(
                brief_text=cached_brief,
                record_type=record_type,
                record_id=record_id,
                cache_hit=True
            )

        logger.info(f"Aggregating context for {record_type}:{record_id}")
        context = None

        if record_type == 'lead':
            context = await ContextQueries.get_lead_context(db, record_id_uuid)
        elif record_type == 'landlord':
            context = await ContextQueries.get_landlord_context(db, record_id_uuid)
        elif record_type == 'tenant':
            context = await ContextQueries.get_tenant_context(db, record_id_uuid)
        elif record_type == 'service_provider':
            context = await ContextQueries.get_service_provider_context(db, record_id_uuid)
        elif record_type == 'property':
            context = await ContextQueries.get_property_context(db, record_id_uuid)

        if not context:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Record {record_type}:{record_id} not found"
            )

        logger.info(f"Generating brief for {record_type}:{record_id}")
        context_dict = {
            k: (v.isoformat() if isinstance(v, datetime) else v)
            for k, v in context.__dict__.items()
        }

        brief_text = await safe_generate_brief(record_type, context_dict, generator)
        await cache.set(record_type, record_id_uuid, brief_text)

        return BriefResponse(
            brief_text=brief_text,
            record_type=record_type,
            record_id=record_id,
            cache_hit=False
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error generating brief for {record_type}:{record_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate brief: {str(e)}"
        )


# -- Endpoint 2: REGENERATE Brief (force generate) --

@router.post(
    "/{record_type}/{record_id}/regenerate",
    response_model=BriefResponse,
    summary="Regenerate brief",
    description="Invalidate cache and regenerate brief"
)
async def regenerate_brief(
    record_type: str,
    record_id: str,
    db: AsyncSession = Depends(get_db),
    generator: BriefGenerator = Depends(get_brief_generator)
) -> BriefResponse:
    """
    Regenerate brief, bypassing cache.

    Flow:
    1. Invalidate cache entry
    2. Aggregate context
    3. Generate new brief
    4. Cache result
    5. Return with cache_hit=False
    """
    try:
        record_type = validate_record_type(record_type)

        try:
            record_id_uuid = UUID(record_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid record_id format: {record_id}"
            )

        cache = BriefContextCache()
        await cache.delete(record_type, record_id_uuid)
        logger.info(f"Invalidated cache for {record_type}:{record_id}")

        context = None
        if record_type == 'lead':
            context = await ContextQueries.get_lead_context(db, record_id_uuid)
        elif record_type == 'landlord':
            context = await ContextQueries.get_landlord_context(db, record_id_uuid)
        elif record_type == 'tenant':
            context = await ContextQueries.get_tenant_context(db, record_id_uuid)
        elif record_type == 'service_provider':
            context = await ContextQueries.get_service_provider_context(db, record_id_uuid)
        elif record_type == 'property':
            context = await ContextQueries.get_property_context(db, record_id_uuid)

        if not context:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Record {record_type}:{record_id} not found"
            )

        context_dict = {
            k: (v.isoformat() if isinstance(v, datetime) else v)
            for k, v in context.__dict__.items()
        }

        brief_text = await safe_generate_brief(record_type, context_dict, generator)
        await cache.set(record_type, record_id_uuid, brief_text)

        return BriefResponse(
            brief_text=brief_text,
            record_type=record_type,
            record_id=record_id,
            cache_hit=False
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error regenerating brief for {record_type}:{record_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to regenerate brief: {str(e)}"
        )


# -- Endpoint 3: GET Cache Statistics --

@router.get(
    "/stats/{agency_id}",
    response_model=BriefStatsResponse,
    summary="Get cache statistics",
    description="Get hit rate and cost savings"
)
async def get_stats(agency_id: str) -> BriefStatsResponse:
    """Get cache statistics for an agency."""
    try:
        cache = BriefContextCache()
        stats = await cache.get_statistics()

        return BriefStatsResponse(
            cache_hit_rate=stats.get('hit_rate', 0.0),
            cached_briefs_count=stats.get('cached_count', 0),
            estimated_cost_savings=stats.get('estimated_savings', 0.0)
        )

    except Exception as e:
        logger.exception(f"Error getting stats for agency {agency_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get statistics: {str(e)}"
        )


# -- Endpoint 4: Health Check --

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Verify API is operational"
)
async def health_check() -> HealthResponse:
    """Health check for brief service."""
    try:
        cache = BriefContextCache()
        await cache.get_statistics()

        return HealthResponse(
            status="healthy",
            version="1.0.0",
            timestamp=datetime.now(timezone.utc)
        )

    except Exception as e:
        logger.warning(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {str(e)}"
        )


# -- Error Handlers --

@router.exception_handler(LLMPipelineError)
async def llm_error_handler(request, exc: LLMPipelineError):
    """Handle LLM pipeline errors gracefully."""
    logger.error(f"LLM pipeline error: {exc}")
    return {
        "detail": "Brief generation failed, please try again",
        "status_code": 500
    }


# -- Registration Helper --

def register_brief_router(app):
    """Register brief router with FastAPI app."""
    app.include_router(router)
    logger.info("Record brief router registered")
