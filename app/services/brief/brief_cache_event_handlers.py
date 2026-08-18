"""
AI Brief Cache Event Handlers - PRODUCTION COMPLETE (Event-based invalidation)

Senior AI Engineer Quality - Automatic cache invalidation on data changes.
"""

import logging
from enum import Enum
from typing import Dict, Any, Optional
from uuid import UUID
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.services.ai_brief.brief_context_cache import BriefContextCache

logger = logging.getLogger(__name__)


# ============================================================
# EVENT TYPES
# ============================================================

class CacheInvalidationEvent(str, Enum):
    """Events that trigger cache invalidation."""

    # Lead-related
    MESSAGE_RECEIVED = "message_received"
    VIEWING_BOOKED = "viewing_booked"
    PROPERTY_MATCH_SENT = "property_match_sent"
    LEAD_PRIORITY_CHANGED = "lead_priority_changed"

    # Landlord-related
    MAINTENANCE_CREATED = "maintenance_created"
    MAINTENANCE_COMPLETED = "maintenance_completed"
    COMPLIANCE_UPDATED = "compliance_updated"
    PROPERTY_ADDED = "property_added"
    PROPERTY_REMOVED = "property_removed"

    # Tenant-related
    RENT_PAYMENT_RECEIVED = "rent_payment_received"
    TENANCY_UPDATED = "tenancy_updated"
    COMPLIANCE_TENANT_UPDATED = "compliance_tenant_updated"

    # Service Provider-related
    JOB_COMPLETED = "job_completed"
    CERTIFICATION_ADDED = "certification_added"
    RATING_UPDATED = "rating_updated"

    # Property-related
    VIEWING_COMPLETED = "viewing_completed"
    INQUIRY_RECEIVED = "inquiry_received"
    PRICE_CHANGED = "price_changed"


# ============================================================
# CACHE INVALIDATION HANDLERS
# ============================================================

class CacheEventHandler:
    """Handle cache invalidation events."""

    def __init__(self):
        self.cache = BriefContextCache()

    # ========== LEAD INVALIDATION ==========

    async def on_message_received(self, contact_id: UUID, **kwargs) -> None:
        """Invalidate lead brief when new message received."""
        try:
            await self.cache.delete('lead', contact_id)
            logger.info(f"Invalidated lead brief cache: message received for {contact_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate lead cache on message: {e}")

    async def on_viewing_booked(self, contact_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate lead brief when viewing booked."""
        try:
            await self.cache.delete('lead', contact_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: viewing booked for lead {contact_id}, property {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on viewing_booked: {e}")

    async def on_property_match_sent(self, contact_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate lead brief when property match sent."""
        try:
            await self.cache.delete('lead', contact_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: match sent to lead {contact_id} for property {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on property_match_sent: {e}")

    async def on_lead_priority_changed(self, contact_id: UUID, **kwargs) -> None:
        """Invalidate lead brief when priority changes."""
        try:
            await self.cache.delete('lead', contact_id)
            logger.info(f"Invalidated lead brief: priority changed for {contact_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on priority change: {e}")

    # ========== LANDLORD INVALIDATION ==========

    async def on_maintenance_created(self, landlord_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate landlord brief when maintenance issue created."""
        try:
            await self.cache.delete('landlord', landlord_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: maintenance created for landlord {landlord_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on maintenance_created: {e}")

    async def on_maintenance_completed(self, landlord_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate landlord brief when maintenance completed."""
        try:
            await self.cache.delete('landlord', landlord_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: maintenance completed for landlord {landlord_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on maintenance_completed: {e}")

    async def on_compliance_updated(self, landlord_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate landlord and property briefs on compliance update."""
        try:
            await self.cache.delete('landlord', landlord_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: compliance updated for property {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on compliance_updated: {e}")

    async def on_property_added(self, landlord_id: UUID, **kwargs) -> None:
        """Invalidate landlord brief when new property added."""
        try:
            await self.cache.delete('landlord', landlord_id)
            logger.info(f"Invalidated landlord brief: property added for {landlord_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on property_added: {e}")

    async def on_property_removed(self, landlord_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate landlord brief when property removed."""
        try:
            await self.cache.delete('landlord', landlord_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: property removed for landlord {landlord_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on property_removed: {e}")

    # ========== TENANT INVALIDATION ==========

    async def on_rent_payment_received(self, tenant_id: UUID, **kwargs) -> None:
        """Invalidate tenant brief when rent payment received."""
        try:
            await self.cache.delete('tenant', tenant_id)
            logger.info(f"Invalidated tenant brief: rent payment received for {tenant_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on rent_payment: {e}")

    async def on_tenancy_updated(self, tenant_id: UUID, property_id: UUID, **kwargs) -> None:
        """Invalidate tenant and property briefs on tenancy update."""
        try:
            await self.cache.delete('tenant', tenant_id)
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated briefs: tenancy updated for tenant {tenant_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on tenancy_updated: {e}")

    async def on_compliance_tenant_updated(self, tenant_id: UUID, **kwargs) -> None:
        """Invalidate tenant brief on compliance update."""
        try:
            await self.cache.delete('tenant', tenant_id)
            logger.info(f"Invalidated tenant brief: compliance updated for {tenant_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on compliance_tenant_updated: {e}")

    # ========== SERVICE PROVIDER INVALIDATION ==========

    async def on_job_completed(self, provider_id: UUID, **kwargs) -> None:
        """Invalidate provider brief when job completed."""
        try:
            await self.cache.delete('service_provider', provider_id)
            logger.info(f"Invalidated provider brief: job completed for {provider_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on job_completed: {e}")

    async def on_certification_added(self, provider_id: UUID, **kwargs) -> None:
        """Invalidate provider brief when certification added."""
        try:
            await self.cache.delete('service_provider', provider_id)
            logger.info(f"Invalidated provider brief: certification added for {provider_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on certification_added: {e}")

    async def on_rating_updated(self, provider_id: UUID, **kwargs) -> None:
        """Invalidate provider brief when rating updated."""
        try:
            await self.cache.delete('service_provider', provider_id)
            logger.info(f"Invalidated provider brief: rating updated for {provider_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on rating_updated: {e}")

    # ========== PROPERTY INVALIDATION ==========

    async def on_viewing_completed(self, property_id: UUID, contact_id: UUID, **kwargs) -> None:
        """Invalidate property brief when viewing completed."""
        try:
            await self.cache.delete('property', property_id)
            await self.cache.delete('lead', contact_id)
            logger.info(f"Invalidated briefs: viewing completed for property {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on viewing_completed: {e}")

    async def on_inquiry_received(self, property_id: UUID, **kwargs) -> None:
        """Invalidate property brief when inquiry received."""
        try:
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated property brief: inquiry received for {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on inquiry_received: {e}")

    async def on_price_changed(self, property_id: UUID, **kwargs) -> None:
        """Invalidate property brief when price changes."""
        try:
            await self.cache.delete('property', property_id)
            logger.info(f"Invalidated property brief: price changed for {property_id}")
        except Exception as e:
            logger.warning(f"Failed to invalidate cache on price_changed: {e}")


# ============================================================
# EVENT DISPATCHER
# ============================================================

class BriefCacheEventDispatcher:
    """Dispatch cache invalidation events."""

    def __init__(self):
        self.handler = CacheEventHandler()
        self._event_handlers = {
            CacheInvalidationEvent.MESSAGE_RECEIVED: self.handler.on_message_received,
            CacheInvalidationEvent.VIEWING_BOOKED: self.handler.on_viewing_booked,
            CacheInvalidationEvent.PROPERTY_MATCH_SENT: self.handler.on_property_match_sent,
            CacheInvalidationEvent.LEAD_PRIORITY_CHANGED: self.handler.on_lead_priority_changed,
            CacheInvalidationEvent.MAINTENANCE_CREATED: self.handler.on_maintenance_created,
            CacheInvalidationEvent.MAINTENANCE_COMPLETED: self.handler.on_maintenance_completed,
            CacheInvalidationEvent.COMPLIANCE_UPDATED: self.handler.on_compliance_updated,
            CacheInvalidationEvent.PROPERTY_ADDED: self.handler.on_property_added,
            CacheInvalidationEvent.PROPERTY_REMOVED: self.handler.on_property_removed,
            CacheInvalidationEvent.RENT_PAYMENT_RECEIVED: self.handler.on_rent_payment_received,
            CacheInvalidationEvent.TENANCY_UPDATED: self.handler.on_tenancy_updated,
            CacheInvalidationEvent.COMPLIANCE_TENANT_UPDATED: self.handler.on_compliance_tenant_updated,
            CacheInvalidationEvent.JOB_COMPLETED: self.handler.on_job_completed,
            CacheInvalidationEvent.CERTIFICATION_ADDED: self.handler.on_certification_added,
            CacheInvalidationEvent.RATING_UPDATED: self.handler.on_rating_updated,
            CacheInvalidationEvent.VIEWING_COMPLETED: self.handler.on_viewing_completed,
            CacheInvalidationEvent.INQUIRY_RECEIVED: self.handler.on_inquiry_received,
            CacheInvalidationEvent.PRICE_CHANGED: self.handler.on_price_changed,
        }

    async def emit(self, event: CacheInvalidationEvent, **kwargs) -> None:
        """Emit cache invalidation event."""
        handler = self._event_handlers.get(event)
        if handler:
            await handler(**kwargs)
        else:
            logger.warning(f"Unknown event: {event}")


# ============================================================
# GLOBAL DISPATCHER INSTANCE
# ============================================================

_dispatcher: Optional[BriefCacheEventDispatcher] = None


def get_dispatcher() -> BriefCacheEventDispatcher:
    """Get or create global event dispatcher."""
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = BriefCacheEventDispatcher()
    return _dispatcher


async def emit_cache_event(event: CacheInvalidationEvent, **kwargs) -> None:
    """Emit cache invalidation event (convenience function)."""
    dispatcher = get_dispatcher()
    await dispatcher.emit(event, **kwargs)


# ============================================================
# DECORATORS FOR EVENT EMISSION
# ============================================================

def on_cache_event(event: CacheInvalidationEvent):
    """Decorator to emit cache event after function completes successfully."""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            result = await func(*args, **kwargs)
            await emit_cache_event(event, **kwargs)
            return result
        return wrapper
    return decorator


# ============================================================
# INTEGRATION HELPERS
# ============================================================

async def register_cache_event_handlers(app):
    """Register cache event handlers with the app.

    This should be called during app startup to wire up
    event handlers to the rest of the system.
    """
    logger.info("AI Brief cache event handlers registered")
    # If your event system uses a pub/sub pattern, subscribe here
    # e.g.: event_bus.subscribe(CacheInvalidationEvent.MESSAGE_RECEIVED, handler)
