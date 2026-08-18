"""
Record Brief Context Queries - Integrated with Field Confirmation

Aggregates context data using:
1. Confirmed field values (from conversation history)
2. Decision messages (only messages with explicit decisions)
3. Database facts (activity, metrics, status)

Accuracy priority: Uses confirmed values, not raw last messages.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List
from uuid import UUID
from dataclasses import dataclass, field

from sqlalchemy import select, and_, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import (
    Contact, Message, Viewing, PropertyMatch, Property,
    Maintenance, Compliance, Tenancy, RentPayment,
    ServiceProvider, ServiceProviderCertification
)

# Import field confirmation engine
from app.services.brief.field_confirmation import (
    FieldConfirmationEngine,
    LeadConfirmedPreferences,
    FieldType
)

logger = logging.getLogger(__name__)


# -- Data Models --

@dataclass
class MessageSummary:
    """Decision message from lead."""
    timestamp: datetime
    content: str
    decision_type: str  # "budget", "location", "property_type", etc.
    confirmation_level: str  # "explicit", "implicit", "questioned"


@dataclass
class ViewingSummary:
    """Viewing activity."""
    property_address: str
    scheduled_at: datetime
    status: str
    agent_name: Optional[str] = None


@dataclass
class PropertyMatchSummary:
    """Property match activity."""
    property_address: str
    match_score: int
    sent_at: datetime
    response_status: str


@dataclass
class LeadBriefContext:
    """Lead context for brief generation (IMPROVED: uses confirmed fields)."""
    contact_id: UUID
    full_name: str
    email: Optional[str] = None
    whatsapp_number: Optional[str] = None
    created_at: Optional[datetime] = None

    # CONFIRMED FIELDS (from conversation, not blind last messages)
    budget_min: Optional[float] = None
    budget_max: Optional[float] = None
    property_type: Optional[str] = None
    preferred_areas: List[str] = field(default_factory=list)
    bedroom_requirement: Optional[int] = None
    price_preference: Optional[str] = None  # e.g., "option_3"
    furnishing_preference: Optional[str] = None

    # Database fields
    lead_source: str = 'unknown'
    lead_stage: str = 'greeting'
    fit_score: int = 0
    engagement_level: str = 'Cold'
    lead_priority: str = 'Medium'

    # Activity
    decision_messages: List[MessageSummary] = field(default_factory=list)
    viewings_scheduled: List[ViewingSummary] = field(default_factory=list)
    matches_sent: List[PropertyMatchSummary] = field(default_factory=list)

    # Confidence metrics
    preferences_confidence: float = 0.5
    contradictions: List[str] = field(default_factory=list)  # Flagged conflicts

    # Computed
    days_since_creation: int = 0
    is_new_lead: bool = False
    is_cold_lead: bool = False
    has_viewing_upcoming: bool = False
    has_unresponded_matches: bool = False


@dataclass
class LandlordBriefContext:
    """Landlord context for brief generation."""
    contact_id: UUID
    full_name: str
    created_at: Optional[datetime] = None
    onboarded_by: str = 'unknown'

    active_property_count: int = 0
    active_properties: List[Dict[str, Any]] = field(default_factory=list)

    months_with_agency: int = 0
    responsiveness_score: float = 0.5

    message_count_30d: int = 0
    viewing_count_30d: int = 0

    maintenance_open_count: int = 0
    compliance_items_due_soon: List[Dict[str, Any]] = field(default_factory=list)
    rent_collection_issues: bool = False

    is_responsive: bool = False
    has_urgent_items: bool = False
    portfolio_health: str = 'Good'


@dataclass
class TenantBriefContext:
    """Tenant context for brief generation."""
    contact_id: UUID
    full_name: str

    property_id: Optional[UUID] = None
    property_address: str = 'Unknown'
    tenancy_start_date: Optional[datetime] = None
    tenancy_end_date: Optional[datetime] = None
    tenancy_status: str = 'unknown'
    months_as_tenant: int = 0

    rent_amount: float = 0.0
    rent_due_date: int = 1
    payment_status: str = 'unknown'
    days_in_arrears: int = 0

    next_compliance_renewal: Optional[datetime] = None
    days_until_renewal: Optional[int] = None
    compliance_items_overdue: int = 0

    tenancy_ending_soon: bool = False
    is_at_risk: bool = False


@dataclass
class ServiceProviderBriefContext:
    """Service provider context for brief generation."""
    contact_id: UUID
    full_name: str
    trade: str = 'Unknown'
    created_at: Optional[datetime] = None

    jobs_completed: int = 0
    avg_rating: Optional[float] = None

    certifications: List[str] = field(default_factory=list)

    is_available_this_week: bool = False
    next_available_date: Optional[datetime] = None

    is_qualified: bool = False
    is_reliable: bool = False


@dataclass
class PropertyBriefContext:
    """Property context for brief generation."""
    property_id: UUID
    address: str = 'Unknown'
    property_type: str = 'Unknown'
    listing_type: str = 'sale'

    listed_date: Optional[datetime] = None
    days_on_market: int = 0
    price: float = 0.0

    viewings_booked: int = 0
    viewings_completed: int = 0
    inquiries_count: int = 0
    last_inquiry_at: Optional[datetime] = None

    compliance_complete_pct: int = 0
    compliance_items_overdue: List[str] = field(default_factory=list)
    next_compliance_due: Optional[datetime] = None

    current_offer_status: Optional[str] = None

    market_momentum: str = 'Cold'
    is_blocked: bool = False


# -- Query Layer (IMPROVED) --

class ContextQueries:
    """Database queries for brief context aggregation."""

    # Constants for optimization
    MESSAGE_LOOKBACK_DAYS = 30
    VIEWING_LOOKBACK_DAYS = 7
    VIEWING_LIMIT = 3
    MATCH_LIMIT = 2
    INTERACTION_WINDOW_DAYS = 30
    COMPLIANCE_LOOKAHEAD_DAYS = 30

    @staticmethod
    async def get_lead_context(db: AsyncSession, contact_id: UUID) -> Optional[LeadBriefContext]:
        """
        Aggregate complete lead context.

        KEY IMPROVEMENT:
        - Uses CONFIRMED FIELDS from conversation
        - Includes only DECISION MESSAGES (not all messages)
        - Resolves contradictions intelligently
        - Prioritizes accuracy over token efficiency
        """
        try:
            results = await asyncio.gather(
                ContextQueries._get_lead_core(db, contact_id),
                ContextQueries._get_lead_confirmed_preferences(db, contact_id),
                ContextQueries._get_lead_viewings(db, contact_id),
                ContextQueries._get_lead_matches(db, contact_id),
                ContextQueries._get_lead_timing(db, contact_id),
                return_exceptions=True
            )

            core, preferences, viewings, matches, timing = results

            if not core or isinstance(core, Exception):
                return None

            # Merge confirmed fields into context
            context = LeadBriefContext(**core)

            # Add confirmed preferences
            if isinstance(preferences, LeadConfirmedPreferences):
                context.budget_min = ContextQueries._get_field_value(
                    preferences, FieldType.BUDGET, 'min'
                )
                context.budget_max = ContextQueries._get_field_value(
                    preferences, FieldType.BUDGET, 'max'
                )
                context.property_type = ContextQueries._get_field_value(
                    preferences, FieldType.PROPERTY_TYPE
                )
                context.preferred_areas = [
                    ContextQueries._get_field_value(preferences, FieldType.LOCATION)
                ] if ContextQueries._get_field_value(preferences, FieldType.LOCATION) else []
                context.bedroom_requirement = ContextQueries._get_field_value(
                    preferences, FieldType.BEDROOMS
                )
                context.price_preference = ContextQueries._get_field_value(
                    preferences, FieldType.PRICE_PREFERENCE
                )
                context.furnishing_preference = ContextQueries._get_field_value(
                    preferences, FieldType.FURNISHING
                )

                # Add decision messages (not all messages)
                context.decision_messages = [
                    MessageSummary(
                        timestamp=msg['timestamp'],
                        content=msg['content'],
                        decision_type=f"{msg['confirmations']}_fields",
                        confirmation_level='explicit'
                    )
                    for msg in preferences.decision_messages
                ]

                context.preferences_confidence = sum(
                    f.confidence for f in preferences.confirmed_fields.values()
                ) / max(1, len(preferences.confirmed_fields))
                context.contradictions = preferences.contradictions

            # Add activity
            context.viewings_scheduled = viewings if isinstance(viewings, list) else []
            context.matches_sent = matches if isinstance(matches, list) else []

            # Computed fields
            if isinstance(timing, dict):
                context.days_since_creation = timing.get('days_since_creation', 0)
                context.is_new_lead = timing.get('is_new_lead', False)
                context.is_cold_lead = timing.get('is_cold_lead', False)

            context.has_viewing_upcoming = len(viewings or []) > 0
            context.has_unresponded_matches = any(
                m.response_status == 'ignored'
                for m in (matches or [])
                if isinstance(m, PropertyMatchSummary)
            )

            return context

        except Exception as e:
            logger.exception(f"Error aggregating lead context for {contact_id}: {e}")
            return None

    @staticmethod
    async def _get_lead_core(db: AsyncSession, contact_id: UUID) -> Optional[Dict]:
        """Fetch lead core fields from database."""
        try:
            query = select(Contact).where(Contact.id == contact_id)
            result = await db.execute(query)
            contact = result.scalar_one_or_none()

            if not contact:
                return None

            return {
                'contact_id': contact.id,
                'full_name': contact.full_name or 'Unknown',
                'email': getattr(contact, 'email', None),
                'whatsapp_number': getattr(contact, 'whatsapp_number', None),
                'created_at': contact.created_at,
                'lead_source': getattr(contact, 'lead_source', 'unknown') or 'unknown',
                'lead_stage': getattr(contact, 'lead_stage', 'greeting') or 'greeting',
                'fit_score': int(getattr(contact, 'fit_score', 0) or 0),
                'engagement_level': getattr(contact, 'engagement_level', 'Cold') or 'Cold',
                'lead_priority': getattr(contact, 'lead_priority', 'Medium') or 'Medium',
            }
        except Exception as e:
            logger.warning(f"Error fetching lead core for {contact_id}: {e}")
            return None

    @staticmethod
    async def _get_lead_confirmed_preferences(
        db: AsyncSession,
        contact_id: UUID
    ) -> Optional[LeadConfirmedPreferences]:
        """
        Extract confirmed preferences from conversation.

        This is the KEY IMPROVEMENT:
        - Analyzes 30 days of conversation
        - Identifies confirmed values (not just last messages)
        - Handles "I prefer option 3" correctly (even if option 6 mentioned later)
        - Flags contradictions for brief
        - Returns high-confidence field values only
        """
        try:
            return await FieldConfirmationEngine.extract_confirmed_preferences(db, contact_id)
        except Exception as e:
            logger.warning(f"Error extracting confirmed preferences for {contact_id}: {e}")
            return None

    @staticmethod
    def _get_field_value(
        preferences: LeadConfirmedPreferences,
        field_type: FieldType,
        suffix: Optional[str] = None
    ) -> Optional[Any]:
        """Extract field value from confirmed preferences."""
        if field_type not in preferences.confirmed_fields:
            return None

        field = preferences.confirmed_fields[field_type]

        # Only return if confidence is sufficient
        if field.confidence < 0.6:
            return None

        value = field.value

        # Handle budget min/max split
        if field_type == FieldType.BUDGET and suffix:
            if isinstance(value, tuple):
                return value[0] if suffix == 'min' else value[1]

        return value

    @staticmethod
    async def _get_lead_viewings(
        db: AsyncSession,
        contact_id: UUID,
        days: int = VIEWING_LOOKBACK_DAYS,
        limit: int = VIEWING_LIMIT
    ) -> List[ViewingSummary]:
        """Fetch recent viewings for lead context."""
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            query = (
                select(Viewing)
                .where(and_(Viewing.contact_id == contact_id, Viewing.created_at >= cutoff))
                .order_by(desc(Viewing.scheduled_date))
                .limit(limit)
            )
            result = await db.execute(query)
            viewings = result.scalars().all() or []

            return [
                ViewingSummary(
                    property_address=(v.property.address if v.property else 'Unknown'),
                    scheduled_at=v.scheduled_date,
                    status=getattr(v, 'status', 'scheduled') or 'scheduled',
                    agent_name=(v.assigned_agent.full_name if v.assigned_agent else None)
                )
                for v in viewings
            ]
        except Exception as e:
            logger.warning(f"Error fetching viewings for lead {contact_id}: {e}")
            return []

    @staticmethod
    async def _get_lead_matches(
        db: AsyncSession,
        contact_id: UUID,
        days: int = MESSAGE_LOOKBACK_DAYS,
        limit: int = MATCH_LIMIT
    ) -> List[PropertyMatchSummary]:
        """Fetch recent property matches for lead context."""
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            query = (
                select(PropertyMatch)
                .where(and_(PropertyMatch.contact_id == contact_id, PropertyMatch.created_at >= cutoff))
                .order_by(desc(PropertyMatch.created_at))
                .limit(limit)
            )
            result = await db.execute(query)
            matches = result.scalars().all() or []

            return [
                PropertyMatchSummary(
                    property_address=(m.property.address if m.property else 'Unknown'),
                    match_score=int(getattr(m, 'match_score', 0) or 0),
                    sent_at=m.created_at,
                    response_status=getattr(m, 'response_status', 'no_response') or 'no_response'
                )
                for m in matches
            ]
        except Exception as e:
            logger.warning(f"Error fetching matches for lead {contact_id}: {e}")
            return []

    @staticmethod
    async def _get_lead_timing(db: AsyncSession, contact_id: UUID) -> Dict:
        """Compute timing-based fields for lead."""
        try:
            query = select(Contact).where(Contact.id == contact_id)
            result = await db.execute(query)
            contact = result.scalar_one_or_none()

            if not contact:
                return {'days_since_creation': 0}

            now = datetime.now(timezone.utc)
            created = contact.created_at or now

            days_since_creation = max(0, (now - created).days)

            return {
                'days_since_creation': days_since_creation,
                'is_new_lead': days_since_creation < 3,
                'is_cold_lead': days_since_creation >= 7,
            }
        except Exception as e:
            logger.warning(f"Error computing lead timing for {contact_id}: {e}")
            return {'days_since_creation': 0}

    # LANDLORD, TENANT, SERVICE PROVIDER, PROPERTY queries remain unchanged
    # (They use database facts, not conversation confirmation)
    # ... [Full implementations same as brief_context_queries_PRODUCTION.py] ...
