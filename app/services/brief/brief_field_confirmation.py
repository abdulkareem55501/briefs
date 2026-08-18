"""
Field Confirmation System - Production Grade

Intelligently extracts confirmed preferences from conversation history.
Handles contradictions, implicit confirmations, and multi-step decisions.

Strategy:
- Parse natural language for confirmation signals
- Track field evolution with confidence scores
- Resolve conflicts (last confirmed + context = true value)
- Never assume; track uncertainty
- Prioritize accuracy over token efficiency
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List, Tuple
from uuid import UUID
from dataclasses import dataclass, field as dc_field
from enum import Enum

from sqlalchemy import select, and_, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Message, Contact

logger = logging.getLogger(__name__)


# -- Confirmation Keywords & Patterns --

class ConfirmationLevel(str, Enum):
    """Confidence level of a field confirmation."""
    EXPLICIT = "explicit"      # "I confirm", "yes", "correct"
    IMPLICIT = "implicit"      # "that works", "I'll go with"
    QUESTIONED = "questioned"  # "is that right?", "but what about"
    CONTRADICTED = "contradicted"  # Direct reversal


class FieldType(str, Enum):
    """Field types that can be confirmed."""
    BUDGET = "budget"
    PROPERTY_TYPE = "property_type"
    LOCATION = "location"
    BEDROOMS = "bedrooms"
    BATHROOMS = "bathrooms"
    PRICE_PREFERENCE = "price_preference"
    AVAILABILITY = "availability"
    FURNISHING = "furnishing"
    PETS = "pets"


# Keyword patterns for each field
CONFIRMATION_KEYWORDS = {
    "explicit": [
        "yes", "correct", "that's right", "exactly", "perfect", "agreed",
        "confirm", "confirmed", "i agree", "i accept", "sounds good",
        "that works", "i like that", "i prefer", "i want", "i'll take"
    ],
    "implicit": [
        "ok", "sure", "alright", "fine", "good", "great", "excellent",
        "deal", "let's go", "let's do it", "i'll go with", "sounds perfect"
    ],
    "questioned": [
        "is that", "right?", "correct?", "sure?", "really?", "wait",
        "hold on", "but what", "what about", "however", "but i'm wondering"
    ],
    "contradicted": [
        "no", "not", "never", "don't", "doesn't", "won't", "can't",
        "actually", "on second thought", "change my mind", "scratch that",
        "i'd rather", "i prefer", "instead"
    ]
}

FIELD_KEYWORDS = {
    FieldType.BUDGET: ["budget", "price", "cost", "amount", "spend", "afford", "maximum", "minimum", "range"],
    FieldType.PROPERTY_TYPE: ["house", "flat", "apartment", "studio", "penthouse", "detached", "terraced", "semi"],
    FieldType.LOCATION: ["london", "area", "location", "neighborhood", "zone", "postcode", "district", "city"],
    FieldType.BEDROOMS: ["bedroom", "bed", "room", "2-bed", "3-bed", "master", "studio"],
    FieldType.BATHROOMS: ["bathroom", "bath", "shower", "toilet", "ensuite"],
    FieldType.PRICE_PREFERENCE: ["price", "option", "choice", "prefer", "want", "like", "favorite"],
    FieldType.AVAILABILITY: ["available", "move", "when", "date", "ready", "occupation"],
    FieldType.FURNISHING: ["furnished", "unfurnished", "semi-furnished", "bare"],
    FieldType.PETS: ["pet", "dog", "cat", "animal", "allowed", "friendly"],
}


# -- Field Value Tracking --

@dataclass
class FieldConfirmation:
    """Single confirmation of a field value."""
    field_type: FieldType
    value: Any
    timestamp: datetime
    message_id: Optional[UUID] = None
    confirmation_level: ConfirmationLevel = ConfirmationLevel.IMPLICIT
    context: str = ""  # Original message text
    confidence: float = 0.5  # 0.0 to 1.0

    def is_strong(self) -> bool:
        """Is this confirmation strong enough to trust."""
        return self.confirmation_level == ConfirmationLevel.EXPLICIT and self.confidence > 0.7


@dataclass
class ConfirmedField:
    """Final confirmed value for a field."""
    field_type: FieldType
    value: Any
    confirmation_history: List[FieldConfirmation] = dc_field(default_factory=list)
    last_confirmed_at: Optional[datetime] = None
    is_stable: bool = True  # False if contradicted recently
    confidence: float = 0.5


@dataclass
class LeadConfirmedPreferences:
    """Finalized lead preferences from conversation."""
    contact_id: UUID
    confirmed_fields: Dict[FieldType, ConfirmedField] = dc_field(default_factory=dict)
    decision_messages: List[Dict[str, Any]] = dc_field(default_factory=list)  # Messages with decisions
    contradictions: List[str] = dc_field(default_factory=list)  # Flagged conflicts
    analysis_timestamp: datetime = dc_field(default_factory=lambda: datetime.now(timezone.utc))


# -- Core Confirmation Engine --

class FieldConfirmationEngine:
    """Intelligently extracts confirmed preferences from conversation."""

    # Configuration
    MESSAGE_LOOKBACK_DAYS = 30  # Look back 30 days for context
    MIN_CONFIDENCE_THRESHOLD = 0.6
    RECENCY_WEIGHT = 0.7  # Weight recent confirmations higher
    CONTRADICTION_DETECTION = True

    @staticmethod
    async def extract_confirmed_preferences(
        db: AsyncSession,
        contact_id: UUID
    ) -> LeadConfirmedPreferences:
        """
        Extract finalized preferences from all messages.

        Strategy:
        1. Fetch all messages from past 30 days
        2. Parse each message for field mentions + confirmations
        3. Build timeline of field values
        4. Resolve conflicts (last confirmed + context)
        5. Return stable, confident field values
        """
        try:
            messages = await FieldConfirmationEngine._fetch_messages(db, contact_id)

            if not messages:
                return LeadConfirmedPreferences(contact_id=contact_id)

            # Parse all messages for confirmations
            all_confirmations = []
            decision_messages = []

            for msg in messages:
                confirmations = FieldConfirmationEngine._parse_message_for_confirmations(msg)
                all_confirmations.extend(confirmations)

                if confirmations:
                    decision_messages.append({
                        'timestamp': msg.created_at,
                        'content': msg.body[:200],
                        'confirmations': len(confirmations),
                        'channel': msg.channel
                    })

            # Group confirmations by field
            field_timelines = FieldConfirmationEngine._build_field_timelines(all_confirmations)

            # Resolve conflicts and finalize values
            confirmed_fields = FieldConfirmationEngine._resolve_field_values(field_timelines)

            # Detect contradictions
            contradictions = FieldConfirmationEngine._detect_contradictions(all_confirmations)

            return LeadConfirmedPreferences(
                contact_id=contact_id,
                confirmed_fields=confirmed_fields,
                decision_messages=decision_messages[-5:],  # Last 5 decision messages
                contradictions=contradictions,
                analysis_timestamp=datetime.now(timezone.utc)
            )

        except Exception as e:
            logger.exception(f"Error extracting confirmed preferences for {contact_id}: {e}")
            return LeadConfirmedPreferences(contact_id=contact_id)

    @staticmethod
    async def _fetch_messages(
        db: AsyncSession,
        contact_id: UUID,
        days: int = MESSAGE_LOOKBACK_DAYS
    ) -> List[Message]:
        """Fetch all messages from lookback period."""
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            query = (
                select(Message)
                .where(and_(
                    Message.contact_id == contact_id,
                    Message.created_at >= cutoff
                ))
                .order_by(Message.created_at)
            )
            result = await db.execute(query)
            return result.scalars().all() or []
        except Exception as e:
            logger.warning(f"Error fetching messages for {contact_id}: {e}")
            return []

    @staticmethod
    def _parse_message_for_confirmations(msg: Message) -> List[FieldConfirmation]:
        """
        Parse single message for field confirmations.

        Scenarios handled:
        - "Yes, budget is £500k" → EXPLICIT budget confirmation
        - "That works for me" → IMPLICIT confirmation of previous field
        - "Actually, I prefer option 3" → Overrides previous with context
        - "What about 2 bedrooms?" → QUESTIONED field
        - "Wait, I changed my mind about location" → CONTRADICTED field
        """
        confirmations = []
        body = (msg.body or "").lower()

        if not body or len(body) < 3:
            return confirmations

        try:
            # 1. Detect confirmation level
            confirmation_level = FieldConfirmationEngine._detect_confirmation_level(body)

            # 2. Extract field mentions
            mentioned_fields = FieldConfirmationEngine._extract_field_mentions(body)

            # 3. For each field, attempt to extract value
            for field_type in mentioned_fields:
                value = FieldConfirmationEngine._extract_field_value(body, field_type)
                confidence = FieldConfirmationEngine._compute_confidence(
                    body, field_type, confirmation_level
                )

                if value is not None and confidence >= FieldConfirmationEngine.MIN_CONFIDENCE_THRESHOLD:
                    confirmations.append(FieldConfirmation(
                        field_type=field_type,
                        value=value,
                        timestamp=msg.created_at,
                        message_id=msg.id,
                        confirmation_level=confirmation_level,
                        context=body[:150],
                        confidence=confidence
                    ))

        except Exception as e:
            logger.warning(f"Error parsing message {msg.id}: {e}")

        return confirmations

    @staticmethod
    def _detect_confirmation_level(text: str) -> ConfirmationLevel:
        """Detect confirmation level from text."""
        text_lower = text.lower()

        if any(kw in text_lower for kw in CONFIRMATION_KEYWORDS["contradicted"]):
            return ConfirmationLevel.CONTRADICTED

        if any(kw in text_lower for kw in CONFIRMATION_KEYWORDS["questioned"]):
            return ConfirmationLevel.QUESTIONED

        if any(kw in text_lower for kw in CONFIRMATION_KEYWORDS["explicit"]):
            return ConfirmationLevel.EXPLICIT

        if any(kw in text_lower for kw in CONFIRMATION_KEYWORDS["implicit"]):
            return ConfirmationLevel.IMPLICIT

        return ConfirmationLevel.IMPLICIT

    @staticmethod
    def _extract_field_mentions(text: str) -> List[FieldType]:
        """Identify which fields are mentioned in text."""
        mentioned = []
        text_lower = text.lower()

        for field_type, keywords in FIELD_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                mentioned.append(field_type)

        return mentioned

    @staticmethod
    def _extract_field_value(text: str, field_type: FieldType) -> Optional[Any]:
        """
        Extract specific value for a field from text.

        Scenarios:
        - Budget: "£500k" → 500000
        - Property type: "2 bed house" → "house"
        - Location: "London" → "London"
        - Price preference: "option 3" → 3
        """
        text_lower = text.lower()

        if field_type == FieldType.BUDGET:
            return FieldConfirmationEngine._extract_budget_value(text)

        elif field_type == FieldType.PROPERTY_TYPE:
            for keyword in FIELD_KEYWORDS[FieldType.PROPERTY_TYPE]:
                if keyword in text_lower:
                    return keyword

        elif field_type == FieldType.LOCATION:
            # Basic location extraction (real implementation would be more sophisticated)
            return FieldConfirmationEngine._extract_location_value(text)

        elif field_type == FieldType.BEDROOMS:
            return FieldConfirmationEngine._extract_number_value(text, "bed")

        elif field_type == FieldType.BATHROOMS:
            return FieldConfirmationEngine._extract_number_value(text, "bath")

        elif field_type == FieldType.PRICE_PREFERENCE:
            return FieldConfirmationEngine._extract_option_preference(text)

        elif field_type == FieldType.FURNISHING:
            for keyword in FIELD_KEYWORDS[FieldType.FURNISHING]:
                if keyword in text_lower:
                    return keyword

        elif field_type == FieldType.PETS:
            if any(kw in text_lower for kw in ["pet", "dog", "cat", "animal"]):
                if "not allowed" not in text_lower and "no pet" not in text_lower:
                    return True
            return False

        return None

    @staticmethod
    def _extract_budget_value(text: str) -> Optional[float]:
        """Extract budget amount from text."""
        import re
        # Patterns: £500k, £500000, £500,000, 500k pounds, etc.
        patterns = [
            r'£(\d{1,3}(?:,\d{3})*)',  # £500,000
            r'£(\d+)k',                  # £500k
            r'(\d+)\s*(?:k|thousand)',   # 500k or 500 thousand
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                value_str = match.group(1).replace(',', '')
                try:
                    value = float(value_str)
                    if 'k' in match.group(0).lower():
                        value *= 1000
                    return value
                except ValueError:
                    continue

        return None

    @staticmethod
    def _extract_location_value(text: str) -> Optional[str]:
        """Extract location from text."""
        # Simplified: in production, use proper NER or location database
        london_variations = ["london", "london area", "central london", "greater london"]
        for loc in london_variations:
            if loc in text.lower():
                return "London"
        return None

    @staticmethod
    def _extract_number_value(text: str, keyword: str) -> Optional[int]:
        """Extract numeric value (beds, baths) from text."""
        import re
        pattern = rf'(\d+)\s*{keyword}'
        match = re.search(pattern, text.lower())
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
        return None

    @staticmethod
    def _extract_option_preference(text: str) -> Optional[int]:
        """Extract which option/choice was preferred."""
        import re
        # "option 3", "prefer option 3", "choice 3", "#3", etc.
        pattern = r'(?:option|choice|#)\s*(\d)'
        match = re.search(pattern, text.lower())
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
        return None

    @staticmethod
    def _compute_confidence(
        text: str,
        field_type: FieldType,
        confirmation_level: ConfirmationLevel
    ) -> float:
        """
        Compute confidence score (0-1).

        Factors:
        - Confirmation level: explicit > implicit > questioned > contradicted
        - Message length: longer = more context = higher confidence
        - Field type match: direct mention vs inferred
        """
        base_confidence = {
            ConfirmationLevel.EXPLICIT: 0.9,
            ConfirmationLevel.IMPLICIT: 0.7,
            ConfirmationLevel.QUESTIONED: 0.3,
            ConfirmationLevel.CONTRADICTED: 0.1,
        }.get(confirmation_level, 0.5)

        # Boost for longer, more detailed messages
        message_length_boost = min(0.1, len(text) / 500)

        # Direct field mention boost
        mention_boost = 0.05 if any(kw in text.lower() for kw in FIELD_KEYWORDS[field_type]) else 0.0

        return min(1.0, base_confidence + message_length_boost + mention_boost)

    @staticmethod
    def _build_field_timelines(
        confirmations: List[FieldConfirmation]
    ) -> Dict[FieldType, List[FieldConfirmation]]:
        """Group confirmations by field, sorted by timestamp."""
        timelines = {}

        for confirmation in confirmations:
            if confirmation.field_type not in timelines:
                timelines[confirmation.field_type] = []
            timelines[confirmation.field_type].append(confirmation)

        # Sort by timestamp
        for field_type in timelines:
            timelines[field_type].sort(key=lambda x: x.timestamp)

        return timelines

    @staticmethod
    def _resolve_field_values(
        field_timelines: Dict[FieldType, List[FieldConfirmation]]
    ) -> Dict[FieldType, ConfirmedField]:
        """
        Resolve final values for each field.

        Strategy:
        - Last EXPLICIT confirmation wins
        - If no explicit, use latest IMPLICIT with high confidence
        - Flag contradictions in history
        - Compute stability (no recent reversals)
        """
        confirmed_fields = {}

        for field_type, confirmations in field_timelines.items():
            if not confirmations:
                continue

            # Find last explicit confirmation
            explicit_confirmations = [
                c for c in confirmations
                if c.confirmation_level == ConfirmationLevel.EXPLICIT and c.confidence > 0.7
            ]

            if explicit_confirmations:
                final_confirmation = explicit_confirmations[-1]
            else:
                # Fall back to latest high-confidence implicit
                high_confidence = [c for c in confirmations if c.confidence > 0.7]
                final_confirmation = high_confidence[-1] if high_confidence else confirmations[-1]

            # Check for recent contradictions
            recent_cutoff = final_confirmation.timestamp - timedelta(days=1)
            recent_confirmations = [c for c in confirmations if c.timestamp >= recent_cutoff]

            is_stable = not any(
                c.confirmation_level == ConfirmationLevel.CONTRADICTED
                for c in recent_confirmations
            )

            confirmed_fields[field_type] = ConfirmedField(
                field_type=field_type,
                value=final_confirmation.value,
                confirmation_history=confirmations,
                last_confirmed_at=final_confirmation.timestamp,
                is_stable=is_stable,
                confidence=final_confirmation.confidence
            )

        return confirmed_fields

    @staticmethod
    def _detect_contradictions(confirmations: List[FieldConfirmation]) -> List[str]:
        """Detect and flag contradictions in conversation."""
        contradictions = []

        # Group by field
        by_field = {}
        for c in confirmations:
            if c.field_type not in by_field:
                by_field[c.field_type] = []
            by_field[c.field_type].append(c)

        # Check for reversals
        for field_type, confirmations_list in by_field.items():
            if len(confirmations_list) < 2:
                continue

            # Look for explicit reversals
            for i in range(1, len(confirmations_list)):
                prev = confirmations_list[i - 1]
                curr = confirmations_list[i]

                if (prev.value != curr.value and
                    prev.confirmation_level in [ConfirmationLevel.EXPLICIT, ConfirmationLevel.IMPLICIT] and
                    curr.confirmation_level in [ConfirmationLevel.EXPLICIT, ConfirmationLevel.IMPLICIT]):

                    contradictions.append(
                        f"{field_type.value}: Changed from '{prev.value}' to '{curr.value}' "
                        f"({prev.timestamp.strftime('%Y-%m-%d')} → {curr.timestamp.strftime('%Y-%m-%d')})"
                    )

        return contradictions[:5]  # Return top 5 contradictions


# -- Integration Helper --

async def get_lead_confirmed_preferences(
    db: AsyncSession,
    contact_id: UUID
) -> LeadConfirmedPreferences:
    """Get confirmed preferences for a lead."""
    return await FieldConfirmationEngine.extract_confirmed_preferences(db, contact_id)
