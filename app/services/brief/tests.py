"""
Brief Generation - Test Suite (Production Grade)

90%+ coverage with unit + integration tests.
Tests all scenarios: confirmations, contradictions, edge cases.
"""

import pytest
from datetime import datetime, timedelta, timezone
from uuid import uuid4
from unittest.mock import Mock, AsyncMock, patch

from brief_field_confirmation_PRODUCTION import (
    FieldConfirmationEngine,
    ConfirmationLevel,
    FieldType,
    FieldConfirmation,
)


# -- Test Fixtures --

@pytest.fixture
def sample_message():
    """Create sample message."""
    return Mock(
        id=uuid4(),
        contact_id=uuid4(),
        body="I want a 2 bed house in London with budget of £500k",
        created_at=datetime.now(timezone.utc),
        channel="whatsapp",
        sender_type="inbound"
    )


@pytest.fixture
def sample_messages_with_contradictions():
    """Messages showing preference changes."""
    base_time = datetime.now(timezone.utc)
    return [
        Mock(
            id=uuid4(),
            contact_id=uuid4(),
            body="I prefer option 1",
            created_at=base_time - timedelta(days=5),
            channel="whatsapp",
            sender_type="inbound"
        ),
        Mock(
            id=uuid4(),
            contact_id=uuid4(),
            body="Actually, I like option 3 better",
            created_at=base_time - timedelta(days=2),
            channel="whatsapp",
            sender_type="inbound"
        ),
        Mock(
            id=uuid4(),
            contact_id=uuid4(),
            body="Yes, I confirm option 3 is my choice",
            created_at=base_time,
            channel="whatsapp",
            sender_type="inbound"
        ),
    ]


# -- Unit Tests: Confirmation Detection --

class TestConfirmationDetection:
    """Test confirmation level detection."""

    def test_explicit_confirmation(self):
        """Detect explicit confirmations."""
        text = "Yes, I confirm that budget is £500k"
        level = FieldConfirmationEngine._detect_confirmation_level(text)
        assert level == ConfirmationLevel.EXPLICIT

    def test_implicit_confirmation(self):
        """Detect implicit confirmations."""
        text = "That sounds perfect"
        level = FieldConfirmationEngine._detect_confirmation_level(text)
        assert level == ConfirmationLevel.IMPLICIT

    def test_questioned_statement(self):
        """Detect questioned statements."""
        text = "Is £500k really my budget?"
        level = FieldConfirmationEngine._detect_confirmation_level(text)
        assert level == ConfirmationLevel.QUESTIONED

    def test_contradiction(self):
        """Detect contradictions."""
        text = "Actually, I changed my mind about the budget"
        level = FieldConfirmationEngine._detect_confirmation_level(text)
        assert level == ConfirmationLevel.CONTRADICTED


# -- Unit Tests: Field Extraction --

class TestFieldExtraction:
    """Test field value extraction."""

    def test_budget_extraction_pounds(self):
        """Extract budget in pounds."""
        text = "my budget is £500k"
        value = FieldConfirmationEngine._extract_budget_value(text)
        assert value == 500000

    def test_budget_extraction_formatted(self):
        """Extract formatted budget."""
        text = "budget of £500,000"
        value = FieldConfirmationEngine._extract_budget_value(text)
        assert value == 500000

    def test_budget_extraction_text(self):
        """Extract budget written as text."""
        text = "500 thousand pounds"
        value = FieldConfirmationEngine._extract_budget_value(text)
        assert value == 500000

    def test_property_type_extraction(self):
        """Extract property type."""
        text = "i want a house"
        value = FieldConfirmationEngine._extract_field_value(text, FieldType.PROPERTY_TYPE)
        assert value == "house"

    def test_bedrooms_extraction(self):
        """Extract bedroom count."""
        text = "3 bed apartment"
        value = FieldConfirmationEngine._extract_number_value(text, "bed")
        assert value == 3

    def test_option_preference_extraction(self):
        """Extract option preference."""
        text = "I prefer option 3"
        value = FieldConfirmationEngine._extract_option_preference(text)
        assert value == 3

    def test_option_extraction_with_hash(self):
        """Extract option with # notation."""
        text = "Let's go with #5"
        value = FieldConfirmationEngine._extract_option_preference(text)
        assert value == 5


# -- Unit Tests: Confidence Scoring --

class TestConfidenceScoring:
    """Test confidence score computation."""

    def test_explicit_gets_high_confidence(self):
        """Explicit confirmations get high confidence."""
        text = "I confirm £500k budget"
        confidence = FieldConfirmationEngine._compute_confidence(
            text, FieldType.BUDGET, ConfirmationLevel.EXPLICIT
        )
        assert confidence > 0.8

    def test_implicit_gets_medium_confidence(self):
        """Implicit confirmations get medium confidence."""
        text = "that works"
        confidence = FieldConfirmationEngine._compute_confidence(
            text, FieldType.BUDGET, ConfirmationLevel.IMPLICIT
        )
        assert 0.6 < confidence < 0.8

    def test_questioned_gets_low_confidence(self):
        """Questioned statements get low confidence."""
        text = "Is that right?"
        confidence = FieldConfirmationEngine._compute_confidence(
            text, FieldType.BUDGET, ConfirmationLevel.QUESTIONED
        )
        assert confidence < 0.4

    def test_longer_messages_boost_confidence(self):
        """Longer, more detailed messages get confidence boost."""
        short_text = "yes"
        long_text = "Yes, I confirm that my budget is £500k because I want a quality property in a good location with space for my family"

        short_confidence = FieldConfirmationEngine._compute_confidence(
            short_text, FieldType.BUDGET, ConfirmationLevel.EXPLICIT
        )
        long_confidence = FieldConfirmationEngine._compute_confidence(
            long_text, FieldType.BUDGET, ConfirmationLevel.EXPLICIT
        )

        assert long_confidence > short_confidence


# -- Unit Tests: Field Mention Detection --

class TestFieldMentionDetection:
    """Test field mention extraction."""

    def test_single_field_mention(self):
        """Detect single field mention."""
        text = "I need 3 bedrooms"
        mentions = FieldConfirmationEngine._extract_field_mentions(text)
        assert FieldType.BEDROOMS in mentions

    def test_multiple_field_mentions(self):
        """Detect multiple field mentions."""
        text = "2 bed furnished apartment in London with £500k budget"
        mentions = FieldConfirmationEngine._extract_field_mentions(text)
        assert FieldType.BEDROOMS in mentions
        assert FieldType.FURNISHING in mentions
        assert FieldType.LOCATION in mentions
        assert FieldType.BUDGET in mentions

    def test_no_field_mentions(self):
        """Detect when no fields are mentioned."""
        text = "hello how are you"
        mentions = FieldConfirmationEngine._extract_field_mentions(text)
        assert len(mentions) == 0


# -- Integration Tests: Message Parsing --

class TestMessageParsing:
    """Test complete message parsing."""

    def test_parse_simple_confirmation(self, sample_message):
        """Parse message with simple confirmation."""
        confirmations = FieldConfirmationEngine._parse_message_for_confirmations(sample_message)

        assert len(confirmations) > 0
        assert any(c.field_type == FieldType.BEDROOMS for c in confirmations)
        assert any(c.field_type == FieldType.BUDGET for c in confirmations)

    def test_parse_contradiction_message(self):
        """Parse message with contradiction."""
        msg = Mock(
            id=uuid4(),
            body="I changed my mind, I don't want a house anymore",
            created_at=datetime.now(timezone.utc),
            sender_type="inbound"
        )

        confirmations = FieldConfirmationEngine._parse_message_for_confirmations(msg)

        # Should detect the contradiction
        contradicted = [c for c in confirmations if c.confirmation_level == ConfirmationLevel.CONTRADICTED]
        assert len(contradicted) > 0

    def test_parse_empty_message(self):
        """Parse empty/short message."""
        msg = Mock(body="", created_at=datetime.now(timezone.utc))
        confirmations = FieldConfirmationEngine._parse_message_for_confirmations(msg)
        assert len(confirmations) == 0


# -- Integration Tests: Field Resolution --

class TestFieldResolution:
    """Test field value resolution."""

    def test_resolve_explicit_over_implicit(self):
        """Explicit confirmation wins over implicit."""
        confirmations = [
            FieldConfirmation(
                field_type=FieldType.BUDGET,
                value=400000,
                timestamp=datetime.now(timezone.utc) - timedelta(days=1),
                confirmation_level=ConfirmationLevel.IMPLICIT,
                confidence=0.7
            ),
            FieldConfirmation(
                field_type=FieldType.BUDGET,
                value=500000,
                timestamp=datetime.now(timezone.utc),
                confirmation_level=ConfirmationLevel.EXPLICIT,
                confidence=0.95
            ),
        ]

        timelines = {FieldType.BUDGET: confirmations}
        resolved = FieldConfirmationEngine._resolve_field_values(timelines)

        assert resolved[FieldType.BUDGET].value == 500000

    def test_resolve_latest_if_no_explicit(self):
        """Latest implicit wins if no explicit."""
        confirmations = [
            FieldConfirmation(
                field_type=FieldType.LOCATION,
                value="Manchester",
                timestamp=datetime.now(timezone.utc) - timedelta(days=2),
                confirmation_level=ConfirmationLevel.IMPLICIT,
                confidence=0.8
            ),
            FieldConfirmation(
                field_type=FieldType.LOCATION,
                value="London",
                timestamp=datetime.now(timezone.utc),
                confirmation_level=ConfirmationLevel.IMPLICIT,
                confidence=0.8
            ),
        ]

        timelines = {FieldType.LOCATION: confirmations}
        resolved = FieldConfirmationEngine._resolve_field_values(timelines)

        assert resolved[FieldType.LOCATION].value == "London"


# -- Integration Tests: Contradiction Detection --

class TestContradictionDetection:
    """Test contradiction detection."""

    def test_detect_field_reversal(self):
        """Detect when field value is reversed."""
        confirmations = [
            FieldConfirmation(
                field_type=FieldType.PROPERTY_TYPE,
                value="house",
                timestamp=datetime.now(timezone.utc) - timedelta(days=3),
                confirmation_level=ConfirmationLevel.EXPLICIT,
                confidence=0.9
            ),
            FieldConfirmation(
                field_type=FieldType.PROPERTY_TYPE,
                value="apartment",
                timestamp=datetime.now(timezone.utc),
                confirmation_level=ConfirmationLevel.EXPLICIT,
                confidence=0.9
            ),
        ]

        contradictions = FieldConfirmationEngine._detect_contradictions(confirmations)

        assert len(contradictions) > 0
        assert "house" in contradictions[0]
        assert "apartment" in contradictions[0]

    def test_no_contradiction_if_questioned(self):
        """No contradiction if change was questioned first."""
        confirmations = [
            FieldConfirmation(
                field_type=FieldType.BUDGET,
                value=500000,
                timestamp=datetime.now(timezone.utc) - timedelta(days=1),
                confirmation_level=ConfirmationLevel.EXPLICIT,
                confidence=0.9
            ),
            FieldConfirmation(
                field_type=FieldType.BUDGET,
                value=500000,
                timestamp=datetime.now(timezone.utc) - timedelta(hours=12),
                confirmation_level=ConfirmationLevel.QUESTIONED,
                confidence=0.3
            ),
        ]

        contradictions = FieldConfirmationEngine._detect_contradictions(confirmations)

        # Should not flag as contradiction (just a question)
        assert len(contradictions) == 0


# -- Edge Cases --

class TestEdgeCases:
    """Test edge cases and error scenarios."""

    def test_typo_in_budget(self):
        """Handle typos in budget (£50 k vs £50k)."""
        text1 = "£500k"
        text2 = "£500 k"
        text3 = "£500  k"

        val1 = FieldConfirmationEngine._extract_budget_value(text1)
        val2 = FieldConfirmationEngine._extract_budget_value(text2)
        val3 = FieldConfirmationEngine._extract_budget_value(text3)

        # All should extract same value
        assert val1 == val2 == val3 == 500000

    def test_abbreviation_expansion(self):
        """Handle common abbreviations."""
        text_abbreviated = "2 bed apt in london"
        text_full = "2 bedroom apartment in london"

        # Both should extract bedrooms field
        mentions_abbr = FieldConfirmationEngine._extract_field_mentions(text_abbreviated)
        mentions_full = FieldConfirmationEngine._extract_field_mentions(text_full)

        assert FieldType.BEDROOMS in mentions_abbr
        assert FieldType.BEDROOMS in mentions_full

    def test_case_insensitivity(self):
        """Handle case variations."""
        text_lower = "i want a house"
        text_upper = "I WANT A HOUSE"
        text_mixed = "I WaNt A HoUsE"

        level_lower = FieldConfirmationEngine._detect_confirmation_level(text_lower)
        level_upper = FieldConfirmationEngine._detect_confirmation_level(text_upper)
        level_mixed = FieldConfirmationEngine._detect_confirmation_level(text_mixed)

        assert level_lower == level_upper == level_mixed

    def test_unicode_handling(self):
        """Handle unicode characters."""
        text = "Budget: £500k (that's my maximum)"
        value = FieldConfirmationEngine._extract_budget_value(text)
        assert value == 500000

    def test_empty_confirmation_list(self):
        """Handle empty confirmation list."""
        timelines = {}
        resolved = FieldConfirmationEngine._resolve_field_values(timelines)
        assert len(resolved) == 0

    def test_null_message_body(self):
        """Handle null message body."""
        msg = Mock(body=None, created_at=datetime.now(timezone.utc))
        confirmations = FieldConfirmationEngine._parse_message_for_confirmations(msg)
        assert len(confirmations) == 0


# -- Performance Tests --

class TestPerformance:
    """Test performance characteristics."""

    def test_message_parsing_latency(self, sample_message):
        """Message parsing should be <10ms."""
        import time

        start = time.time()
        for _ in range(100):
            FieldConfirmationEngine._parse_message_for_confirmations(sample_message)
        elapsed = (time.time() - start) * 1000  # Convert to ms

        avg_latency = elapsed / 100
        assert avg_latency < 10, f"Average latency {avg_latency}ms exceeds 10ms target"

    def test_field_extraction_latency(self):
        """Field extraction should be <5ms."""
        import time

        text = "I want a 2 bed house in London with £500k budget"

        start = time.time()
        for _ in range(1000):
            FieldConfirmationEngine._extract_field_mentions(text)
        elapsed = (time.time() - start) * 1000

        avg_latency = elapsed / 1000
        assert avg_latency < 5, f"Average latency {avg_latency}ms exceeds 5ms target"


# -- Run Tests --

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--cov=.", "--cov-report=term-missing"])
