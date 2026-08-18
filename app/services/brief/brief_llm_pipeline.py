"""
Record Brief - LLM Pipeline (Production Grade)

Two-stage pipeline: Haiku (fact extraction) → Sonnet (narrative generation)
With timeout protection, retry logic, and fallback error handling.
"""

import asyncio
import json
import logging
import re
from datetime import datetime
from typing import Optional, Dict, Any

from anthropic import AsyncAnthropic, APIError, APIConnectionError, RateLimitError

from app.config import settings

logger = logging.getLogger(__name__)


# -- Configuration --

class BriefPromptConfig:
    """LLM model and prompt configuration."""

    HAIKU_MODEL = "claude-3.5-haiku"        # ✅ FIXED: Was claude-3-5-haiku
    SONNET_MODEL = "claude-3.5-sonnet"      # ✅ FIXED: Was claude-3-5-sonnet
    HAIKU_TEMPERATURE = 0.2
    SONNET_TEMPERATURE = 0.7
    HAIKU_MAX_TOKENS = 600
    SONNET_MAX_TOKENS = 400

    @staticmethod
    def get_fact_prompt(record_type: str) -> str:
        """Get structured fact extraction prompt for Haiku."""
        prompts = {
            'lead': """Extract structured facts from this lead's profile data.
Return ONLY valid JSON (no markdown, no explanation):
{
  "primary_summary": "One-line summary of lead status",
  "key_facts": ["fact1", "fact2", "fact3"],
  "red_flags": ["issue1", "issue2"],
  "action_items": ["action1", "action2"],
  "confidence": 0.85
}

Lead Data:
{data}
""",
            'landlord': """Extract structured facts from this landlord's profile.
Return ONLY valid JSON (no markdown):
{
  "primary_summary": "Portfolio health summary",
  "key_facts": ["fact1", "fact2", "fact3"],
  "red_flags": ["issue1"],
  "action_items": ["action1"],
  "confidence": 0.85
}

Landlord Data:
{data}
""",
            'tenant': """Extract structured facts from this tenant's tenancy.
Return ONLY valid JSON (no markdown):
{
  "primary_summary": "Tenancy status summary",
  "key_facts": ["fact1", "fact2"],
  "red_flags": ["risk1"],
  "action_items": ["action1"],
  "confidence": 0.85
}

Tenant Data:
{data}
""",
            'service_provider': """Extract facts from this service provider's profile.
Return ONLY valid JSON (no markdown):
{
  "primary_summary": "Provider qualification summary",
  "key_facts": ["fact1"],
  "red_flags": [],
  "action_items": [],
  "confidence": 0.85
}

Provider Data:
{data}
""",
            'property': """Extract facts from this property's market status.
Return ONLY valid JSON (no markdown):
{
  "primary_summary": "Property market position",
  "key_facts": ["fact1", "fact2"],
  "red_flags": ["issue1"],
  "action_items": ["action1"],
  "confidence": 0.85
}

Property Data:
{data}
"""
        }
        return prompts.get(record_type, prompts['lead'])

    @staticmethod
    def get_narrative_prompt(record_type: str) -> str:
        """Get narrative generation prompt for Sonnet."""
        prompts = {
            'lead': """Using these facts, write a 1-2 sentence handover note for the sales team.
Format: "Lead status: [summary]. Context: [2-3 key facts]. Next steps: [action]."

Facts:
{facts}

Write natural, conversational prose (no bullet points):
""",
            'landlord': """Write a 1-2 sentence portfolio summary for the agency manager.
Format: "Portfolio status: [summary]. Key insight: [fact]. Next action: [action]."

Facts:
{facts}

Write natural prose:
""",
            'tenant': """Write a 1-2 sentence tenancy status note.
Format: "Tenancy status: [summary]. Alert: [if needed]. Action: [if needed]."

Facts:
{facts}

Write natural prose:
""",
            'service_provider': """Write a 1 sentence provider qualification summary.

Facts:
{facts}

Write briefly:
""",
            'property': """Write a 1-2 sentence market status summary for the sales team.
Format: "Property status: [summary]. Market signal: [momentum]. Action: [if needed]."

Facts:
{facts}

Write natural prose:
"""
        }
        return prompts.get(record_type, prompts['lead'])


# -- Retry Logic --

def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """Retry decorator with exponential backoff for transient failures."""
    def decorator(func):
        async def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except (RateLimitError, APIConnectionError) as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                except APIError as e:
                    raise
            raise last_error or APIError("Max retries exceeded")
        return wrapper
    return decorator


# -- Exceptions --

class LLMPipelineError(Exception):
    """Base exception for LLM pipeline failures."""
    pass


class FactExtractionError(LLMPipelineError):
    """Error during fact extraction stage."""
    pass


class NarrativeGenerationError(LLMPipelineError):
    """Error during narrative generation stage."""
    pass


class MalformedFactsError(LLMPipelineError):
    """Returned facts don't match expected schema."""
    pass


# -- Fact Extractor (Stage 1: Haiku) --

class FactExtractor:
    """Extract structured facts using Claude Haiku."""

    def __init__(self, api_key: str = None):
        self.client = AsyncAnthropic(api_key=api_key or settings.ANTHROPIC_API_KEY)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    async def extract_facts(self, record_type: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract structured facts from context using Haiku.

        Returns:
            Dict with: primary_summary, key_facts, red_flags, action_items, confidence
        """
        try:
            context_json = json.dumps(context, default=str, indent=2)[:2000]
            prompt = BriefPromptConfig.get_fact_prompt(record_type).replace("{data}", context_json)

            message = await asyncio.wait_for(
                self.client.messages.create(
                    model=BriefPromptConfig.HAIKU_MODEL,
                    max_tokens=BriefPromptConfig.HAIKU_MAX_TOKENS,
                    temperature=BriefPromptConfig.HAIKU_TEMPERATURE,
                    messages=[{"role": "user", "content": prompt}]
                ),
                timeout=10.0
            )

            response_text = message.content[0].text.strip()
            facts = self._parse_facts_json(response_text)

            if facts.get('confidence', 0) < 0.7:
                logger.warning(f"Low confidence facts ({facts['confidence']}) for {record_type}")

            return facts

        except asyncio.TimeoutError as e:
            logger.error(f"Fact extraction timeout for {record_type}")
            raise FactExtractionError(f"LLM timeout for {record_type}") from e
        except Exception as e:
            logger.error(f"Fact extraction error for {record_type}: {e}")
            raise FactExtractionError(f"Failed to extract facts for {record_type}: {e}") from e

    @staticmethod
    def _parse_facts_json(response_text: str) -> Dict[str, Any]:
        """Parse JSON response, handling markdown-wrapped JSON."""
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response_text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except json.JSONDecodeError:
                    pass

            logger.warning(f"Could not parse facts JSON")
            return {
                "primary_summary": "Unable to extract summary",
                "key_facts": [],
                "red_flags": [],
                "action_items": [],
                "confidence": 0.0
            }


# -- Narrative Generator (Stage 2: Sonnet) --

class NarrativeGenerator:
    """Generate natural language narrative using Claude Sonnet."""

    def __init__(self, api_key: str = None):
        self.client = AsyncAnthropic(api_key=api_key or settings.ANTHROPIC_API_KEY)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    async def generate_narrative(self, record_type: str, facts: Dict[str, Any]) -> str:
        """
        Generate natural language narrative from facts using Sonnet.

        Returns:
            Brief text (80-120 words)
        """
        try:
            facts_json = json.dumps(facts, indent=2)
            prompt = BriefPromptConfig.get_narrative_prompt(record_type).replace("{facts}", facts_json)

            message = await asyncio.wait_for(
                self.client.messages.create(
                    model=BriefPromptConfig.SONNET_MODEL,
                    max_tokens=BriefPromptConfig.SONNET_MAX_TOKENS,
                    temperature=BriefPromptConfig.SONNET_TEMPERATURE,
                    messages=[{"role": "user", "content": prompt}]
                ),
                timeout=10.0
            )

            narrative = message.content[0].text.strip()
            return narrative

        except asyncio.TimeoutError as e:
            logger.error(f"Narrative generation timeout for {record_type}")
            raise NarrativeGenerationError(f"LLM timeout for {record_type}") from e
        except Exception as e:
            logger.error(f"Narrative generation error for {record_type}: {e}")
            raise NarrativeGenerationError(f"Failed to generate narrative for {record_type}: {e}") from e


# -- Brief Generator Orchestrator --

class BriefGenerator:
    """Orchestrate two-stage pipeline: Haiku (facts) → Sonnet (prose)."""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or settings.ANTHROPIC_API_KEY
        self.fact_extractor = FactExtractor(api_key=self.api_key)
        self.narrative_generator = NarrativeGenerator(api_key=self.api_key)

    async def generate_brief(
        self, record_type: str, context: Dict[str, Any]
    ) -> str:
        """
        Generate complete brief using two-stage pipeline.

        Stage 1: Extract facts from context (Haiku)
        Stage 2: Generate narrative from facts (Sonnet)

        Returns:
            Brief text
        """
        try:
            logger.info(f"Stage 1: Extracting facts for {record_type}")
            facts = await self.fact_extractor.extract_facts(record_type, context)

            logger.info(f"Stage 2: Generating narrative for {record_type}")
            narrative = await self.narrative_generator.generate_narrative(record_type, facts)

            return narrative

        except Exception as e:
            logger.error(f"Brief generation failed for {record_type}: {e}")
            raise LLMPipelineError(f"Pipeline failed: {e}") from e


# -- Safe Wrapper (4-Level Fallback) --

async def safe_generate_brief(
    record_type: str,
    context: Dict[str, Any],
    generator: BriefGenerator
) -> str:
    """
    Generate brief with 4-level fallback (never fails).

    Level 1: LLM success → return narrative
    Level 2: LLM failed → return formatted context data
    Level 3: Formatting failed → return empty brief
    Level 4: Never crash → always return something
    """
    try:
        brief = await generator.generate_brief(record_type, context)
        logger.info(f"Generated brief for {record_type}")
        return brief

    except LLMPipelineError as e:
        logger.warning(f"LLM pipeline failed: {e}, using fallback")
        try:
            fallback = _generate_fallback_brief(record_type, context)
            logger.info(f"Using fallback brief for {record_type}")
            return fallback
        except Exception as fallback_err:
            logger.warning(f"Fallback formatting failed: {fallback_err}")
            return f"Brief unavailable for {record_type}. Please try again later."


def _generate_fallback_brief(record_type: str, context: Dict[str, Any]) -> str:
    """Format context data as fallback brief when LLM unavailable."""

    if record_type == 'lead':
        name = context.get('full_name', 'Lead')
        stage = context.get('lead_stage', 'greeting')
        priority = context.get('lead_priority', 'Medium')
        return f"{name} is at stage '{stage}' with {priority} priority."

    elif record_type == 'landlord':
        name = context.get('full_name', 'Landlord')
        props = context.get('active_property_count', 0)
        return f"{name} manages {props} active properties."

    elif record_type == 'tenant':
        name = context.get('full_name', 'Tenant')
        status = context.get('tenancy_status', 'unknown')
        return f"{name}'s tenancy is {status}."

    elif record_type == 'service_provider':
        name = context.get('full_name', 'Provider')
        trade = context.get('trade', 'unknown')
        return f"{name} is a {trade} service provider."

    elif record_type == 'property':
        addr = context.get('address', 'Property')
        ptype = context.get('property_type', 'residential')
        return f"{addr} is a {ptype} property."

    return f"Brief for {record_type}."


# -- Initialization Helpers --

async def get_brief_generator(api_key: str = None) -> BriefGenerator:
    """Factory function to get generator with API key."""
    return BriefGenerator(api_key=api_key or settings.ANTHROPIC_API_KEY)
