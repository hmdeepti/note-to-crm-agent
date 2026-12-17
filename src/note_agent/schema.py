"""Data shapes for the note-to-CRM agent.

The model fills a DealDraft. Every field comes with the exact words from the
note that support it (the "evidence"). If the model cannot point to the words,
the field is dropped and flagged instead of being guessed.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field

STAGES = ("lead", "qualified", "proposal", "negotiation", "won", "lost")
Stage = Literal["lead", "qualified", "proposal", "negotiation", "won", "lost"]


class Extracted(BaseModel):
    """One value pulled from the note plus the words that prove it."""

    value: Optional[str] = Field(None, description="The value, or null if the note does not say it.")
    evidence: Optional[str] = Field(
        None, description="Copy the exact words from the note that support the value. Null if value is null."
    )


class DealDraft(BaseModel):
    """What the LLM returns. Values are strings so one shape works for every provider."""

    company: Extracted
    contact_name: Extracted
    contact_email: Extracted
    deal_value_eur: Extracted = Field(description="Number only, e.g. '12000'. Null if no amount is given.")
    stage: Extracted = Field(description=f"One of: {', '.join(STAGES)}.")
    next_step: Extracted = Field(description="The next action someone promised, in a few words.")
    next_step_date: Extracted = Field(description="ISO date YYYY-MM-DD if the note gives one, else null.")


class CrmRecord(BaseModel):
    """The clean record that would be written to the CRM."""

    company: Optional[str] = None
    contact_name: Optional[str] = None
    contact_email: Optional[str] = None
    deal_value_eur: Optional[float] = None
    stage: Optional[Stage] = None
    next_step: Optional[str] = None
    next_step_date: Optional[str] = None


FIELDS = list(DealDraft.model_fields)
REQUIRED = ("company", "contact_name", "stage", "next_step")
