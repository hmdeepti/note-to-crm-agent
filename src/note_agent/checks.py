"""Plain Python checks that run after the model. No LLM here, so they are cheap and testable."""
import re
from datetime import date

from .schema import FIELDS, REQUIRED, STAGES, CrmRecord, DealDraft

EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def ground(draft: DealDraft, note: str) -> tuple[dict, list[str]]:
    """Keep a value only if its evidence really appears in the note.

    Returns (kept values, flags). This is the guard against invented facts:
    a model that "remembers" an email address it never saw loses that field.
    """
    kept, flags = {}, []
    haystack = _norm(note)
    for name in FIELDS:
        item = getattr(draft, name)
        if item.value in (None, ""):
            continue
        if not item.evidence or _norm(item.evidence) not in haystack:
            flags.append(f"{name}: dropped, evidence not found in note")
            continue
        kept[name] = item.value.strip()
    return kept, flags


def validate(values: dict) -> list[str]:
    """Format problems the model can be asked to fix."""
    errors = []
    email = values.get("contact_email")
    if email and not EMAIL.match(email):
        errors.append(f"contact_email '{email}' is not a valid email address")
    money = values.get("deal_value_eur")
    if money is not None:
        try:
            float(str(money).replace(",", "").replace("€", "").strip())
        except ValueError:
            errors.append(f"deal_value_eur '{money}' must be a plain number like 12000")
    stage = values.get("stage")
    if stage and stage.lower() not in STAGES:
        errors.append(f"stage '{stage}' must be one of {', '.join(STAGES)}")
    when = values.get("next_step_date")
    if when:
        try:
            date.fromisoformat(when)
        except ValueError:
            errors.append(f"next_step_date '{when}' must be YYYY-MM-DD")
    return errors


def to_record(values: dict) -> tuple[CrmRecord, list[str]]:
    """Build the CRM record from valid values and list what a human still has to fill in."""
    clean = dict(values)
    if "deal_value_eur" in clean:
        clean["deal_value_eur"] = float(str(clean["deal_value_eur"]).replace(",", "").replace("€", "").strip())
    if "stage" in clean:
        clean["stage"] = clean["stage"].lower()
    missing = [f for f in REQUIRED if not clean.get(f)]
    return CrmRecord(**clean), missing
