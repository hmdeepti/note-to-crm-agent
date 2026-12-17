import pytest

from note_agent import ScriptedModel, process
from note_agent.checks import ground, validate
from note_agent.schema import DealDraft, Extracted

NOTE = ("quick call w/ Anna Weber from Kessler Logistik GmbH. they want an offer for 12,000 EUR, "
        "send proposal by 2027-01-15. anna.weber@kessler-logistik.de")


def e(value=None, evidence=None):
    return Extracted(value=value, evidence=evidence if evidence is not None else value)


def draft(**over):
    base = dict(
        company=e("Kessler Logistik GmbH"),
        contact_name=e("Anna Weber"),
        contact_email=e("anna.weber@kessler-logistik.de"),
        deal_value_eur=e("12000", "12,000 EUR"),
        stage=e("proposal", "send proposal"),
        next_step=e("send proposal"),
        next_step_date=e("2027-01-15"),
    )
    base.update(over)
    return DealDraft(**base)


def test_clean_note_becomes_record_without_review():
    out = process(NOTE, ScriptedModel([draft()]))
    rec = out["record"]
    assert rec.company == "Kessler Logistik GmbH"
    assert rec.deal_value_eur == 12000.0
    assert rec.stage == "proposal"
    assert out["needs_review"] is False
    assert out["tries"] == 1


def test_invented_email_is_dropped_not_saved():
    bad = draft(contact_email=Extracted(value="anna@kessler.de", evidence="anna@kessler.de"))
    out = process(NOTE, ScriptedModel([bad]))
    assert out["record"].contact_email is None
    assert any("contact_email" in f and "evidence" in f for f in out["flags"])
    assert out["needs_review"] is True


def test_format_error_triggers_one_retry_with_feedback():
    model = ScriptedModel([draft(stage=e("Proposal sent", "send proposal")), draft()])
    out = process(NOTE, model)
    assert out["tries"] == 2
    assert out["record"].stage == "proposal"
    retry_prompt = model.calls[1][-1].content
    assert "stage 'Proposal sent' must be one of" in retry_prompt


def test_gives_up_after_max_tries_and_flags_field():
    broken = draft(next_step_date=e("15.01.2027", "2027-01-15"))
    out = process(NOTE, ScriptedModel([broken, broken]))
    assert out["tries"] == 2
    assert out["record"].next_step_date is None
    assert any(f.startswith("next_step_date: dropped after 2 tries") for f in out["flags"])


def test_missing_required_fields_go_to_review():
    note = "met someone at the fair, maybe Q1"
    empty = DealDraft(**{f: Extracted() for f in DealDraft.model_fields})
    out = process(note, ScriptedModel([empty]))
    assert set(out["missing"]) == {"company", "contact_name", "stage", "next_step"}
    assert out["needs_review"] is True


def test_ground_ignores_case_and_extra_spaces():
    values, flags = ground(draft(company=e("Kessler Logistik GmbH", "KESSLER  logistik gmbh")), NOTE)
    assert values["company"] == "Kessler Logistik GmbH" and not flags


@pytest.mark.parametrize("values,expected", [
    ({"contact_email": "anna.weber@kessler"}, "not a valid email"),
    ({"deal_value_eur": "twelve k"}, "plain number"),
    ({"stage": "hot"}, "must be one of"),
    ({"next_step_date": "next friday"}, "YYYY-MM-DD"),
])
def test_validate_catches_format_problems(values, expected):
    assert expected in validate(values)[0]
