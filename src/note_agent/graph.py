r"""The LangGraph flow.

    extract -> check --(format errors, tries left)--> extract   (retry with the errors)
                     \--(ok or out of tries)--------> finish

extract: the LLM reads the note and fills a DealDraft with evidence, then plain
         Python drops every value whose evidence is not in the note.
check:   plain Python format checks (email, amount, stage, date).
finish:  builds the CRM record and says if a human must review it.
"""
from typing import Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .checks import ground, to_record, validate
from .schema import CrmRecord, DealDraft

MAX_TRIES = 2

SYSTEM = """You turn a salesperson's quick note into a CRM deal.
Rules:
- Only use what the note says. If something is not in the note, set value and evidence to null.
- For every value, copy the exact words from the note as evidence.
- Never guess an email address, an amount or a date.
- Today is {today}. Turn relative dates like "next Friday" into YYYY-MM-DD only if you are sure."""


class State(TypedDict, total=False):
    note: str
    today: str
    tries: int
    errors: list[str]
    values: dict
    flags: list[str]
    record: Optional[CrmRecord]
    missing: list[str]
    needs_review: bool


def build_graph(model):
    extractor = model.with_structured_output(DealDraft)

    def extract(state: State) -> State:
        prompt = f"Note:\n{state['note']}"
        if state.get("errors"):
            prompt += "\n\nYour last answer had these problems, fix them:\n- " + "\n- ".join(state["errors"])
        draft = extractor.invoke(
            [SystemMessage(SYSTEM.format(today=state.get("today", "unknown"))), HumanMessage(prompt)]
        )
        values, flags = ground(draft, state["note"])
        return {"values": values, "flags": flags, "tries": state.get("tries", 0) + 1}

    def check(state: State) -> State:
        return {"errors": validate(state["values"])}

    def route(state: State) -> str:
        if state["errors"] and state["tries"] < MAX_TRIES:
            return "extract"
        return "finish"

    def finish(state: State) -> State:
        values = dict(state["values"])
        flags = list(state.get("flags", []))
        for err in state.get("errors", []):
            field = err.split(" ", 1)[0]
            values.pop(field, None)
            flags.append(f"{field}: dropped after {state['tries']} tries ({err})")
        record, missing = to_record(values)
        return {"record": record, "flags": flags, "missing": missing, "needs_review": bool(flags or missing)}

    g = StateGraph(State)
    g.add_node("extract", extract)
    g.add_node("check", check)
    g.add_node("finish", finish)
    g.add_edge(START, "extract")
    g.add_edge("extract", "check")
    g.add_conditional_edges("check", route, {"extract": "extract", "finish": "finish"})
    g.add_edge("finish", END)
    return g.compile()


def process(note: str, model, today: str = "unknown") -> State:
    return build_graph(model).invoke({"note": note, "today": today})
