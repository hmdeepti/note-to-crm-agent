# note-to-crm-agent

A small LangGraph agent that turns a salesperson's messy note into a clean CRM record, and refuses to invent anything the note does not say.

```
"quick call w/ Anna Weber from Kessler Logistik GmbH. they want an offer for 12,000 EUR,
 send proposal by 2027-01-15. anna.weber@kessler-logistik.de"
```
becomes
```json
{
  "company": "Kessler Logistik GmbH",
  "contact_name": "Anna Weber",
  "contact_email": "anna.weber@kessler-logistik.de",
  "deal_value_eur": 12000.0,
  "stage": "proposal",
  "next_step": "send proposal",
  "next_step_date": "2027-01-15"
}
```

## Why I built it

I first built this idea as an n8n workflow ([n8n-automations](https://github.com/hmdeepti/n8n-automations)). It worked, but the AI step was a black box: if the model made up an email address, it went straight into the CRM. Here I rebuilt it in code with LangChain and LangGraph so every step can be tested, traced and swapped.

## How it works

```mermaid
graph TD;
  start([start]) --> extract
  extract --> check
  check -. "format errors, tries left" .-> extract
  check -. "ok, or out of tries" .-> finish
  finish --> done([end])
```

1. **extract** (LLM): reads the note and fills a Pydantic schema with structured output. For every value it must also copy the exact words from the note that support it.
2. **evidence guard** (plain Python, inside extract): if those words are not really in the note, the value is dropped and flagged. This is what stops invented emails, amounts and dates.
3. **check** (plain Python): email format, amount is a number, stage is one of the allowed values, date is `YYYY-MM-DD`.
4. **retry**: if a format is wrong, the graph goes back to the LLM once, with the exact errors in the prompt. After 2 tries the field is dropped and flagged instead of looping.
5. **finish**: builds the CRM record and sets `needs_review` when something was dropped or a required field (company, contact, stage, next step) is missing. A person checks those before anything is saved.

## One code path, any model

The graph never imports a provider. `models.py` uses LangChain's `init_chat_model`, so the model is one env var:

```bash
NOTE_AGENT_MODEL=google_genai:gemini-2.5-flash   # pip install langchain-google-genai
NOTE_AGENT_MODEL=anthropic:claude-haiku-4-5      # pip install langchain-anthropic
NOTE_AGENT_MODEL=openai:gpt-4.1-mini             # pip install langchain-openai
NOTE_AGENT_MODEL=ollama:llama3.1                 # pip install langchain-ollama, runs locally
```

Values in the schema are strings on purpose: some providers handle nested numbers and enums in structured output differently, and plain strings plus my own checks behave the same everywhere.

## Run it

```bash
pip install -e ".[dev,gemini]"
python -m pytest                      # 10 tests, no API key needed
export GOOGLE_API_KEY=...             # or the key for your provider
python -m note_agent "met Thomas at the fair, Brandt Maschinenbau, maybe Q1, no budget yet"
```

## Tests without an API key

`ScriptedModel` stands in for the LLM and returns prepared answers, so the tests cover the real graph, including the paths that are hard to hit on purpose with a live model:

- a clean note becomes a record with no review needed
- an email the model made up is dropped, not saved
- a wrong stage triggers exactly one retry, and the retry prompt contains the error
- a date that stays wrong after 2 tries is dropped and flagged
- a note with no company or contact goes to review

## Comparing models

`eval/run_eval.py` runs every note in `data/notes.jsonl` (six made-up notes with expected answers) through one or more models and reports field accuracy, invented fields, values the guard dropped, and time per note.

```bash
python eval/run_eval.py --model google_genai:gemini-2.5-flash --model ollama:llama3.1
```

## Project layout

```
src/note_agent/
  schema.py   Pydantic shapes: what the LLM returns, what goes into the CRM
  checks.py   evidence guard and format checks (no LLM)
  models.py   provider switch + ScriptedModel for tests
  graph.py    the LangGraph flow
tests/        pytest, runs offline
eval/         model comparison on the sample notes
data/         made-up sample notes
```

## What I would add next

- LangSmith tracing to see each node's input and output per run
- a human approval step with LangGraph `interrupt()` before the CRM write
- a real CRM write (Pipedrive API) as the last node

All names, companies and email addresses in this repo are made up.
