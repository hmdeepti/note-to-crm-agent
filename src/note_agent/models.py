"""One place to pick the model. The rest of the code never imports a provider directly.

Switch provider with an env var, no code change:
    NOTE_AGENT_MODEL=google_genai:gemini-2.5-flash
    NOTE_AGENT_MODEL=anthropic:claude-haiku-4-5
    NOTE_AGENT_MODEL=openai:gpt-4.1-mini
    NOTE_AGENT_MODEL=ollama:llama3.1          (local, free)
Each provider needs its own package, e.g. `pip install langchain-google-genai`.
"""
import os
from itertools import cycle

from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableLambda

DEFAULT = "google_genai:gemini-2.5-flash"


def get_model(spec: str | None = None):
    spec = spec or os.getenv("NOTE_AGENT_MODEL", DEFAULT)
    provider, _, name = spec.partition(":")
    return init_chat_model(name, model_provider=provider, temperature=0)


class ScriptedModel:
    """Stand-in model for tests and offline demos.

    It returns prepared answers in order, so the graph can be tested
    (including the retry path) without an API key or network.
    """

    def __init__(self, answers):
        self._answers = cycle(answers) if len(answers) == 1 else iter(answers)
        self.calls = []

    def with_structured_output(self, schema):
        def answer(messages):
            self.calls.append(messages)
            return next(self._answers)

        return RunnableLambda(answer)
