"""The import model, as `llm(prompt, temperature) -> parsed JSON`. Imported only when a real call is wanted."""
from __future__ import annotations

#: The workshop is a conversation; without a cap a check could reason to the length limit and have to start over.
THINKING_BUDGET = 4000


def make_llm(model: str, url: str):
    import import_adventure as ia

    def llm(prompt: str, temperature: float):
        raw = ia.ollama_generate(prompt, model, url, temperature=temperature, num_ctx=ia._prompt_ctx(prompt),
                                 label="campaign_builder", thinking_budget=THINKING_BUDGET)
        data = ia.parse_json_from_llm(raw, None, label="campaign_builder")
        if data is None:
            raise RuntimeError("the model's answer was not readable JSON")
        return data

    return llm
