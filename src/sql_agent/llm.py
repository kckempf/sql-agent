"""ChatAnthropic factory. Reads ANTHROPIC_BASE_URL / ANTHROPIC_API_KEY from env
so the same code points at api.anthropic.com or yallmap with no code change."""
from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic


DEFAULT_MODEL = "claude-opus-4-8"


def build_llm(model: str | None = None) -> ChatAnthropic:
    return ChatAnthropic(model=model or os.getenv("MODEL", DEFAULT_MODEL))
