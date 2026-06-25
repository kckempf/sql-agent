"""Indicator-catalog retrieval: maps a natural-language question to its top-k
semantically nearest indicators from the `indicators` table.

The motivation is Q5-shaped: a question mentioning "under-5 mortality" has two
plausible indicators in the WDI catalog (SH.DYN.MORT under-5, SH.STA.MMRT
maternal) and the model picks wrong some of the time when both are visible in
the prompt. Retrieving top-k by embedding similarity narrows the prompt to
indicators that semantically match the question, which both reduces noise and
sharpens the right answer.

This is the canonical production fix — at 28 indicators the prompt-stuffing
approach happens to work, but the architecture only scales (and the
demonstration is only meaningful) once we wire retrieval in.

Embeddings go direct to Ollama's /api/embed (yallmap is Anthropic-shaped and
doesn't proxy embeddings — a real gap, but separate from this module).
Cosine similarity is computed in stdlib over a small corpus (~28 rows); no
numpy/faiss is justified at this scale."""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Callable

import requests


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def _ollama_embed(text: str, host: str, model: str) -> list[float]:
    """One round-trip to Ollama's /api/embed. The newer batch endpoint
    accepts either a string or a list of strings under `input`; we send one
    at a time because index-build calls happen once at startup and the
    batching savings aren't worth the extra branch."""
    r = requests.post(
        f"{host}/api/embed",
        json={"model": model, "input": text},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["embeddings"][0]


def _cosine(a: list[float], b: list[float]) -> float:
    """Stdlib cosine similarity. Returns 0 when either vector has zero norm
    (avoids div-by-zero on zero-overlap keyword embedders in tests, and on
    the rare degenerate embedding from a real model)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class IndicatorRetriever:
    """Build-once, retrieve-many: loads the indicators table, embeds each
    row's `name`, holds the matrix in memory. retrieve(q, k) embeds the
    query once and returns the top-k highest-cosine matches as dicts.

    Construction with no `embed_fn` uses Ollama via HTTP. Tests inject a
    deterministic stub embedder so the cosine + top-k logic exercises
    without network. The interface is symmetric: both index-build and query
    paths go through the same embed_fn.

    Why embed `name` only (not topic + name): the user's question carries the
    semantic signal, and indicator names are already descriptive ("Under-5
    mortality (per 1,000 live births)"). Topic strings ("Health") are noise
    relative to the question's vocabulary."""

    def __init__(
        self,
        db_path: str | Path,
        embed_fn: Callable[[str], list[float]] | None = None,
        host: str = DEFAULT_OLLAMA_HOST,
        model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self._embed = embed_fn or (lambda t: _ollama_embed(t, host, model))
        self._indicators: list[dict] = []
        self._embeddings: list[list[float]] = []
        self._build_index(Path(db_path))

    def _build_index(self, db_path: Path) -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT code, name, topic FROM indicators ORDER BY code"
            ).fetchall()
        finally:
            conn.close()
        for code, name, topic in rows:
            self._indicators.append({"code": code, "name": name, "topic": topic})
            self._embeddings.append(self._embed(name))

    def retrieve(self, question: str, k: int = 8) -> list[dict]:
        """Return the k indicators most similar to `question` by cosine sim,
        as a list of `{code, name, topic}` dicts in descending similarity.
        k is silently capped at corpus size."""
        if not self._indicators:
            return []
        q_vec = self._embed(question)
        scored = [
            (_cosine(q_vec, vec), ind)
            for vec, ind in zip(self._embeddings, self._indicators)
        ]
        scored.sort(key=lambda s: s[0], reverse=True)
        return [ind for _, ind in scored[: min(k, len(scored))]]
