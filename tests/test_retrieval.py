"""Tests for sql_agent.retrieval — IndicatorRetriever.

Unit tests use a deterministic stub embedder so the cosine-similarity + top-k
logic is exercised without an Ollama dependency. A smoke test that *does* hit
Ollama is gated behind a reachability check at the bottom — useful for
confirming the real embedding model agrees with our semantic intuitions, but
not required for CI."""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Callable

import pytest

from sql_agent.retrieval import IndicatorRetriever


def _build_test_db(path: Path, indicators: list[tuple[str, str, str]]) -> None:
    """Create a minimal `indicators` table with (code, name, topic) rows."""
    conn = sqlite3.connect(str(path))
    conn.execute(
        "CREATE TABLE indicators (id INTEGER PRIMARY KEY, code TEXT NOT NULL UNIQUE, "
        "name TEXT NOT NULL, topic TEXT NOT NULL, unit TEXT)"
    )
    conn.executemany(
        "INSERT INTO indicators (code, name, topic) VALUES (?, ?, ?)", indicators
    )
    conn.commit()
    conn.close()


def _keyword_embedder(vocab: list[str]) -> Callable[[str], list[float]]:
    """Deterministic 'embedder' that returns a one-hot-style vector over a
    fixed vocab — text containing vocab[i] gets a 1 in position i. Lets the
    test express 'these two strings should be near' purely lexically."""
    def embed(text: str) -> list[float]:
        text_low = text.lower()
        return [1.0 if w.lower() in text_low else 0.0 for w in vocab]
    return embed


def test_retrieves_topk_by_cosine_similarity(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _build_test_db(
        db,
        [
            ("SH.DYN.MORT", "Under-5 mortality (per 1,000 live births)", "Health"),
            ("SH.STA.MMRT", "Maternal mortality (per 100,000 live births)", "Health"),
            ("SP.DYN.LE00.IN", "Life expectancy at birth (years)", "Demographics"),
            ("NY.GDP.PCAP.CD", "GDP per capita (current US$)", "Economy"),
        ],
    )
    embed = _keyword_embedder(
        ["mortality", "under-5", "child", "maternal", "life", "gdp"]
    )
    r = IndicatorRetriever(db_path=db, embed_fn=embed)

    # "under-5 mortality" → both 'under-5' and 'mortality' fire; closest match
    # is SH.DYN.MORT whose NAME contains both terms.
    top = r.retrieve("under-5 mortality", k=2)
    codes = [t["code"] for t in top]
    assert "SH.DYN.MORT" in codes
    assert codes[0] == "SH.DYN.MORT"  # exact-name match outranks just-topic match


def test_retrieve_returns_full_indicator_metadata(tmp_path: Path) -> None:
    """Callers consuming retrieved indicators need the same fields they'd
    pull from the indicators table — code, name, topic — so the prompt
    formatter can render them without a second DB roundtrip."""
    db = tmp_path / "t.db"
    _build_test_db(db, [("SH.DYN.MORT", "Under-5 mortality (per 1,000 live births)", "Health")])
    embed = _keyword_embedder(["mortality"])
    r = IndicatorRetriever(db_path=db, embed_fn=embed)

    top = r.retrieve("mortality rate", k=1)
    assert top[0] == {
        "code": "SH.DYN.MORT",
        "name": "Under-5 mortality (per 1,000 live births)",
        "topic": "Health",
    }


def test_retrieve_k_caps_at_corpus_size(tmp_path: Path) -> None:
    """Asking for k=10 against a corpus of 3 returns 3, not a crash."""
    db = tmp_path / "t.db"
    _build_test_db(
        db,
        [
            ("A.A.A", "alpha", "T1"),
            ("B.B.B", "beta", "T1"),
            ("C.C.C", "gamma", "T1"),
        ],
    )
    r = IndicatorRetriever(db_path=db, embed_fn=_keyword_embedder(["alpha"]))
    top = r.retrieve("alpha", k=10)
    assert len(top) == 3


def test_index_built_once_at_construction(tmp_path: Path) -> None:
    """The corpus embedding pass happens once at __init__, not per call —
    that's the point of having an index. Counts embedder invocations to
    verify subsequent retrieves don't re-embed indicators."""
    db = tmp_path / "t.db"
    _build_test_db(db, [("A.A.A", "alpha", "T1"), ("B.B.B", "beta", "T1")])
    calls = {"n": 0}
    base = _keyword_embedder(["alpha", "beta"])
    def counting_embed(text: str) -> list[float]:
        calls["n"] += 1
        return base(text)

    r = IndicatorRetriever(db_path=db, embed_fn=counting_embed)
    n_after_build = calls["n"]
    assert n_after_build == 2  # one call per indicator at index time

    r.retrieve("alpha", k=1)
    r.retrieve("beta", k=1)
    # Each retrieve embeds only the query, not the corpus
    assert calls["n"] == n_after_build + 2


def test_empty_indicators_table_returns_no_results(tmp_path: Path) -> None:
    db = tmp_path / "t.db"
    _build_test_db(db, [])
    r = IndicatorRetriever(db_path=db, embed_fn=_keyword_embedder(["anything"]))
    assert r.retrieve("anything", k=5) == []


def _ollama_reachable() -> bool:
    import requests
    try:
        return requests.get("http://localhost:11434/api/tags", timeout=1).status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_reachable(), reason="Ollama not reachable on localhost:11434")
def test_smoke_real_ollama_distinguishes_mortality_indicators(tmp_path: Path) -> None:
    """End-to-end check that nomic-embed-text agrees with our intuition: a
    question about 'under-5 mortality' ranks SH.DYN.MORT above SH.STA.MMRT,
    even though both have 'mortality' in the name. This is the Q5 failure
    case the retriever exists to fix."""
    db = tmp_path / "t.db"
    _build_test_db(
        db,
        [
            ("SH.DYN.MORT", "Under-5 mortality (per 1,000 live births)", "Health"),
            ("SH.STA.MMRT", "Maternal mortality (per 100,000 live births)", "Health"),
            ("SP.DYN.IMRT.IN", "Infant mortality (per 1,000 live births)", "Health"),
        ],
    )
    r = IndicatorRetriever(db_path=db)  # uses real ollama by default
    top = r.retrieve("under-5 mortality changes between 2010 and 2020", k=3)
    codes = [t["code"] for t in top]
    assert codes[0] == "SH.DYN.MORT", f"expected SH.DYN.MORT first, got {codes}"
