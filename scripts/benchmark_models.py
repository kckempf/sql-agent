#!/usr/bin/env python3
"""Run the standard benchmark question set against multiple open-weight models.

For each (model, question) pair: time the full graph.invoke(), record whether
it produced a non-error answer, how many retries it used, and a few other
signals. Prints a live progress line per question, saves the full transcript
(answer + SQL + scratchpad) to JSON for hand-grading.

This is the empirical gate for the supported model set: if a model can't
reliably get a non-zero success rate here, it's not worth supporting.

Usage:
  python scripts/benchmark_models.py                       # defaults
  python scripts/benchmark_models.py --models a,b,c        # override models
  python scripts/benchmark_models.py --questions 1,3,5     # subset of questions
  python scripts/benchmark_models.py --output run-A.json   # custom output path

The script expects yallmap to be running on localhost:3001 and Ollama to have
the listed models pulled. Each model is exercised through the same graph so
results are directly comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase

# Allow running this file directly without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sql_agent.graph import build_graph
from sql_agent.llm import build_llm


REPO_ROOT = Path(__file__).resolve().parent.parent


QUESTIONS: list[str] = [
    # 1. Single indicator + ORDER BY — sanity check
    "Which country had the highest life expectancy in 2020?",
    # 2. Single country, one indicator over time
    "How did Japan's CO2 emissions per capita change between 2000 and 2020?",
    # 3. GROUP BY across the income_groups dimension
    "Compare average GDP per capita by income group in 2010.",
    # 4. Self-join / window-style delta across years
    "Top 5 countries by absolute increase in internet penetration from 2010 to 2020.",
    # 5. Multi-indicator with filter on income group + paired deltas (hardest)
    "Which low-income countries had electricity access grow by more than 30 "
    "percentage points between 2010 and 2020, and how did their under-5 "
    "mortality change over the same period?",
]


# Models tried by default. qwen3-coder:30b is the recommended pick; qwen3:14b
# is a smaller fallback. See docs/MODELS.md for the full supported set and the
# capability bar. Add/remove with `--models`.
DEFAULT_MODELS: list[str] = [
    "ollama/qwen3-coder:30b",
    "ollama/qwen3:14b",
]


def yallmap_up() -> bool:
    try:
        r = requests.get("http://localhost:3001/health", timeout=2)
        return r.status_code == 200
    except requests.RequestException:
        return False


def run_one(model: str, question: str, db: SQLDatabase, recursion_limit: int) -> dict:
    """Run a single question through the agent and capture outcome signals."""
    os.environ["MODEL"] = model
    # Fresh session id per (model, question) so each run is a distinct
    # session.id in Langfuse — easy to find specific failures later.
    llm, session_id = build_llm()
    graph = build_graph(llm=llm, db=db)

    t0 = time.perf_counter()
    record: dict = {
        "model": model,
        "question": question,
        "session_id": session_id,
    }
    try:
        final = graph.invoke(
            {"question": question},
            config={"recursion_limit": recursion_limit},
        )
        record["elapsed_s"] = round(time.perf_counter() - t0, 2)
        record["success"] = bool(final.get("answer")) and final.get("error") is None
        record["answer"] = final.get("answer")
        record["sql"] = final.get("sql")
        record["retries"] = final.get("retries", 0)
        record["error"] = final.get("error")
        record["scratchpad"] = final.get("scratchpad", [])
    except Exception as exc:  # noqa: BLE001 — top-level capture is the point
        record["elapsed_s"] = round(time.perf_counter() - t0, 2)
        record["success"] = False
        record["exception"] = f"{type(exc).__name__}: {exc}"
    return record


def benchmark(
    models: list[str],
    questions: list[str],
    db: SQLDatabase,
    recursion_limit: int,
) -> dict[str, list[dict]]:
    """Run every (model, question) cell. Print live progress."""
    results: dict[str, list[dict]] = {}
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        per_model: list[dict] = []
        for i, q in enumerate(questions, start=1):
            print(f"  [{i}/{len(questions)}] running…", flush=True, end="\r")
            rec = run_one(model, q, db, recursion_limit)
            per_model.append(rec)
            outcome = "OK " if rec["success"] else "FAIL"
            retries = rec.get("retries", "-")
            print(
                f"  [{i}/{len(questions)}] {outcome} {rec['elapsed_s']:>6.1f}s  "
                f"retries={retries}  {q[:60]}…",
                flush=True,
            )
        results[model] = per_model
        ok = sum(1 for r in per_model if r["success"])
        avg = sum(r["elapsed_s"] for r in per_model) / len(per_model)
        print(f"  → {ok}/{len(per_model)} succeeded, avg {avg:.1f}s")
    return results


def print_comparison(results: dict[str, list[dict]], questions: list[str]) -> None:
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    header = f"{'model':<32} {'success':<10} {'avg_s':<8} {'avg_retries':<12}"
    print(header)
    print("-" * len(header))
    for model, recs in results.items():
        ok = sum(1 for r in recs if r["success"])
        avg_s = sum(r["elapsed_s"] for r in recs) / len(recs)
        avg_r = sum(r.get("retries", 0) for r in recs) / len(recs)
        print(f"{model:<32} {ok}/{len(recs):<8} {avg_s:>6.1f}   {avg_r:>5.2f}")

    print("\nPer-question success (1=ok, 0=fail):")
    head = f"{'model':<32} " + " ".join(f"Q{i}" for i in range(1, len(questions) + 1))
    print(head)
    print("-" * len(head))
    for model, recs in results.items():
        cells = " ".join(" 1" if r["success"] else " 0" for r in recs)
        print(f"{model:<32} {cells}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated list of MODEL strings (e.g. 'ollama/qwen3-coder:30b,ollama/devstral:latest')",
    )
    p.add_argument(
        "--questions",
        default=None,
        help="Comma-separated 1-indexed question numbers (e.g. '1,3,5'). Default: all.",
    )
    p.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmark-results.json"),
        help="Path to write the full JSON transcript. Default: ./benchmark-results.json",
    )
    p.add_argument(
        "--recursion-limit",
        type=int,
        default=25,
        help="LangGraph recursion limit per invoke (default 25).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    if not yallmap_up():
        print("ERROR: yallmap not reachable at http://localhost:3001/health", file=sys.stderr)
        print("Start it with `cd ~/Documents/llm-gateway && npm run dev`.", file=sys.stderr)
        return 1

    db_path = Path(os.getenv("SQL_AGENT_DB", "./data/wdi.db"))
    if not db_path.exists():
        print(f"ERROR: DB not found at {db_path}. Run `python scripts/build_db.py` first.", file=sys.stderr)
        return 1
    db = SQLDatabase.from_uri(f"sqlite:///{db_path}")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.questions:
        idxs = [int(x) - 1 for x in args.questions.split(",")]
        questions = [QUESTIONS[i] for i in idxs]
    else:
        questions = QUESTIONS

    print(f"Models:    {len(models)}")
    print(f"Questions: {len(questions)}")
    print(f"DB:        {db_path}")
    print(f"Output:    {args.output}")

    results = benchmark(models, questions, db, args.recursion_limit)

    out_path = Path(args.output)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote full transcript to {out_path}")

    print_comparison(results, questions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
