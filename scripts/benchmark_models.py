#!/usr/bin/env python3
"""Run the standard benchmark question set against multiple open-weight models.

For each (model, question, trial) cell: time the full graph.invoke(), record
whether it produced a non-error answer, how many retries it used, and the
final SQL. Re-executes that SQL against the same DB to get raw tuples, then
grades two ways:

  - stability  — across trials of the same (model, question), how often did
                 the agent land on the same normalized rows? Tells you "is
                 temp=0 actually giving us reproducible behavior here?"
  - correctness — against the hand-graded reference set at
                  tests/data/reference_answers.json, how often did the rows
                  match the canonical answer?

A model that's stable-but-incorrect is consistently wrong; stable-and-correct
is the win condition. Stability without a reference doesn't distinguish them.

Saves the full transcript (answer + SQL + rows per trial) to JSON for
hand-grading and prints a summary table.

Usage:
  python scripts/benchmark_models.py                       # defaults (--trials 3)
  python scripts/benchmark_models.py --trials 5            # more trials per cell
  python scripts/benchmark_models.py --models a,b,c        # override models
  python scripts/benchmark_models.py --questions 1,3,5     # subset of questions
  python scripts/benchmark_models.py --output run-A.json   # custom output path
  python scripts/benchmark_models.py --no-reference        # skip correctness, stability only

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
from collections import Counter
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase

# Allow running this file directly without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sql_agent.eval import (
    execute_sql,
    load_reference,
    matches_reference,
    normalize_rows,
)
from sql_agent.graph import build_graph
from sql_agent.llm import build_llm
from sql_agent.retrieval import IndicatorRetriever
from sql_agent.safe_sql import read_only_uri


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_PATH = REPO_ROOT / "tests" / "data" / "reference_answers.json"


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


def run_one_trial(
    model: str,
    question: str,
    db: SQLDatabase,
    db_path: Path,
    recursion_limit: int,
    retriever: IndicatorRetriever | None,
) -> dict:
    """One agent invocation. Captures the final SQL, then re-executes it via
    sqlite3 to recover raw tuple rows for downstream comparison (db.run()
    returns a display string, which is fine for the answer node but useless
    for normalize_rows())."""
    os.environ["MODEL"] = model
    # Fresh session id per trial so each is a distinct session.id in Langfuse
    # — easy to point at a specific failure or a specific stable-but-wrong run.
    llm, session_id = build_llm()
    graph = build_graph(llm=llm, db=db, retriever=retriever)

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
        record["sql"] = None

    # Re-execute the agent's SQL ourselves to get tuple rows. Catch separately
    # so a parser-level SQL bug doesn't tank the whole trial — we just mark
    # rows=None and the trial counts as 'no comparable result'.
    sql = record.get("sql")
    if sql:
        try:
            record["rows"] = execute_sql(db_path, sql)
        except Exception as exc:  # noqa: BLE001
            record["rows"] = None
            record["row_error"] = f"{type(exc).__name__}: {exc}"
    else:
        record["rows"] = None
    return record


def _grade_cell(trials: list[dict], reference: dict | None) -> dict:
    """Stability + correctness for a single (model, question) cell.

    stability: of the trials that produced any rows, what fraction landed on
               the same normalized signature as the plurality (mode)? A cell
               where every trial errored gets stability=None (undefined).
    correctness: of the trials that produced any rows, what fraction matched
                 the reference set? None when no reference is configured."""
    sigs: list = []
    correct_hits = 0
    compare_mode = reference["compare_mode"] if reference else None

    for t in trials:
        rows = t.get("rows")
        if rows is None:
            t["normalized"] = None
            continue
        # We use 'set' as the stability fallback when no reference exists —
        # we don't know whether order is supposed to matter, but bag-equality
        # is the most permissive check that still flags duplicate-inflation.
        mode = compare_mode or "set"
        tuple_rows = [tuple(r) for r in rows]
        sig = normalize_rows(tuple_rows, mode)
        t["normalized"] = repr(sig)  # JSON-serializable
        sigs.append(sig)
        # matches_reference handles primary + accept_also; falls through
        # cleanly when reference is None.
        if reference is not None and matches_reference(tuple_rows, reference):
            correct_hits += 1

    n_with_rows = len(sigs)
    if n_with_rows == 0:
        return {
            "trials": len(trials),
            "stability": None,
            "correctness": None if reference else None,
            "n_with_rows": 0,
        }

    # Plurality bucket size / n_with_rows
    counts = Counter(sigs)
    plurality = counts.most_common(1)[0][1]
    return {
        "trials": len(trials),
        "n_with_rows": n_with_rows,
        "stability": plurality / n_with_rows,
        "correctness": (correct_hits / n_with_rows) if reference else None,
    }


def benchmark(
    models: list[str],
    questions: list[tuple[int, str]],
    db: SQLDatabase,
    db_path: Path,
    recursion_limit: int,
    trials: int,
    reference: dict[int, dict] | None,
    retriever: IndicatorRetriever | None,
) -> dict[str, list[dict]]:
    """Run every (model, question, trial). Print live progress per trial and
    summary per cell."""
    results: dict[str, list[dict]] = {}
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        per_model: list[dict] = []
        for i, (qid, q) in enumerate(questions, start=1):
            cell_trials: list[dict] = []
            for trial in range(1, trials + 1):
                print(
                    f"  [Q{qid} {i}/{len(questions)}] trial {trial}/{trials} running…",
                    flush=True,
                    end="\r",
                )
                rec = run_one_trial(model, q, db, db_path, recursion_limit, retriever)
                rec["question_id"] = qid
                rec["trial"] = trial
                cell_trials.append(rec)
                outcome = "OK " if rec["success"] else "FAIL"
                print(
                    f"  [Q{qid} {i}/{len(questions)}] trial {trial}/{trials} "
                    f"{outcome} {rec['elapsed_s']:>6.1f}s  retries={rec.get('retries', '-')}",
                    flush=True,
                )
            ref_entry = reference.get(qid) if reference else None
            grade = _grade_cell(cell_trials, ref_entry)
            cell = {
                "question_id": qid,
                "question": q,
                "trials": cell_trials,
                "grade": grade,
            }
            per_model.append(cell)
            stab = grade["stability"]
            corr = grade["correctness"]
            stab_s = f"{stab:.0%}" if stab is not None else "n/a"
            corr_s = f"{corr:.0%}" if corr is not None else "n/a"
            print(
                f"    → stability={stab_s}  correctness={corr_s}  "
                f"(rows-bearing trials: {grade['n_with_rows']}/{grade['trials']})"
            )
        results[model] = per_model
    return results


def print_comparison(
    results: dict[str, list[dict]],
    questions: list[tuple[int, str]],
    has_reference: bool,
) -> None:
    print("\n" + "=" * 92)
    print("SUMMARY")
    print("=" * 92)
    header = (
        f"{'model':<32} {'success':<10} {'avg_s':<8} {'avg_retries':<12} "
        f"{'stable':<8} {'correct':<8}"
    )
    print(header)
    print("-" * len(header))
    for model, cells in results.items():
        all_trials = [t for c in cells for t in c["trials"]]
        ok = sum(1 for t in all_trials if t["success"])
        avg_s = sum(t["elapsed_s"] for t in all_trials) / len(all_trials)
        avg_r = sum(t.get("retries", 0) for t in all_trials) / len(all_trials)
        # Average across cells where the metric is defined (cells with at
        # least one rows-bearing trial). A model that never produced rows
        # gets "n/a" rather than a misleading 0%.
        stabs = [c["grade"]["stability"] for c in cells if c["grade"]["stability"] is not None]
        avg_stab = (sum(stabs) / len(stabs)) if stabs else None
        if has_reference:
            corrs = [c["grade"]["correctness"] for c in cells if c["grade"]["correctness"] is not None]
            avg_corr = (sum(corrs) / len(corrs)) if corrs else None
        else:
            avg_corr = None

        stab_s = f"{avg_stab:.0%}" if avg_stab is not None else "n/a"
        corr_s = f"{avg_corr:.0%}" if avg_corr is not None else "n/a"
        print(
            f"{model:<32} {ok}/{len(all_trials):<8} {avg_s:>6.1f}   {avg_r:>5.2f}"
            f"        {stab_s:<8} {corr_s:<8}"
        )

    print("\nPer-question grade (stability / correctness; '·' = no rows):")
    qhead = " ".join(f"  Q{qid:<6}" for qid, _ in questions)
    print(f"{'model':<32} {qhead}")
    print("-" * (32 + len(qhead)))
    for model, cells in results.items():
        parts = []
        for c in cells:
            g = c["grade"]
            if g["stability"] is None:
                parts.append("    · ")
                continue
            stab = f"{int(round(g['stability'] * 100)):>3}"
            if has_reference and g["correctness"] is not None:
                corr = f"{int(round(g['correctness'] * 100)):>3}"
                parts.append(f" {stab}/{corr}")
            else:
                parts.append(f"   {stab}  ")
        print(f"{model:<32} {' '.join(parts)}")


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
        "--trials",
        type=int,
        default=3,
        help="Trials per (model, question) cell. Default 3. >1 enables the stability metric.",
    )
    p.add_argument(
        "--reference",
        default=str(DEFAULT_REFERENCE_PATH),
        help=f"Path to reference_answers.json. Default: {DEFAULT_REFERENCE_PATH.relative_to(REPO_ROOT)}",
    )
    p.add_argument(
        "--no-reference",
        action="store_true",
        help="Skip the correctness metric. Stability still computed across trials.",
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
    p.add_argument(
        "--retrieval",
        action="store_true",
        help="Wire IndicatorRetriever (top-k indicators via Ollama embeddings) "
             "into every trial. Off by default to preserve the baseline.",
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
    # Match prod posture: agent connection is read-only.
    db = SQLDatabase.from_uri(read_only_uri(db_path))

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    # Build (id, question) pairs — ids are 1-indexed and match the reference set.
    all_qs: list[tuple[int, str]] = [(i + 1, q) for i, q in enumerate(QUESTIONS)]
    if args.questions:
        wanted = {int(x) for x in args.questions.split(",")}
        questions = [(qid, q) for qid, q in all_qs if qid in wanted]
    else:
        questions = all_qs

    reference: dict[int, dict] | None = None
    if not args.no_reference:
        ref_path = Path(args.reference)
        if not ref_path.exists():
            print(f"ERROR: reference set not found at {ref_path}. Use --no-reference to skip.", file=sys.stderr)
            return 1
        reference = load_reference(ref_path)

    retriever: IndicatorRetriever | None = None
    if args.retrieval:
        print("Building IndicatorRetriever (embedding indicator catalog via Ollama)…")
        retriever = IndicatorRetriever(db_path=db_path)

    print(f"Models:    {len(models)}")
    print(f"Questions: {len(questions)} × {args.trials} trials = {len(questions) * args.trials} per model")
    print(f"DB:        {db_path}")
    print(f"Reference: {args.reference if reference else '(none — correctness disabled)'}")
    print(f"Retrieval: {'on (top-k indicator catalog)' if retriever else 'off (full glossary)'}")
    print(f"Output:    {args.output}")

    results = benchmark(
        models,
        questions,
        db,
        db_path,
        args.recursion_limit,
        args.trials,
        reference,
        retriever,
    )

    out_path = Path(args.output)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote full transcript to {out_path}")

    print_comparison(results, questions, has_reference=reference is not None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
