"""Eval runner using execution accuracy.

Reads evals/eval_set.jsonl, calls the agent at AGENT_URL on each question,
then compares the agent's SQL output to the gold SQL by *executed rows*
(canonicalized: sorted, stringified, None-coerced to empty).

Helpers (run_sql / canonicalize / matches) are provided. You implement
eval_one() and summarize().

Run:
    uv run python evals/run_eval.py --out results/eval_baseline.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = ROOT / "evals" / "eval_set.jsonl"
DEFAULT_OUT_FILE = ROOT / "results" / "eval_baseline.json"
DB_DIR = ROOT / "data" / "bird"
AGENT_URL_DEFAULT = "http://localhost:8001/answer"


# ---------- Helpers (provided) -----------------------------------------

def run_sql(db_id: str, sql: str, timeout: float = 5.0) -> tuple[bool, list[tuple] | None, str | None]:
    """Run sql against db_id in read-only mode. Returns (ok, rows, error)."""
    path = DB_DIR / f"{db_id}.sqlite"
    try:
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=timeout) as conn:
            cur = conn.execute(sql)
            rows = cur.fetchall()
            return True, rows, None
    except Exception as e:  # noqa: BLE001
        return False, None, f"{type(e).__name__}: {e}"


def canonicalize(rows: list[tuple] | None) -> list[tuple] | None:
    """Sort rows; coerce cells to str; None -> ''."""
    if rows is None:
        return None
    return sorted(tuple("" if c is None else str(c) for c in row) for row in rows)


def matches(gold_rows: list[tuple] | None, pred_rows: list[tuple] | None) -> bool:
    if gold_rows is None or pred_rows is None:
        return False
    return canonicalize(gold_rows) == canonicalize(pred_rows)


# ---------- Implement these (Phase 5) ----------------------------------

def eval_one(question: dict, agent_url: str) -> dict:
    """Score one question. Return a dict capturing per-iteration correctness."""
    q_text = question["question"]
    db_id = question["db_id"]
    gold_sql = question["gold_sql"]

    # 1. Evaluate the gold SQL
    gold_ok, gold_rows, gold_err = run_sql(db_id, gold_sql)

    # 2. Call the agent
    try:
        resp = httpx.post(agent_url, json={"question": q_text, "db": db_id}, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        data = {"sql": "", "history": [], "iterations": 0}

    final_sql = data.get("sql", "")
    pred_ok, pred_rows, pred_err = run_sql(db_id, final_sql) if final_sql else (False, None, "No SQL")
    final_match = matches(gold_rows, pred_rows) if gold_ok and pred_ok else False

    # 3. Assess history to get per-iteration correctness
    history = data.get("history", [])
    iter_correctness = []
    
    if not history:
        iter_correctness.append(final_match)
    else:
        for step in history:
            if step["node"] in ("generate_sql", "revise"):
                step_sql = step["sql"]
                step_ok, step_rows, step_err = run_sql(db_id, step_sql)
                step_match = matches(gold_rows, step_rows) if gold_ok and step_ok else False
                iter_correctness.append(step_match)

    return {
        "question": q_text,
        "db_id": db_id,
        "final_match": final_match,
        "iterations": len(iter_correctness),
        "iter_correctness": iter_correctness,
        "gold_error": gold_err
    }


def summarize(results: list[dict]) -> dict:
    """Aggregate per-question results."""
    max_iters = 0
    for r in results:
        max_iters = max(max_iters, len(r.get("iter_correctness", [])))
        
    max_iters = max(max_iters, 1)
    
    iter_pass_rates = {}
    for i in range(max_iters):
        passes = 0
        total = len(results)
        for r in results:
            ic = r.get("iter_correctness", [])
            if not ic:
                idx = 0
                is_pass = False
            else:
                idx = min(i, len(ic) - 1)
                is_pass = ic[idx]
            if is_pass:
                passes += 1
        iter_pass_rates[f"iter_{i}"] = passes / total if total > 0 else 0.0
        
    final_passes = sum(1 for r in results if r.get("final_match"))
    overall = final_passes / len(results) if results else 0.0
    
    return {
        "overall_pass_rate": overall,
        "per_iteration_pass_rate": iter_pass_rates,
        "total_questions": len(results)
    }


# ---------- Main (provided) --------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_FILE)
    parser.add_argument("--agent-url", default=AGENT_URL_DEFAULT)
    args = parser.parse_args()

    questions = [json.loads(line) for line in args.eval_set.read_text().splitlines() if line.strip()]
    print(f"Loaded {len(questions)} eval questions from {args.eval_set}")

    results: list[dict] = []
    t0 = time.monotonic()
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['db_id']}: {q['question'][:60]}...", flush=True)
        results.append(eval_one(q, args.agent_url))
    elapsed = time.monotonic() - t0

    summary = summarize(results)
    out = {
        "summary": summary,
        "wall_clock_seconds": elapsed,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
