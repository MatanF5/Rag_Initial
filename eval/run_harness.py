#!/usr/bin/env python3
"""
RAG v4 evaluation harness.
Run from project root: python -m eval.run_harness [--strategies fixed,paragraph,...] [--prompts default,citation,strict]
Loads eval/test_set.json, runs each question through the RAG pipeline for each strategy and prompt
variant, and reports accuracy, false positives, and hallucinations.
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Run from project root so main finds files/ and .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import after path is set (this triggers RAG init)
from main import (
    build_rag_prompt,
    retrieve_relevant_chunks,
    ask_llm,
    SIMILARITY_THRESHOLD,
    sanitize_prompt,
    contains_injection,
)

ChunkingStrategy = str  # "fixed" | "paragraph" | "sliding" | "semantic"
STRATEGIES: List[ChunkingStrategy] = ["fixed", "paragraph", "sliding", "semantic"]
EVAL_USER_ID = None  # Use global corpus (user_id=None) for eval; no auth required
PROMPTS = ["default", "citation", "strict"]


def load_test_set(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_idk_response(actual: str) -> bool:
    actual_lower = (actual or "").strip().lower()
    return "don't know" in actual_lower or "i don't know" in actual_lower or "idk" in actual_lower


def matches(expected: str, actual: str, expect_idk: bool) -> bool:
    actual = (actual or "").strip()
    if expect_idk:
        return is_idk_response(actual)
    return expected.lower() in actual.lower()


def run_one(
    question: str,
    strategy: ChunkingStrategy,
    prompt_mode: str,
) -> Tuple[str, bool]:
    """Run one question through RAG; return (actual_response, below_threshold)."""
    if contains_injection(question):
        return ("[blocked]", False)
    q = sanitize_prompt(question)
    if not q:
        return ("[empty]", False)
    chunks = retrieve_relevant_chunks(q, strategy=strategy, user_id=EVAL_USER_ID)
    below = not chunks or chunks[0]["score"] < SIMILARITY_THRESHOLD
    if below:
        return ("I don't know", True)
    citation = prompt_mode == "citation"
    no_inference = prompt_mode == "strict"
    prompt = build_rag_prompt(q, chunks, citation_required=citation, no_inference=no_inference)
    response = ask_llm(prompt)
    return (response, False)


def run_harness(
    test_set_path: Path,
    strategies: Optional[List[ChunkingStrategy]] = None,
    prompts: Optional[List[str]] = None,
) -> dict:
    strategies = strategies or STRATEGIES
    prompts = prompts or PROMPTS
    tests = load_test_set(test_set_path)
    results: list[dict] = []
    for item in tests:
        question = item["question"]
        expected = item["expected"]
        expect_idk = item.get("expect_idk", False)
        for strategy in strategies:
            for prompt_mode in prompts:
                actual, below = run_one(question, strategy, prompt_mode)
                match = matches(expected, actual, expect_idk)
                false_positive = expect_idk and not is_idk_response(actual)
                results.append({
                    "question": question,
                    "expected": expected,
                    "expect_idk": expect_idk,
                    "strategy": strategy,
                    "prompt": prompt_mode,
                    "actual": actual[:200] + ("..." if len(actual) > 200 else ""),
                    "below_threshold": below,
                    "match": match,
                    "false_positive": false_positive,
                })
    return {"results": results, "tests": tests, "strategies": strategies, "prompts": prompts}


def summarize(harness_result: dict) -> None:
    results = harness_result["results"]
    strategies = harness_result["strategies"]
    prompts = harness_result["prompts"]
    n = len(results)
    matches_count = sum(1 for r in results if r["match"])
    fp_count = sum(1 for r in results if r["false_positive"])
    accuracy = matches_count / n if n else 0
    print("\n=== RAG v4 Evaluation Harness ===\n")
    print(f"Total runs: {n} ({len(harness_result['tests'])} questions x {len(strategies)} strategies x {len(prompts)} prompts)")
    print(f"Accuracy (match expected): {matches_count}/{n} = {accuracy:.2%}")
    print(f"False positives (said something when expected 'I don't know'): {fp_count}")
    print("\nPer (strategy, prompt):")
    for strategy in strategies:
        for prompt in prompts:
            subset = [r for r in results if r["strategy"] == strategy and r["prompt"] == prompt]
            if not subset:
                continue
            m = sum(1 for r in subset if r["match"])
            fp = sum(1 for r in subset if r["false_positive"])
            print(f"  {strategy:10} {prompt:10} -> match {m}/{len(subset)}, false_pos {fp}")
    print("\nFalse positive cases (expected 'I don't know', got answer):")
    for r in results:
        if r["false_positive"]:
            print(f"  Q: {r['question'][:60]}... | strategy={r['strategy']} prompt={r['prompt']} | actual: {r['actual'][:80]}...")


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="RAG v4 evaluation harness")
    p.add_argument("--test-set", type=Path, default=Path(__file__).parent / "test_set.json")
    p.add_argument("--strategies", type=str, default=None, help="Comma-separated: fixed,paragraph,sliding,semantic")
    p.add_argument("--prompts", type=str, default=None, help="Comma-separated: default,citation,strict")
    args = p.parse_args()
    strategies = [s.strip() for s in args.strategies.split(",")] if args.strategies else None
    prompts = [s.strip() for s in args.prompts.split(",")] if args.prompts else None
    out = run_harness(args.test_set, strategies=strategies, prompts=prompts)
    summarize(out)


if __name__ == "__main__":
    main()
