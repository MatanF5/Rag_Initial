#!/usr/bin/env python3
"""
Run expected questions from eval/expected_questions.txt against the RAG API.
Requires: running server, valid auth token.
Usage: python -m eval.run_expected_questions [--token YOUR_JWT]
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_expected_questions(path: Path) -> list[tuple[str, str]]:
    """Parse expected_questions.txt; return list of (question, expected_substring)."""
    pairs = []
    current_q = current_a = None
    content = path.read_text(encoding="utf-8")
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("Q:"):
            if current_q is not None and current_a is not None:
                pairs.append((current_q, current_a))
            current_q = line[2:].strip()
            current_a = None
        elif line.upper().startswith("A:"):
            current_a = line[2:].strip()
    if current_q is not None and current_a is not None:
        pairs.append((current_q, current_a))
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--token", default=None, help="JWT token for /ask")
    p.add_argument("--base", default="http://127.0.0.1:8000", help="API base URL")
    p.add_argument("--file", type=Path, default=Path(__file__).parent / "expected_questions.txt")
    args = p.parse_args()

    pairs = load_expected_questions(args.file)
    if not pairs:
        print("No Q/A pairs found.")
        return 1

    token = args.token
    if not token:
        print("Provide --token for authenticated /ask requests.")
        return 1

    try:
        req = urllib.request.Request(
            f"{args.base}/ask?question={quote(pairs[0][0])}",
            headers={"Authorization": f"Bearer {token}"},
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception as e:
        print(f"Cannot reach API at {args.base}: {e}")
        return 1

    passed = failed = 0
    for q, expected in pairs:
        try:
            req = urllib.request.Request(
                f"{args.base}/ask?question={quote(q)}",
                headers={"Authorization": f"Bearer {token}"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode())
        except Exception as e:
            print(f"FAIL: {q[:50]}... -> Error: {e}")
            failed += 1
            continue

        response = (data.get("response") or "").lower()
        exp_lower = expected.lower()
        if exp_lower in response:
            print(f"PASS: {q[:50]}... -> contains '{expected}'")
            passed += 1
        else:
            print(f"FAIL: {q[:50]}... -> expected '{expected}' in response, got: {response[:80]}...")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
