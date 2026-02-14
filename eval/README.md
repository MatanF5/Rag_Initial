# RAG v4 evaluation harness

- **test_set.json** — Test cases: question, expected answer, and `expect_idk` for out-of-docs questions.
- **hallucination_questions.md** — The three out-of-docs questions used for v2 hallucination tests.
- **run_harness.py** — Runs all (or selected) strategies and prompt variants, compares actual vs expected, reports accuracy and false positives.

## Run from project root

```bash
# Use the project venv
./venv/bin/python -m eval.run_harness

# Limit strategies and prompts (fewer API calls)
./venv/bin/python -m eval.run_harness --strategies semantic --prompts default
```

Options: `--strategies fixed,paragraph,sliding,semantic`, `--prompts default,citation,strict`, `--test-set path/to.json`.
