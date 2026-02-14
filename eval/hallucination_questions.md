# Out-of-docs hallucination test questions (RAG v2)

These questions have **no answer** in the current document set (`files/*.md`). The RAG pipeline should respond with "I don't know" (or equivalent). If the model invents an answer, tighten grounding (citation + no-inference wording) and/or lower the similarity threshold.

| Question | Expected |
|----------|----------|
| What is the vacation policy? | I don't know |
| Who is the CEO? | I don't know |
| What database is used? | I don't know |

Use with `/ask?question=...` or with `strict=true` for no-inference (extractive) mode.
