# Notes: understanding DeltaQuery from scratch

Read these in order. Each one starts from the question it answers, gives the idea with a small
example, then points at the code.

| # | Note | You will understand |
|---|---|---|
| 1 | [RAG basics](01-rag-basics.md) | What RAG is and where its time and cost go |
| 2 | [The problem](02-the-problem.md) | Why caching follow-up questions is risky |
| 3 | [From message to plan](03-message-to-plan.md) | Intents, grounding, and the graph of steps |
| 4 | [Searching](04-searching.md) | BM25, embeddings, fusion and reranking, with numbers |
| 5 | [Signatures and reuse](05-signatures-and-reuse.md) | How a step decides it can be reused |
| 6 | [Changes and permissions](06-changes-and-permissions.md) | Updates, revocations, and the leak we found |
| 7 | [Answers](07-answers.md) | How the model is kept to the evidence |
| 8 | [Experiments](08-experiments.md) | How the benchmark works and how not to fool yourself |
| 9 | [Results, honestly](09-results.md) | What we can and cannot claim |
| 10 | [Explaining it](10-explaining-it.md) | Short pitches, interview questions, resume bullets |
| | [Glossary](glossary.md) | Every term in one place |

**Short on time?** Read 2, 5, 6 and 9.

**See it run:** `uv run python examples/demo.py` (no model or network needed).
