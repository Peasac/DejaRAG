# 1. RAG basics

**Question:** how do you make a language model answer from *your* documents?

A language model only knows what it was trained on, and it can make things up. **RAG**
(retrieval-augmented generation) gives it relevant text at question time:

1. **Split** documents into passages (a paragraph, or one row of a table).
2. **Index** the passages so they can be searched.
3. **Retrieve** the passages most relevant to a question.
4. **Generate** an answer from those passages, citing them.

```
question -> retrieve top passages -> put them in the prompt -> model writes a cited answer
```

## Two separate ways to fail

| Failure | Example | Called |
|---|---|---|
| The right passage was never found | The revenue row isn't in the top results | a retrieval failure |
| It was found, but the answer is still wrong | The model reads last year's column | a generation failure |

Always ask which one happened. On our SEC data, much of the early work was retrieval (recall
went from 0.435 to 0.822) and the later work was generation.

## Why split a question into parts

"Compare Apple and Microsoft on revenue and net income" is really four lookups. We call each
(company, metric) pair a **slot**. Searching per slot has two benefits:

- each search is focused, so one company cannot crowd out the other
- when the question changes, **only the affected slots change**, which makes reuse possible

## Where the time goes

Roughly, for a turn on our test laptop: understanding the message 3 to 4 seconds, searching
under 0.1 seconds, writing the answer about 6 seconds. Searching is *not* the slow part here.
That limits how much reuse can speed up the whole turn, and it is worth saying before someone
else does.

**Next:** [why caching is risky](02-the-problem.md)
