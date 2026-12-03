# 2. The problem: follow-up questions

**Question:** if someone changes part of a question, what can we safely keep?

A real conversation:

1. "Compare Apple and Microsoft's revenue."
2. "Replace Microsoft with Google."
3. "Also compare net income."
4. (Apple publishes a new annual report.) "Check again."
5. (You lose access to one section.) "Check again."

Normal RAG searches everything again each time. At step 2 the Apple search would be repeated
for nothing. The obvious fix is a **cache**: store results and look them up next time.

## Three ways a cache goes wrong

**1. The source changed.** The cache key was "Apple revenue". After a new report, the key is
the same but the right answer is different. This is a *stale* result.

**2. Permission changed.** The cached passage comes from a document you may no longer read.
Serving it is a data leak, even though it was fine yesterday.

**3. Similar is not equal.** A *semantic cache* reuses an answer if a new question's embedding
is close to an old one. "Apple revenue 2024" and "Apple revenue 2025" are very close, and have
different answers.

So reuse has to be decided by **what a result depended on**, not by how similar two questions
look.

## The analogy to remember

Build tools such as Bazel don't recompile everything after an edit. They record what each step
read, fingerprint those inputs, and rerun only steps whose inputs changed. DeltaQuery does this
for retrieval steps, with **document versions and permissions as inputs too**.

## The rule that decides every close call

> A wrong reuse is worse than a recompute. When unsure, run it again.

Failing in this direction is called being *conservative*, or *failing closed*. You will see it
in every layer.

**Next:** [from message to plan](03-message-to-plan.md)
