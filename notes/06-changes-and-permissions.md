# 6. Changes and permissions

**Question:** what happens when documents or access change?

## Documents change: snapshots

A **snapshot** id is a hash of every document's id and version. A new report gives a new
snapshot id, so every search signature changes and the searches run again. This is simple and
safe, though coarse: one new document reruns all searches.

## Access changes: which steps are affected?

Say "Apple, Item 8" is revoked. Options, from blunt to precise:

| Rule | Rerun when | Safe? | Waste |
|---|---|---|---|
| Ignore permissions | never | **No** | none |
| Clear everything | any permission changes | yes | lots |
| **Domain rule (ours)** | a revoked document *could* have been found by this step | yes | some |
| Provenance rule | a revoked document *is in* this step's result | see below | least |
| Filter the cached result | never; just delete the revoked passages | no leak of text, but gaps | none |

A Google search cannot return Apple documents, so under our rule it is untouched.

**Why filtering leaves gaps.** You asked for the top 5. One is revoked, you delete it and have 4.
A fresh search would have returned a different fifth passage.

**When is the provenance rule exact?** Only if removing a passage that *wasn't* in the result
cannot change the result. For embeddings that holds. For BM25 it depends on how the word
statistics are computed, which leads to the flaw.

## The leak we found in our own code

Our BM25 computed `N`, `n` and `avglen` over **all** documents, including hidden ones. Take two
visible passages, p1 about "merger" and p2 about "layoff", and search for both words:

| Five hidden documents mention | idf(merger) | idf(layoff) | First result |
|---|---|---|---|
| nothing (there are none) | 0.98 | 0.98 | tie |
| merger | 0.33 | 1.79 | p2 |
| layoff | 1.79 | 0.33 | p1 |

A user who can add or find the right visible passages can read off which words hidden documents
contain. No hidden text is returned, yet information gets out. This is a **side channel**. It was
described in 2005 (Buettcher and Clarke, USENIX FAST), and a 2026 USENIX Security paper used
scoring leaks to recover text from real search engines. We did not discover the problem. We
found that *we* had it.

**The fix.** Compute the statistics only over passages this step is allowed to return. Then the
result is a function of the visible passages alone, so hidden ones cannot affect it. Tests in
`tests/test_score_leakage.py` compare scores and order with and without hidden documents; 12 of
them fail on the old code.

**The knock-on effect.** Now *any* revoked document in the domain can change the scores of the
others, even if it was not in the result. So:

- our domain rule stays exact, by construction
- the provenance rule is no longer guaranteed exact for BM25 (note 9 says what we measured)
- keyword results are harder to share between users who see different documents

This is a real trade-off: **shared statistics allow more reuse but leak; private statistics don't
leak but allow less reuse.** Embeddings avoid this particular conflict.

**Not fixed:** response timing, cache-hit timing, and version hashes in traces that change when
hidden documents change.

**Next:** [answers](07-answers.md)
