# 4. Searching

**Question:** how does one search step find passages?

We use two methods that fail in different ways, then combine them.

## BM25: matching words

A passage scores higher when it contains the query's words, with three adjustments:

```
score = sum over query words of   idf(word) * f * (k1 + 1) / (f + k1 * (1 - b + b * len/avglen))
idf(word) = ln( (N - n + 0.5) / (n + 0.5) + 1 )
```

- `f`: how often the word appears in this passage. More is better, with diminishing returns
  (`k1 = 1.2`).
- `len/avglen`: long passages are scored down a little (`b = 0.75`).
- `idf`: **rare words count more.** `N` is the number of passages, `n` how many contain the word.

*Example.* 3 passages; "merger" is in one. `idf = ln(2.5/1.5 + 1) = 0.98`. If it were in 6 of 8
passages, `idf = ln(2.5/6.5 + 1) = 0.33`: a common word says little. Keep this example in mind,
because [note 6](06-changes-and-permissions.md) shows how it leaked information.

Good at: exact names and terms. Bad at: synonyms ("sales" vs "revenue").

## Embeddings: matching meaning

A model turns text into a list of numbers (a **vector**) so that similar meanings point in
similar directions. Similarity is the cosine of the angle between two vectors. We use bge-m3 for
SEC data, and compare against every candidate passage (exact, no shortcuts).

Good at: paraphrases. Bad at: telling apart near-identical rows, such as this year's and last
year's revenue.

**A difference that matters later:** a passage's embedding score depends only on the passage and
the query. Its BM25 score also depends on *other* passages, through `N`, `n` and `avglen`.

## Fusion: combining two rankings

BM25 scores and cosine scores are on different scales, so adding them makes no sense.
**Reciprocal rank fusion** uses positions instead:

```
rrf(passage) = sum over lists of 1 / (60 + position)
```

| Passage | BM25 position | Embedding position | RRF |
|---|---|---|---|
| A | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| B | 2 | 1 | 1/62 + 1/61 = 0.0325 |
| C | - | 2 | 1/62 = 0.0161 |

B wins: it is high in both. Fusion is its own step in the graph, with both lists as inputs.

## Rerank: the fix for financial tables

A 10-K has many rows about revenue: by segment, by quarter, by year. All look alike to both
methods. But the row we want has a telling *label*, such as "Total net sales". So we take 30
candidates and move rows whose label matches a fixed list of patterns to the top
(`operators/rerank.py`). No model is involved.

Test-company recall, as measured before the scoring fix: 0.609 to 0.822. It is a domain trick:
other fields need their own patterns.

## Determinism

Same inputs, same output, always: words are scored in sorted order, ties are broken by document
id, scores are rounded. Without this, you could not check that reuse equals a fresh run.

**Next:** [signatures and reuse](05-signatures-and-reuse.md)
