# DejaRAG

**Déjà vu for retrieval: search once, reuse what's still true.**

Incremental retrieval for follow-up questions, like a build system (Bazel) but for RAG. (Formerly
DeltaQuery.)

A question is compiled into a graph of search steps. When the user revises it ("replace Azure
with GCP"), the documents change, or access is revoked, only the steps whose inputs, document
versions or permissions changed are run again.

Research prototype; nothing here claims novelty. New to the topic? Start with
[`notes/`](https://github.com/Peasac/DejaRAG/blob/main/notes/README.md). Design and full decision log, including mistakes: [`project.md`](https://github.com/Peasac/DejaRAG/blob/main/project.md).
Write-up with all results, including the negative ones:
[`report/dejarag-report.md`](https://github.com/Peasac/DejaRAG/blob/main/report/dejarag-report.md).

## Use it in your app

```
pip install dejarag            # core: pydantic + numpy
pip install "dejarag[server]"  # also the FastAPI trace server and demo
```

Wrap the search your RAG app already does. DejaRAG sends only the queries whose results can't be
reused, and checks every reuse against your permission system:

```python
from dejarag import CallbackPolicy, ExternalRetriever, IncrementalSearch

policy = CallbackPolicy(
    can_read=lambda user, scope: acl.allows(user, scope),        # anything but True = no access
    revoked_sources=lambda scope: acl.hidden_documents(scope),   # errors refuse the request
)
search = ExternalRetriever("docs", my_search, data_version=index.version)  # sync or async fn

with IncrementalSearch([search], policy, store="cache.sqlite3") as inc:
    r = inc.search_sync(queries, principal=user, scope=team, top_k=5)
    r.evidence, r.text(r.evidence[0]), r.searches_run, r.searches_reused
```

- **Your search function** gets a `SearchRequest` and returns `Hit`s. It must give the same
  result for the same query and `data_version`, and filter `req.exclude_sources` before ranking.
- **Bump `data_version`** whenever the index changes; old results then stop being reused.
- **Scopes are the unit of access.** Everyone who may read a scope sees the same documents in
  it; if two users see different documents, give them different scopes.
- **The cache file holds passage text.** Protect it like the index. `max_cached_per_scope=`
  caps its size (evicted results are simply searched again).
- Async apps use `await inc.search(...)`. Runnable example: `python examples/quickstart.py`.

### LangChain and LlamaIndex

```
pip install "dejarag[langchain]"     # or "dejarag[llamaindex]"
```

```python
from dejarag.integrations.langchain import DejaRAGRetriever, from_langchain_vectorstore, nin_filter

search = from_langchain_vectorstore(
    vectorstore, "docs", data_version="index-v1",
    score="distance",                 # required: what your store's scores mean (see below)
    filter_for=nin_filter("source"),  # how to exclude withdrawn documents inside the store
)
inc = IncrementalSearch([search], policy, store="cache.sqlite3")
retriever = DejaRAGRetriever(search=inc, principal=user, scope=team)  # use it in any chain
```

- **`score` is required.** DejaRAG orders results by score, so a wrong guess would silently
  reverse the ranking. `"distance"` (lower is better: Chroma, FAISS, PGVector by default),
  `"similarity"` (higher is better: InMemoryVectorStore) or `"relevance"`.
- **Withdrawn documents are excluded inside the store's search.** `nin_filter` builds the
  Mongo-style filter (Chroma, PGVector, Pinecone); `callable_filter` builds a predicate. If
  documents are withdrawn and there's no filter, the adapter refuses instead of filtering after
  ranking.
- **LlamaIndex:** `from_llamaindex(index, "docs", data_version=..., source_key="source")` uses a
  standard `MetadataFilters` NIN filter, plus an EQ filter on `scope_key` if one index holds
  several scopes. `DejaRAGLlamaRetriever(inc, principal=..., scope=...)` goes the other way.
- **Reuse is per query string.** A chain that sends the whole question as one query only reuses
  exact repeats; pass `split=` to cache subqueries separately.
- Chroma without a framework: `python examples/chroma_example.py`.
- **Revocations are coarse for black-box search:** withdrawing one document reruns every search
  in its scope, including ones that never returned it. Correct, but costs extra searches.
- **Exact vector search can do better:** pass `scores_independent=True` if each document's
  score depends only on the query and that document, and the search is exact (brute force, a
  flat index, InMemoryVectorStore). Then withdrawing a document reruns only the searches whose
  results contained it. **Not** for BM25 or approximate indexes such as HNSW (Chroma's default):
  there it can return results that differ from a fresh search. If unsure, leave it off.

## See it

```
uv run python examples/demo.py      # no network, no LLM
```

```
2. "Replace Azure with GCP"  (the AWS work is kept)      -> 5 run, 4 reused
3. Asked again, nothing changed                          -> 0 run, 9 reused
4. Access to 'aws-dr-rpo' is revoked, then asked again   -> 5 run, 4 reused
   no evidence from 'aws-dr-rpo'; the GCP retrieval was untouched
   identical to re-running everything: True
5. Someone without access asks the same question         -> refused
```
(shortened; the script prints every step)

## Live demo on SEC filings

```
uv run python -m dejarag.demo           # API on :8000 (needs the EDGAR build + Ollama)
cd web && npm install && npm run dev       # http://localhost:3000
```

Six companies, both yearly 10-Ks, a local model. Ask a question, revise it, then use the admin
actions: revoke a 10-K section or switch to the newer filing. Each turn shows the step graph
(reused vs run), the cited figures, and how many searches three approaches would have run:
searching everything, an exact cache that ignores permissions (and whether it would have cited
revoked text), and DejaRAG. The cache comparison is computed for display only.

Switch the user to `intern` to see a refusal. Local use only: authentication is a placeholder.

## Use it on top of your own search

`IncrementalSearch` wraps any async search function (vector database, Elasticsearch, a hosted
API) and sends only the queries whose results can't be reused:

```python
search = ExternalRetriever("my-index", my_search, data_version="index-2026-12-01")
inc = IncrementalSearch([search], policy)
r = await inc.search(
    ["aws disaster recovery", "gcp disaster recovery"], principal="alice", scope="docs"
)
r.searches_run, r.searches_reused, r.evidence
```

Your function must be deterministic for a given `data_version`, bump that version whenever the
index changes, and filter revoked sources before ranking. Violations fail loudly rather than
serving stale results. By default any revocation reruns every step; pass `domain` to rerun only
the affected ones. Example: `uv run python examples/byo_retriever.py`. Contract details are in
[`dejarag/operators/external.py`](https://github.com/Peasac/DejaRAG/blob/main/dejarag/operators/external.py).

## Results on real SEC filings

A benchmark built here from public 10-K filings: 33 companies, two yearly reports each (the newer
one is a real update), split into sections that can be revoked, with correct passages located by
the filers' own XBRL tags. Test split: 100 revision sequences, 507 turns.

![Searches per turn on SEC filings](https://raw.githubusercontent.com/Peasac/DejaRAG/main/results/searches_per_turn.svg)

| System | Searches per turn | Turns citing stale or revoked text | Turns with the same output as a full search |
|---|---:|---:|---:|
| Search everything again | 5.321 | 0 | 507 / 507 |
| Cache cleared on any permission change | 3.531 | 0 | 507 / 507 |
| **DejaRAG** | **3.156** | **0** | **507 / 507** |
| Cache with a provenance rule | 3.156 | 0 | 507 / 507 |
| Cache, revoked passages filtered out | 2.821 | 0 | 406 / 507 |
| Version-aware exact cache, ignores permissions | 2.821 | 23% | 390 / 507 |
| Exact cache, ignores versions and permissions | 2.225 | 46% | 275 / 507 |
| Semantic cache (0.95) | 2.998 | 33% | 310 / 507 |

Empty cache per sequence, one trial (counts are deterministic), same retrieval plan for the first
seven systems ([report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-edgar-20261203T192322Z-77e256.md)).

**How to read this**

- **Reuse is exact and saves 41% of searches** against re-running everything (0.593x, 95%
  interval [0.568, 0.620]).
- **No cost win over exact caching.** That was the go/no-go test stated in advance, and it failed
  (1.119x [1.100, 1.138]). The cheaper cache saves work by serving text the user may no longer see.
- **A simple rule ties us.** "Rerun a step only if a revoked document is in its cached result" is
  equally cheap here and was output-identical on every turn. It is **not guaranteed** to be: a
  revoked document outside a result can change the ranking of the rest (counterexample in
  [`tests/test_score_leakage.py`](https://github.com/Peasac/DejaRAG/blob/main/tests/test_score_leakage.py)). Our revocations always target a
  section holding the answer, so this benchmark may not expose the difference.
- With one cache shared across sequences: DejaRAG 1.191, provenance 1.886, cleared 2.118, full
  5.321 searches per turn. Not evidence that DejaRAG beats a well-built provenance cache: ours
  keeps one entry per key, and permissions reset between sequences, which is not how users behave
  ([report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-edgar-20261203T194039Z-10c2b5.md)).
- **Searching takes under 0.1 s of a roughly 8-10 s turn** with a local model, so the time saved
  per turn is small in this setup.

**Retrieval.** Share of company x metric slots whose correct passage is found, same for every
correct system: **0.823**. Earlier steps, measured on test companies with the old scoring: 0.435
(BM25 + hashing), 0.451 (bge-m3), 0.609 (no context prefix), 0.822 (+ deterministic row-label
rerank). The rerank was chosen on dev companies under a pre-registered rule; dropping the prefix
was chosen on *test*, so the last two are not fully held out.

**End to end** (local qwen3.5:4b, 20 sequences, 107 turns, 323 slots): every message was
understood (107/107, benchmark wording). Exactly the reported figure, pooled over slots:

| Setup | Exact figure | Any value stated |
|---|---:|---:|
| 12 passages shown (a silent cap, our bug), old scoring | 0.372 | 0.731 |
| 40 passages + table column headers, old scoring | 0.635 | 0.879 |
| Same, with the scoring fix below (current) | **0.644** | 0.892 |

The last two do not differ meaningfully (interval of the difference [-0.040, 0.062]). New
questions about companies already used in testing, one run each. About 25% of slots get a wrong
value and 11% none. Stated values are traceable to a passage; that does not make them right.

## A security flaw we found and fixed

BM25 word statistics were computed over **all** documents, so the order of results a user *could*
see depended on words in documents they *could not* (other scopes, or revoked). No hidden text was
returned, but information leaked. This is a known problem (Buettcher & Clarke, USENIX FAST 2005).
Statistics now cover only the passages a step may return;
[`tests/test_score_leakage.py`](https://github.com/Peasac/DejaRAG/blob/main/tests/test_score_leakage.py) fails on the old code.

Not addressed: response-timing and cache-hit side channels, and version hashes in traces.

Results dated before 2026-12-04 in `results/` and `project.md` used the old scoring.

## Synthetic benchmark (40 invented providers)

Rerun on the test split after the fix (750 turns,
[report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-20261203T192057Z-43ce56.md)): DejaRAG 0 stale turns, 0.557x
the searches of a full re-run, 1.091x a version-aware exact cache, 1.006x the provenance rule.
Saturated (recall 1.000), so it cannot tell retrieval quality apart.

- **Evidence sufficiency** (skip a search when passages already state the required value): 0.931x
  searches at equal recall. Synthetic data only.
- **Compiler** (local 4B model): a change counts only if the message names it. Accuracy 0.71 to
  0.96, then 201/201 on fresh sequences; 63/67 on messages reworded by another model. Keyword
  lists match the benchmark's templates, so real phrasing is only partly tested.

## How it works

- **Signatures**: each step is fingerprinted over operator, parameters, input contents, document
  snapshot, index and model versions, and the revocations that can affect it.
- **Validation**: a matching fingerprint only *proposes* reuse; a validator rechecks access,
  versions and freshness, and fails closed.
- **Invalidation**: a revocation reruns the steps that could have returned that document.
- **LLM boundary**: the model proposes an intent and cited answers. Plan edges, reuse and access
  never come from model output.
- **Epochs**: a superseded request can never commit.

Python 3.11+, asyncio, Pydantic v2, SQLite, BM25 + dense retrieval, FastAPI, Next.js trace UI,
local models via Ollama. 244 offline tests.

## Commands

```
uv run pytest                                          # offline suite
uv run python -m dejarag.eval oracle --planner C    # synthetic benchmark
uv run python -m dejarag.eval e2e --n 10            # end to end (local LLM)
```

Trace UI (local only; the X-Principal header is placeholder authentication):

```
uv run python -m dejarag.api --corpus tests/fixtures/corpus.json --grant alice:demo --entities aws,azure,gcp
cd web && npm install && npm run dev     # http://localhost:3000
```

## Limitations

- One real-data benchmark, built here; one domain; **simulated permissions**.
- FinCacheServe (arXiv 2607.26076) already does version-checked answer caching on SEC filings, and
  permission-aware RAG caches exist. We found no work combining partial reuse on revised questions
  with both document and permission changes, after a first-pass search only.
- Sharing ranked results across users with different permissions (Phase 24 in `project.md`) was
  exact but saved only 14-15% over the best exact baseline, short of the 25% set in advance.
- Placeholder authentication; per-process cache; one new document reruns all searches.
