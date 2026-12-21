# DejaRAG

**Déjà vu for retrieval: search once, reuse what's still true.**

Incremental retrieval for follow-up questions, like a build system (Bazel) but for RAG.

A question is compiled into a graph of search steps. When the user revises it ("replace Azure
with GCP"), the documents change, or access is revoked, only the steps whose inputs, document
versions or permissions changed are run again. A reused result is always identical to a fresh
search, and is checked against the user's current permissions first.

Status: alpha. Technical report with all results, including the negative ones:
[`report/dejarag-report.md`](https://github.com/Peasac/DejaRAG/blob/main/report/dejarag-report.md).
Raw benchmark reports:
[`results/deltabench/`](https://github.com/Peasac/DejaRAG/tree/main/results/deltabench).

## Use it in your app

```
pip install dejarag            # core: pydantic + numpy
pip install "dejarag[server]"  # also the FastAPI trace server and demo
pip install "dejarag[postgres]"  # share the cache between servers through PostgreSQL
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
  On our SEC benchmark it saved nothing when the withdrawn section held the answer,
  and 5% of searches when it did not (0.949x [0.941, 0.956]; [report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-edgar-offtarget-20261221T062422Z-35af37.md)).
- **Document updates, same condition:** instead of bumping `data_version`, call
  `search.apply_update("v2", changed_sources={"doc-7", "doc-9"})` naming every document added,
  edited or deleted. Cached results that contain none of them are then patched by one search over
  only those documents (`req.only_sources`, which your function must honour) instead of rerun;
  `r.searches_patched` counts these. Naming too few documents allows outdated results: when
  unsure, bump `data_version`.
- **Several worker processes on one machine** can share one `store="cache.sqlite3"` file (WAL
  mode). Not on network filesystems.
- **Several servers** can share one PostgreSQL database:
  `store="postgresql://user:password@host/dbname"` (`pip install "dejarag[postgres]"`). The
  tables are created on first use. Any server's result is reused by the others under the same
  checks; eviction never removes rows another server is in the middle of writing. The database
  holds passage text: protect it like your index.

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
- **A simple rule ties us here, but is not exact.** "Rerun a step only if a revoked document is
  in its cached result" is equally cheap on this benchmark, where every revocation removes an
  answer-bearing section. In a variant that withdraws sections holding no answer, it gave a result
  different from a fresh search on 4 of 507 turns (one different passage, one reordering; no
  recall change), while DejaRAG matched on 507/507. There the simple rule is 10% cheaper than
  DejaRAG (0.899x [0.884, 0.914])
  ([report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-edgar-offtarget-20261221T062422Z-35af37.md)).
- **A validated evidence cache in the style of SSC** (Verma et al., EMNLP 2026), which reuses
  cached passages after access and freshness checks, served no stale text but differed from a
  fresh search on 9 of 507 turns (passages ranked by scores computed before a revocation), with
  no recall change, at 1.18x DejaRAG's searches [1.13, 1.23]
  ([report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-edgar-20261221T074029Z-298b40.md)).
- **Many users sharing one cache while access changes.** The 507 test turns as one stream from
  20 users in 6 groups, with group joins and leaves, sections restricted and reopened, and a
  document update halfway (6 runs). DejaRAG matched a fresh search on every turn of every run and
  never served a hidden section. A cache that ignores permissions served hidden or outdated text
  on 4-16% of turns. Among safe caches, the SSC-style cache differed from a fresh search on 22-65
  turns per run and the provenance rule on 2 turns in total. DejaRAG used 0.60-0.85x the
  searches of an exact cache keyed by each user's visible set, with every interval below 1.0
  ([report](https://github.com/Peasac/DejaRAG/blob/main/results/deltabench/report-permissions-20261221T080523Z.md)).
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

Results dated before 2026-12-04 in `results/` used the old scoring.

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

Python 3.11+, asyncio, Pydantic v2, SQLite, BM25 + dense retrieval, FastAPI,
local models via Ollama. 267 offline tests.

## Commands

```
uv run pytest                                          # offline suite
uv run python -m dejarag.eval oracle --planner C    # synthetic benchmark
uv run python -m dejarag.eval e2e --n 10            # end to end (local LLM)
```

HTTP API (`pip install "dejarag[server]"`; local only, the X-Principal header is placeholder
authentication):

```
uv run python -m dejarag.api --corpus tests/fixtures/corpus.json --grant alice:demo --entities aws,azure,gcp
```

## Limitations

- One real-data benchmark, built here; one domain; **simulated permissions**.
- FinCacheServe (arXiv 2607.26076) already does version-checked answer caching on SEC filings, and
  permission-aware RAG caches exist. We found no work combining partial reuse on revised questions
  with both document and permission changes, after a first-pass search only.
- Sharing ranked results across users with different permissions was
  exact but saved only 14-15% over the best exact baseline, short of the 25% set in advance.
- The HTTP API's authentication is a placeholder; one new document reruns every search in its
  snapshot.
